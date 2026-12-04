"""Сборка корпуса, быстрый BPE и параллельное кодирование для LM-претрейна.

Источники «матерного и не только» русского:
  - data/raw/russian_comments_from_2ch_pikabu.csv (локальный датасет курса);
  - ru-Wikipedia (API random pages) — энциклопедичный язык;
  - Кинопоиск (blinoff/kinopoisk, HF) — разговорные кинообзоры.

Каждый источник кэшируется отдельным txt с разделителями <eot>,
BPE тренируется эффективным алгоритмом (heap + инкрементальные счётчики),
кодирование корпуса — мультипроцессное (ByteLevelBPE из bpe.py).
"""

import argparse
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .bpe import ByteLevelBPE, GPT2_PAT
from ..data import load_toxic_comments

EOT = "<eot>"
BOS = "<bos>"
SPECIAL_TOKENS = (EOT, BOS)

WIKI_API = "https://ru.wikipedia.org/w/api.php"
KINOPOISK_URL = (
    "https://huggingface.co/datasets/blinoff/kinopoisk/resolve/main/kinopoisk.jsonl"
)
CYRILLIC_PATTERN = re.compile(r"[а-яА-ЯёЁ]")
WS_PATTERN = re.compile(r"\s+")


def clean_doc(text: str, min_len: int = 40, max_len: int = 12000) -> str | None:
    """Однострочный документ; None — выбросить."""
    text = WS_PATTERN.sub(" ", str(text).replace("\r\n", " ")).strip()
    if len(text) < min_len or len(text) > max_len:
        return None
    # капчики-заглушки оцениваем по доле букв
    letters = [c for c in text if c.isalpha() or ("а" <= c.lower() <= "я")]
    if letters and sum(CYRILLIC_PATTERN.search(c) is not None for c in letters) == 0:
        return None  # латиница/цифры без кириллицы не нужны
    return text


# ----------------------------- Википедия -----------------------------

def _wiki_request(pageids_per_call: int = 20, timeout: int = 40,
                  retries: int = 6) -> list[dict]:
    params = {
        "action": "query",
        "format": "json",
        "generator": "random",
        "grnnamespace": 0,
        "grnlimit": pageids_per_call,
        "grnfilterredir": "nonredirects",
        "prop": "extracts",
        "explaintext": 1,
    }
    url = WIKI_API + "?" + urllib.parse.urlencode(params)
    headers = {"User-Agent": "uwulm-lm-corpus/1.0 (research; contact: lab5-pretrain)"}
    request = urllib.request.Request(url, headers=headers)
    payload = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = json.load(response)
            break
        except urllib.error.HTTPError as exc:
            if exc.code not in (403, 429) or attempt == retries - 1:
                raise
            time.sleep(min(60.0, 3.0 * (2 ** attempt) * (0.5 + random.random())))
    assert payload is not None
    pages = payload.get("query", {}).get("pages", {})
    docs = []
    for page in pages.values():
        extract = page.get("extract") or ""
        title = page.get("title", "")
        if not extract:
            continue
        body = "\n".join(
            line for line in extract.splitlines()
            if not line.startswith("==")
        )
        body = WS_PATTERN.sub(" ", body).strip()
        if len(body) < 400:
            continue
        letters = [c for c in body if c.isalpha()]
        if not letters or sum(CYRILLIC_PATTERN.search(c) is not None for c in letters) / len(letters) < 0.6:
            continue
        docs.append(f"{title}: {body}")
    return docs


_WIKI_MIN_INTERVAL = 3.0  # сек между запросами к API (глобально, для рейт-лимита)
_wiki_rate_lock = None
_wiki_rate_last = 0.0


def _wiki_rate_wait():
    """Глобальный рейт-лимитер: не чаще одного запроса за _WIKI_MIN_INTERVAL."""
    global _wiki_rate_lock, _wiki_rate_last
    import threading
    if _wiki_rate_lock is None:
        _wiki_rate_lock = threading.Lock()
    with _wiki_rate_lock:
        now = time.monotonic()
        wait = _WIKI_MIN_INTERVAL - (now - _wiki_rate_last)
        if wait > 0:
            time.sleep(wait + random.uniform(0.0, 1.0))
            now = time.monotonic()
        _wiki_rate_last = now


def fetch_wikipedia_ru(n_pages: int, out_path: Path, workers: int = 8) -> Path:
    """Случайные статьи ru-Wikipedia через API (explaintext).

    Отказы (HTTPError/URLError/таймаут после ретраев) не убивают фетч:
    батч пропускается; при серии подряд фейлов фетч заканчивается досрочно,
    partial-результат всегда сохраняется в out_path.
    """
    calls = max(1, (n_pages + 19) // 20)
    import threading
    from concurrent.futures import ThreadPoolExecutor

    def _safe_request() -> tuple[list[dict], bool]:
        try:
            _wiki_rate_wait()
            return _wiki_request(), True
        except Exception as exc:
            print(f"wiki: запрос не удался ({exc!r}), пропускаю батч", flush=True)
            return [], False

    seen = set()
    docs = []
    consecutive_failures = 0
    threads = max(2, min(workers, 6))  # Wikipedia API режет агрессивные пулы (429)
    done = 0
    while done < calls and consecutive_failures < max(20, calls // 3):
        chunk = min(threads * 2, calls - done)  # короткие чанки: проще прерваться
        with ThreadPoolExecutor(max_workers=threads) as pool:
            for docs_batch, ok in pool.map(lambda _: _safe_request(), range(chunk)):
                done += 1
                consecutive_failures = 0 if ok else consecutive_failures + 1
                for doc in docs_batch:
                    key = doc[:120]
                    if key in seen:
                        continue
                    seen.add(key)
                    docs.append(doc)
        if (done + 1) % max(1, calls // 10) == 0:
            print(
                f"wiki: batch {done}/{calls}, статей получено {len(docs)}",
                flush=True,
            )
    if consecutive_failures >= max(20, calls // 3):
        print("wiki: слишком много неуспешных запросов подряд, сохраняю partial", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"\n{EOT}\n".join(docs))
    print(f"wiki сохранено: {len(docs)} статей -> {out_path}", flush=True)
    return out_path


def _wiki_doc_from_extract(title: str, extract: str, body_min: int = 400) -> str | None:
    """Единый фильтр wiki-текста: секционные заголовки, пробелы, кириллица."""
    body = "\n".join(
        line for line in extract.splitlines()
        if not line.startswith("==")
    )
    body = WS_PATTERN.sub(" ", body).strip()
    if len(body) < body_min:
        return None
    letters = [c for c in body if c.isalpha()]
    if not letters or sum(
        CYRILLIC_PATTERN.search(c) is not None for c in letters
    ) / len(letters) < 0.6:
        return None
    return f"{title}: {body}"


def fetch_wikipedia_hf(out_path: Path, max_docs: int = 30000) -> Path:
    """ru-Wikipedia из готового датасета wikimedia/wikipedia (HF), streaming.

    Готовый датасет вместо API-сэмплера: без рейт-лимитов, стабильный состав,
    объём ограничен только max_docs (после фильтра кириллицы/длины).
    """
    from datasets import load_dataset

    ds = load_dataset(
        "wikimedia/wikipedia", "20231101.ru", split="train", streaming=True,
    )
    seen = set()
    docs = []
    skipped = 0
    for row in ds:
        doc = _wiki_doc_from_extract(row.get("title") or "", row.get("text") or "")
        if doc is None:
            skipped += 1
            continue
        key = doc[:120]
        if key in seen:
            continue
        seen.add(key)
        docs.append(doc)
        if len(docs) % 5000 == 0:
            print(f"wiki(hf): {len(docs)} статей (пропущено {skipped})", flush=True)
        if len(docs) >= max_docs:
            break
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"\n{EOT}\n".join(docs))
    print(f"wiki(hf) сохранено: {len(docs)} статей, пропущено {skipped} -> {out_path}",
          flush=True)
    return out_path


# ----------------------------- Кинопоиск -----------------------------

def fetch_kinopoisk(out_path: Path, max_reviews: int = 40000, max_len: int = 1200,
                    raw_cache: Path | None = None) -> Path:
    raw_cache = raw_cache or out_path.parent / "kinopoisk.jsonl"
    if not raw_cache.exists():
        print(f"скачивание Кинопоиск ({raw_cache})...", flush=True)
        opener = urllib.request.build_opener()
        opener.addheaders = [("User-Agent", "uwulm-lm-corpus/1.0 (research; contact: lab5-pretrain)")]
        urllib.request.install_opener(opener)
        urllib.request.urlretrieve(KINOPOISK_URL, raw_cache)
        print("скачано", flush=True)

    docs = []
    seen = set()
    with open(raw_cache, encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = clean_doc(row.get("content", ""), min_len=60, max_len=max_len)
            if text is None:
                continue
            key = text[:100]
            if key in seen:
                continue
            seen.add(key)
            docs.append(text)
            if len(docs) >= max_reviews:
                break
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"\n{EOT}\n".join(docs))
    print(f"kinopoisk сохранено: {len(docs)} обзоров -> {out_path}", flush=True)
    return out_path


# ----------------------------- 2ch/Пикабу -----------------------------

def build_comments_corpus(csv_path: Path, out_path: Path,
                          only_label: int | None = None) -> Path:
    """Все комментарии (или only_label 0/1 — класс для файнтюна)."""
    data = load_toxic_comments(csv_path)
    texts = data["text"].astype(str).tolist()
    if only_label is not None:
        texts = data.loc[data["label"] == only_label, "text"].astype(str).tolist()
    docs = []
    seen = set()
    for raw in texts:
        doc = clean_doc(raw, min_len=20, max_len=2500)
        if doc is None:
            continue
        key = doc[:70]
        if key in seen:
            continue
        seen.add(key)
        docs.append(doc)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"\n{EOT}\n".join(docs))
    print(f"{out_path.name}: {len(docs)} документов", flush=True)
    return out_path


# ----------------------------- быстрый BPE -----------------------------

def train_fast_bpe(text: str, vocab_size: int = 8192,
                   min_frequency: int = 2,
                   special_tokens: tuple[str, ...] = SPECIAL_TOKENS) -> ByteLevelBPE:
    """Эффективный BPE-тренер для ByteLevelBPE.

    Идеи: уникальные слова + частоты; счётчики пар за O(1) через
    инкрементальные обновления; выбор пары из heap с ленивой инвалидацией.
    Порядок пар детерминирован (count, затем сам кортеж id).
    """
    import heapq
    import itertools

    chunk_counts = Counter(GPT2_PAT.findall(text))
    words = [tuple(chunk.encode("utf-8")) for chunk in chunk_counts]
    freqs = np.array(list(chunk_counts.values()), dtype=np.int64)

    pair_counts: Counter = Counter()
    pair_to_words: dict[tuple[int, int], set[int]] = {}

    def word_pairs(word):
        return itertools.pairwise(word)

    for idx, word in enumerate(words):
        for pair in word_pairs(word):
            pair_counts[pair] += int(freqs[idx])
            pair_to_words.setdefault(pair, set()).add(idx)

    def resupply(pair):
        count = pair_counts.get(pair)
        if count and count >= min_frequency:
            heapq.heappush(heap, (-count, pair))

    heap: list[tuple[int, tuple[int, int]]] = []
    for pair in pair_counts:
        resupply(pair)

    merges: list[tuple[int, int]] = []
    n_merges = max(0, vocab_size - 256)
    while len(merges) < n_merges and heap:
        neg_count, pair = heapq.heappop(heap)
        count = pair_counts.get(pair)
        if count is None or count <= 0 or -neg_count != count:
            continue  # устаревшая запись из heap
        merges.append(pair)
        new_id = 256 + len(merges) - 1

        affected = pair_to_words.pop(pair, set())
        changed: set[tuple[int, int]] = set()
        for word_idx in affected:
            word = words[word_idx]
            freq = int(freqs[word_idx])
            old_pairs = set(word_pairs(word))
            # старые пары выводим из счётчиков
            for p in old_pairs:
                pair_counts[p] -= freq
                changed.add(p)
            merged = []
            i = 0
            while i < len(word):
                if (
                    i < len(word) - 1
                    and word[i] == pair[0]
                    and word[i + 1] == pair[1]
                ):
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1
            new_word = tuple(merged)
            words[word_idx] = new_word
            for p in set(word_pairs(new_word)):
                pair_counts[p] += freq
                changed.add(p)
            # обновляем индекс принадлежности
            for p in old_pairs - set(word_pairs(new_word)):
                bucket = pair_to_words.get(p)
                if bucket is not None:
                    bucket.discard(word_idx)
            for p in set(word_pairs(new_word)):
                pair_to_words.setdefault(p, set()).add(word_idx)
        del pair_counts[pair]
        # заново в heap только изменённые пары
        for p in changed:
            resupply(p)

    bpe = ByteLevelBPE(vocab_size=vocab_size, min_frequency=min_frequency,
                       special_tokens=list(special_tokens))
    for i, pair in enumerate(merges):
        new_id = 256 + i
        bpe.merges[pair] = new_id
        bpe.ranks[new_id] = i
        bpe.vocab[new_id] = bpe.vocab[pair[0]] + bpe.vocab[pair[1]]
    bpe._register_special_tokens()
    return bpe


# ----------------------------- кодирование -----------------------------

_BPE_CACHE: dict[int, ByteLevelBPE] = {}


def _encode_shard(args):
    shard_docs, bpe_path = args
    bpe = ByteLevelBPE.load(bpe_path)
    ids = []
    for doc in shard_docs:
        text = f"{BOS} {doc} {EOT}"
        ids.extend(bpe.encode(text))
    return np.array(ids, dtype=np.int32)


def corpus_docs(paths: list[Path], weights: list[int] | None = None) -> list[str]:
    """Документы из txt-файлов (разделитель <eot>), с повторением по весам."""
    if weights is None:
        weights = [1] * len(paths)
    docs: list[str] = []
    for path, weight in zip(paths, weights):
        text = Path(path).read_text(encoding="utf-8")
        source_docs = [
            clean_doc(doc, min_len=20)
            for doc in text.split(f"\n{EOT}\n")
        ]
        source_docs = [doc for doc in source_docs if doc is not None]
        if weight > 1:
            source_docs = source_docs * weight
        docs.extend(source_docs)
    return docs


def encode_corpus(
    docs: list[str],
    bpe_path: Path,
    max_tokens: int,
    shards: int = 64,
    seed: int = 42,
) -> np.ndarray:
    """Параллельное кодирование; перемешанные документы, кап по токенам."""
    order = np.arange(len(docs))
    np.random.default_rng(seed).shuffle(order)
    # Верхний прикидочный кап: сырые символы ~ байты
    approx_limit = max_tokens * 3
    keys = []
    for idx in order:
        doc = docs[idx]
        keys.append(doc)
        approx_limit -= len(doc) + 8
        if approx_limit <= 0:
            break
    selected = keys
    if len(selected) < shards:
        shards = max(1, len(selected))
    stride = (len(selected) + shards - 1) // shards
    parts = [
        (selected[i:i + stride], str(bpe_path))
        for i in range(0, len(selected), stride)
    ]
    with ProcessPoolExecutor(max_workers=min(shards, os.cpu_count() or 8)) as pool:
        chunks = list(pool.map(_encode_shard, parts))
    stream = np.concatenate(chunks) if chunks else np.array([], dtype=np.int32)
    del chunks
    if len(stream) > max_tokens:
        stream = stream[:max_tokens]
    return stream


def main():  # отдельные шаги сборки можно звать руками
    parser = argparse.ArgumentParser(description="Собрать LM-корпус")
    parser.add_argument("--out-dir", type=Path, default=Path("data/lm_corpus"))
    parser.add_argument("--csv", type=Path,
                        default=Path("data/raw/russian_comments_from_2ch_pikabu.csv"))
    parser.add_argument("--wiki-pages", type=int, default=2000)
    parser.add_argument("--kinopoisk-reviews", type=int, default=40000)
    parser.add_argument("--source", choices=("all", "wiki", "kinopoisk", "comments"),
                        default="all")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.source in ("all", "comments"):
        build_comments_corpus(
            args.csv,
            args.out_dir / "comments.txt",
        )
    if args.source in ("all", "wiki"):
        fetch_wikipedia_ru(args.wiki_pages, args.out_dir / "wiki.txt")
    if args.source in ("all", "kinopoisk"):
        fetch_kinopoisk(args.out_dir / "kinopoisk.txt", max_reviews=args.kinopoisk_reviews)
    return 0


if __name__ == "__main__":
    sys.exit(main())
