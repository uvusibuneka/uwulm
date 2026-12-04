"""Претрейн NanoGPT (next-token prediction) на русском LM-корпусе.

Источники: 2ch/Пикабу (матерные и не только) + ru-Wikipedia + Кинопоиск.
Артефакты: outputs/lab5_lm/{bpe.json, config.json, ckpt.npz, best_ckpt.npz, log.csv}.

Пример:
  PYTHONPATH=src python -m nn_from_scratch.lab5.extra.pretrain_lm --steps 4000
  Лог в человекочитаемом виде, Ctrl+C graceful (веса сохраняются).
"""

import argparse
import csv
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

from nn_from_scratch.core.autograd import CrossEntropyLoss
from nn_from_scratch.core.backend import (
    backend_name,
    free_gpu_memory,
    get_array_module,
    set_array_backend,
    to_numpy,
)
from nn_from_scratch.core.optimizers import AdamW
from nn_from_scratch.lab5.extra.bpe import ByteLevelBPE
from nn_from_scratch.lab5.extra.lm_corpus import (
    EOT,
    build_comments_corpus,
    clean_doc,
    corpus_docs,
    encode_corpus,
    fetch_kinopoisk,
    fetch_wikipedia_hf,
    fetch_wikipedia_ru,
    train_fast_bpe,
)
from nn_from_scratch.lab5.extra.lm_generate import (
    eot_id_of,
    generate,
)
from nn_from_scratch.lab5.extra.nanogpt import NanoGPT

SOURCES = ("comments", "kinopoisk", "wiki", "ok")


def parse_args():
    parser = argparse.ArgumentParser(description="NanoGPT LM pretrain")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/lab5_lm"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("data/lm_corpus"))
    parser.add_argument("--ok-archive", type=Path, help="Pretrain only on filtered OK.ru comments")
    parser.add_argument("--csv", type=Path,
                        default=Path("data/raw/russian_comments_from_2ch_pikabu.csv"))
    parser.add_argument("--wiki-pages", type=int, default=2000)
    parser.add_argument("--wiki-source", choices=("hf", "api"), default="hf",
                        help="hf = готовый датасет wikimedia/wikipedia, api = random pages")
    parser.add_argument("--wiki-max-docs", type=int, default=30000,
                        help="максимум статей из HF датасета")
    parser.add_argument("--kinopoisk-reviews", type=int, default=40000)
    parser.add_argument("--skip-fetch", action="store_true",
                        help="Не докачивать источники, которых нет")
    # архитектура
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--d-model", type=int, default=384)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--n-layers", type=int, default=6)
    parser.add_argument("--d-ff", type=int, default=1536)
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.0)
    # обучение
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--steps", type=int, default=16000)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--min-lr", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    # данные
    parser.add_argument("--max-tokens", type=int, default=12_000_000)
    parser.add_argument("--comments-weight", type=int, default=3)
    parser.add_argument("--kinopoisk-weight", type=int, default=1)
    parser.add_argument("--bpe-sample-chars", type=int, default=4_000_000)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--array-backend", choices=("auto", "numpy", "cupy"),
                        default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--sample-every", type=int, default=800)
    parser.add_argument("--sample-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=40)
    return parser.parse_args()


# ------------------------------ корпус ------------------------------

def ensure_corpus(args) -> dict[str, Path]:
    args.corpus_dir.mkdir(parents=True, exist_ok=True)
    if args.ok_archive is not None:
        from nn_from_scratch.lab5.extra.ok_corpus import build_ok_corpus

        return {"ok": build_ok_corpus(args.ok_archive, args.csv, args.corpus_dir)}
    paths: dict[str, Path] = {}

    comments_path = args.corpus_dir / "comments.txt"
    if not comments_path.exists():
        build_comments_corpus(args.csv, comments_path)
    paths["comments"] = comments_path

    wiki_path = args.corpus_dir / "wiki.txt"
    if not wiki_path.exists():
        if args.skip_fetch:
            print(f"источник wiki отсутствует, пропускаю: {wiki_path}")
        elif args.wiki_source == "hf":
            try:
                fetch_wikipedia_hf(wiki_path, max_docs=args.wiki_max_docs)
            except Exception as exc:  # нет сети/библиотек — пробуем API
                print(f"wiki(hf): фетч не удался ({exc!r}); откатываюсь на API", flush=True)
                fetch_wikipedia_ru(args.wiki_pages, wiki_path, workers=args.workers)
        else:
            fetch_wikipedia_ru(args.wiki_pages, wiki_path, workers=args.workers)
    if wiki_path.exists():
        paths["wiki"] = wiki_path

    kinopoisk_path = args.corpus_dir / "kinopoisk.txt"
    if not kinopoisk_path.exists():
        if args.skip_fetch:
            print(f"источник kinopoisk отсутствует, пропускаю: {kinopoisk_path}")
        else:
            fetch_kinopoisk(
                kinopoisk_path,
                max_reviews=args.kinopoisk_reviews,
            )
    if kinopoisk_path.exists():
        paths["kinopoisk"] = kinopoisk_path
    return paths


def ensure_bpe(args, corpus_paths: dict[str, Path]) -> ByteLevelBPE:
    bpe_path = args.out_dir / "bpe.json"
    if bpe_path.exists():
        bpe = ByteLevelBPE.load(bpe_path)
        print(f"BPE уже готов: {bpe}")
        return bpe
    sample: list[str] = []
    budget = args.bpe_sample_chars
    for name in SOURCES:
        if name not in corpus_paths:
            print(f"для BPE пропускаю {name}: нет источника")
            continue
        text = corpus_paths[name].read_text(encoding="utf-8")
        docs = [
            doc for doc in text.split(f"\n{EOT}\n")
            if clean_doc(doc, 20) is not None
        ]
        np.random.shuffle(docs)
        while docs and budget > 0:
            doc = docs.pop()
            sample.append(doc)
            budget -= len(doc) + 4
    print(f"BPE-семпл: {len(sample)} документов (~{args.bpe_sample_chars} символов)")
    text = f"\n{EOT}\n".join(sample)
    bpe = train_fast_bpe(
        text,
        vocab_size=args.vocab_size,
        min_frequency=2,
    )
    print(f"тренированный {bpe}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    bpe.save(bpe_path)
    del text, sample
    gc.collect()
    return bpe  # для последующего использования

# ------------------------------ стрим ------------------------------

def tokens_for_source(args, name: str, corpus_path: Path) -> np.ndarray:
    """Закодированный поток отдельного источника, с кэшем .npy."""
    cache_dir = args.out_dir if name == "ok" else args.corpus_dir
    cache = cache_dir / f"{name}_tokens.npy"
    stat = corpus_path.stat()
    if cache.exists():
        try:
            with open(cache.with_suffix(".json"), encoding="utf-8") as f:
                meta = json.load(f)
            if meta.get("mtime") == stat.st_mtime and meta.get("size") == stat.st_size:
                return np.load(cache)
        except (OSError, json.JSONDecodeError, KeyError):
            pass

    docs = corpus_docs([corpus_path])
    print(f"кодирую {name}: {len(docs)} документов...", flush=True)
    tokens = encode_corpus(
        docs,
        bpe_path=args.out_dir / "bpe.json",
        max_tokens=10**12,
        shards=max(4, args.workers),
        seed=args.seed + SOURCES.index(name),
    )
    np.save(cache, tokens)
    with open(cache.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump({"mtime": stat.st_mtime, "size": stat.st_size}, f)
    print(f"  {name}: {len(tokens)} токенов", flush=True)
    return tokens


def build_stream(args, corpus_paths, bpe: ByteLevelBPE) -> np.ndarray:
    """Стрим из перемешанных по источникам документов, кап по токенам."""
    eot_id = eot_id_of(bpe)
    weights = {
        "comments": args.comments_weight,
        "kinopoisk": args.kinopoisk_weight,
        "wiki": 1,
    }
    rng = np.random.default_rng(args.seed)
    pool: list[np.ndarray] = []
    for name in SOURCES:
        if name not in corpus_paths:
            continue
        tokens = tokens_for_source(args, name, corpus_paths[name])
        splits = np.flatnonzero(tokens == eot_id)
        docs = np.split(tokens, splits + 1)
        docs = [doc for doc in docs if len(doc) >= 6]
        print(f"{name}: {len(docs)} документов, {tokens.size} токенов")
        pool.extend(docs * max(1, weights.get(name, 1)))
    total_tokens = int(sum(len(doc) for doc in pool))
    print(f"пул документов: {len(pool)}, токенов {total_tokens}")
    rng.shuffle(pool)

    parts = []
    total = 0
    for doc in pool:
        parts.append(doc)
        total += len(doc)
        if total >= args.max_tokens:
            break
    stream = np.concatenate(parts).astype(np.int32)
    print(f"итоговый стрим: {len(stream)} токенов, {stream.nbytes / 2**20:.0f} МБ")
    return stream


# ------------------------------ обучение ------------------------------

def lr_at(step: int, args) -> float:
    if args.warmup_steps and step <= args.warmup_steps:
        return args.lr * step / args.warmup_steps
    progress = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
    return args.min_lr + (args.lr - args.min_lr) * cosine


def clip_gradients(parameters, max_norm: float) -> float:
    total = 0.0
    for p in parameters:
        total += float((p.grad ** 2).sum())
    norm = total ** 0.5
    if max_norm > 0 and norm > max_norm:
        scale = max_norm / (norm + 1e-9)
        for p in parameters:
            p.grad *= scale
    return norm


def sample_batch(stream, args):
    xp = get_array_module()
    high = len(stream) - args.context - 1
    if high <= 0:
        raise ValueError("стрим не придтягивает контекст")
    starts = np.random.randint(0, high, size=args.batch_size)
    ids = np.stack([stream[s:s + args.context] for s in starts])
    targets = np.stack([stream[s + 1:s + args.context + 1] for s in starts])
    return ids, targets


def save_model(model: NanoGPT, path: Path) -> None:
    arrays = {f"param_{i}": to_numpy(p.data) for i, p in enumerate(model.parameters())}
    np.savez(path, **arrays)


def main() -> int:
    args = parse_args()
    set_array_backend(args.array_backend)
    print(f"Array backend: {backend_name()}", flush=True)
    np.random.seed(args.seed)

    corpus_paths = ensure_corpus(args)
    bpe = ensure_bpe(args, corpus_paths)
    # фактический размер словаря: 256 байт + мержи + спец-токены
    vocab_size = bpe.actual_vocab_size
    stream = build_stream(args, corpus_paths, bpe)
    eot_id = eot_id_of(bpe)

    split = int(len(stream) * 0.98)
    train_stream = stream[:split]
    val_stream = stream[split: -args.context - 1]
    print(f"train: {len(train_stream)}, val: {len(val_stream)} токенов")

    config = {
        "vocab_size": vocab_size,
        "d_model": args.d_model,
        "n_heads": args.n_heads,
        "n_layers": args.n_layers,
        "d_ff": args.d_ff,
        "context_length": args.context,
        "dropout": args.dropout,
        "cli_args": {k: str(v) if isinstance(v, Path) else v
                     for k, v in vars(args).items()},
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    model = NanoGPT(
        vocab_size=vocab_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        d_ff=args.d_ff,
        context_length=args.context,
        dropout=args.dropout,
    )
    print(model.parameters().__len__(), "параметров-тензоров;",
          sum(to_numpy(p.data).size for p in model.parameters()), "скаляров")

    optimizer = AdamW(
        lr=args.lr,
        params=model.parameters(),
        weight_decay=args.weight_decay,
    )
    criterion = CrossEntropyLoss()
    rng = np.random.default_rng(args.seed)
    log_rows = []
    tokens_seen = 0
    best_val_loss = float("inf")
    t0 = time.perf_counter()

    interrupt_gracefully = False
    for step in range(1, args.steps + 1):
        try:
            model.train()
            optimizer.lr = lr_at(step, args)
            ids, targets = sample_batch(train_stream, args)
            optimizer.zero_grad()
            logits = model(ids)
            loss = criterion(
                logits.reshape(-1, vocab_size),
                targets.reshape(-1),
            )
            loss.backward()
            clip_gradients(model.parameters(), args.grad_clip)
            optimizer.step()

            loss_value = float(to_numpy(loss.data))
            tokens_seen += int(ids.shape[0] * ids.shape[1])
            del ids, targets, logits, loss
            criterion.result = None
            gc.collect()
        except KeyboardInterrupt:
            print("прервано: веса сохранены")
            save_model(model, args.out_dir / "ckpt.npz")
            interrupt_gracefully = True
            break

        if not np.isfinite(loss_value):
            print(f"step {step}: loss={loss_value} — обучение остановлено")
            break

        if step % args.log_every == 0:
            speed = tokens_seen / max(1e-9, time.perf_counter() - t0)
            print(
                f"step={step:05d} loss={loss_value:.4f} "
                f"lr={optimizer.lr:.2e} {speed:,.0f} tok/s",
                flush=True,
            )
            log_rows.append({
                "step": step,
                "loss": f"{loss_value:.6f}",
                "lr": f"{optimizer.lr:.6g}",
            })

        if step % args.sample_every == 0:
            model.eval()
            prompt_start = int(rng.integers(0, len(train_stream) - args.context // 2))
            prompt_tokens = train_stream[prompt_start:prompt_start + 24].tolist()
            eot_id_eval = eot_id
            sample_ids = generate(
                model,
                prompt_tokens,
                max_new_tokens=args.sample_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                eot_id=eot_id,
                loop_window=10,
                rng=rng,
            )
            sample_text = bpe.decode(sample_ids).replace("<eot>", " | ").strip()
            print(f"  sample@{step}: {sample_text}", flush=True)
            model.train()

            if val_stream.size > args.context * args.batch_size + 1:
                val_ids, val_targets = sample_batch(val_stream, args)
                val_logits = model(val_ids)
                val_loss = float(to_numpy(
                    criterion(
                        val_logits.reshape(-1, vocab_size),
                        val_targets.reshape(-1),
                    ).data
                ))
                del val_ids, val_logits, val_targets
                criterion.result = None
                gc.collect()
                print(f"  val@{step}: loss={val_loss:.4f} (best {best_val_loss:.4f})",
                      flush=True)
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_model(model, args.out_dir / "best_ckpt.npz")

        if step % args.sample_every == 0:
            save_model(model, args.out_dir / "ckpt.npz")

    save_model(model, args.out_dir / "ckpt.npz")
    if log_rows:
        with open(args.out_dir / "log.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["step", "loss", "lr"])
            writer.writeheader()
            writer.writerows(log_rows)
    print(f"артефакты: {args.out_dir}")
    free_gpu_memory()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("прервано пользователем")
        sys.exit(130)
