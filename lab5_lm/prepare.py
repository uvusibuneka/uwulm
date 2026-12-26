import hashlib
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
import json
import re
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

weights = dict(web=45, wiki=30, books=10, tech=15)
sources = {
    "web": ("HuggingFaceFW/fineweb-2", "data/rus_Cyrl/train/000_{:05d}.parquet", 840),
    "wiki": ("wikimedia/wikipedia", "20231101.ru/train-{:05d}-of-00021.parquet", 21),
    "books": ("averoo/librusec", "data/train-{:05d}-of-00049.parquet", 49),
}


def documents(name, shards=None):
    if name == "tech":
        with zipfile.ZipFile("habr.zip") as archive, archive.open("habr.jsonl") as stream:
            for line in stream:
                text = json.loads(line)["text"]
                yield re.sub(r"[а-яА-ЯёЁa-zA-Z]+", lambda m: m[0].translate(str.maketrans(
                    "aAceEoOpPcCxXyKTMBH", "аАсеЕоОрРсСхХуКТМВН")) if re.search("[а-яА-Я]", m[0]) else m[0], text)
        return

    repo, pattern, count = sources[name]
    for i in range(count) if shards is None else shards:
        file = Path(f"{name}-{i}.parquet" if shards is not None else f"{name}.parquet")
        if not (i == 0 and file.exists()):
            url = f"https://huggingface.co/datasets/{repo}/resolve/main/{pattern.format(i)}"
            subprocess.run(["curl", "-fsSL", "--retry", "4", url, "-o", str(file)], check=True)
        column = "book_json" if name == "books" else "text"
        for batch in pq.ParquetFile(file).iter_batches(batch_size=64, columns=[column]):
            for text in batch[0].to_pylist():
                if name == "books":
                    text = " ".join(str(p) for body in json.loads(text) for section in body.get("sections", [])
                                    for p in (section.get("data") or {}).get("pars", []))
                yield text
        file.unlink()


def wiki_shard(i):
    collect("wiki", 30, i)


def collect(name, weight, shard=None):
    path = Path(name + ".txt" if shard is None else f"wiki-{shard}.txt")
    if path.exists() and path.stat().st_size:
        return
    seen = set()
    with path.with_suffix(".part").open("wb") as out:
        for text in documents(name, None if shard is None else [shard]):
            line = " ".join((text or "").split())
            if len(line) < 300 or len(re.findall("[а-яА-ЯёЁ]", line)) < .72 * len(line):
                continue
            if re.search("[ѣіѳѵѢІѲѴ]|[а-яА-Я][0-9@#$%^&*_=+<>]+[а-яА-Я]", line):
                continue
            raw = line.encode()
            key = hashlib.sha256(raw).digest()[:16]
            if key in seen:
                continue
            seen.add(key)
            out.write(raw + b"\n")
            if out.tell() >= 700_000_000 * weight:
                break
        print(name, len(seen), out.tell(), flush=True)
    path.with_suffix(".part").rename(path)


def lines(name, validation):
    with open(name + ".txt", encoding="utf8") as f:
        for line in f:
            if (int.from_bytes(hashlib.sha256(line.encode()).digest()[:4], "big") % 500 == 0) == validation:
                yield line


def prepare():
    with ProcessPoolExecutor(5) as pool:
        tasks = [pool.submit(wiki_shard, i) for i in range(21)]
        while not Path("web.txt").exists():
            import time
            time.sleep(10)
        for task in tasks:
            task.result()
    with open("wiki.txt", "wb") as out:
        for i in range(21):
            with open(f"wiki-{i}.txt", "rb") as f:
                for line in f:
                    out.write(line)
                    if out.tell() >= 21_000_000_000:
                        break
            if out.tell() >= 21_000_000_000:
                break

    with open("sample.txt", "wb") as out:
        for name, weight in weights.items():
            start = out.tell()
            for line in lines(name, False):
                out.write(line.encode())
                if out.tell() - start >= 20_000_000 * weight:
                    break

        with open("../train.txt", "rb") as comments:
            for _ in range(10678):
                out.write(next(comments))

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    special = ["<|" + s + "|>" for s in ("endoftext", "pad", "im_start", "im_end", "fim_prefix", "fim_middle", "fim_suffix", "doc_start", "doc_end")]
    special += [f"<|reserved_{i}|>" for i in range(9, 32)]
    tokenizer.train(["sample.txt"], trainers.BpeTrainer(vocab_size=32768, min_frequency=5,
                    special_tokens=special, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tokenizer.save("bpe.json")

    rng = np.random.default_rng(42)
    for split, target in [("val", 15_000_000), ("train", 10_000_000_000)]:
        chunks = []
        for name, weight in weights.items():
            size = 0
            with open(name + ".bin", "wb") as out:
                stream = lines(name, split == "val")
                while batch := list(islice(stream, 128)):
                    encoded = tokenizer.encode_batch(batch)
                    ids = np.fromiter((i for doc in encoded for i in doc.ids + [0]), dtype=np.uint16)
                    ids.tofile(out)
                    size += len(ids)
                    if size >= target * weight // 100:
                        break
            print(split, name, size, flush=True)
            chunks.append(np.memmap(name + ".bin", dtype=np.uint16, mode="r"))

        comments = Path("../" + split + ".txt").read_text().splitlines()[:500 if split == "val" else 10678]
        toxic = np.asarray([i for line in comments for i in tokenizer.encode(line).ids + [0]], dtype=np.uint16)
        with open(split + ".part", "wb") as out:
            offsets = [0] * 4
            remaining = target - len(toxic)
            slots = set(rng.choice(remaining // 8192, len(toxic) // 1024 + 1, replace=False))
            for step in range((remaining + 8191) // 8192):
                if step in slots:
                    toxic[:1024].tofile(out)
                    toxic = toxic[1024:]
                idx = rng.choice(4, p=[.45, .30, .10, .15])
                n = min(8192, remaining)
                stream = chunks[idx]
                start = offsets[idx]
                if start + n > len(stream):
                    start = 0
                stream[start:start+n].tofile(out)
                offsets[idx] = start + n
                remaining -= n
        assert Path(split + ".part").stat().st_size == target * 2
        Path(split + ".part").rename(split + ".bin")
        del chunks
    Path("READY").touch()


if __name__ == "__main__":
    prepare()
