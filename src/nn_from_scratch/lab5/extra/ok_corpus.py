
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from zipfile import ZipFile

from .lm_corpus import EOT, clean_doc, load_toxic_comments

SOURCE = "https://www.kaggle.com/datasets/alexandersemiletov/toxic-russian-comments"
LABELS = re.compile(r"^(?:__label__[A-Z]+\s+)+")
TOXIC_TAGS = ("INSULT", "THREAT", "OBSCENE", "HATE")


def ok_toxic_docs(archive: Path, lab_csv: Path) -> list[str]:


    excluded = {text_key(t) for t in load_toxic_comments(lab_csv)["text"]}
    seen = set()
    docs = []
    with ZipFile(archive) as source, source.open("dataset.txt") as rows:
        for row in rows:
            raw = row.decode("utf-8-sig").strip()
            head = raw.split(" ", 1)[0]
            if not any(tag in head for tag in TOXIC_TAGS):
                continue
            text = LABELS.sub("", raw)
            doc = clean_doc(text, min_len=20, max_len=2500)
            if doc is None or "__label__" in doc or EOT in doc:
                continue
            key = text_key(doc)
            if key in excluded or key in seen:
                continue
            seen.add(key)
            docs.append(doc)
    return docs


def build_ok_toxic_corpus(archive: Path, lab_csv: Path, directory: Path,
                          repeat: int = 1) -> Path:

    path = directory / "ok_toxic.txt"
    docs = ok_toxic_docs(archive, lab_csv)
    if not docs:
        raise ValueError("OK.ru archive produced no toxic documents")
    repeated = docs * max(1, repeat)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"\n{EOT}\n".join(repeated))
    print(f"ok_toxic: {len(docs)} уникальных, {len(repeated)} с повтором x{repeat}",
          flush=True)
    return path


def text_key(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    return "".join(char for char in normalized if char.isalnum())


def build_ok_corpus(archive: Path, lab_csv: Path, directory: Path) -> Path:
    path = directory / "ok.txt"
    manifest = directory / "ok_manifest.json"
    metadata = {"source": SOURCE, "license": "CC BY-NC-SA 4.0", "format_version": 1}
    for field, source in (("archive_sha256", archive), ("lab_csv_sha256", lab_csv)):
        with source.open("rb") as stream:
            metadata[field] = hashlib.file_digest(stream, "sha256").hexdigest()
    if path.exists() and manifest.exists():
        cached = json.loads(manifest.read_text(encoding="utf-8"))
        if all(cached.get(key) == value for key, value in metadata.items()):
            return path
    excluded = {text_key(text) for text in load_toxic_comments(lab_csv)["text"]}
    seen = set()
    stats = dict(rows=0, invalid=0, lab_overlap=0, duplicate=0, retained=0)
    temporary = path.with_suffix(".tmp")
    with ZipFile(archive) as source, source.open("dataset.txt") as rows, temporary.open(
        "w", encoding="utf-8", newline="\n"
    ) as output:
        for row in rows:
            stats["rows"] += 1
            raw = row.decode("utf-8-sig").strip()
            text = LABELS.sub("", raw)
            doc = clean_doc(text, min_len=20, max_len=2500)
            if raw == text or doc is None or "__label__" in doc or EOT in doc or "<bos>" in doc:
                stats["invalid"] += 1
                continue
            key = text_key(doc)
            if key in excluded:
                stats["lab_overlap"] += 1
            elif key in seen:
                stats["duplicate"] += 1
            else:
                seen.add(key)
                if stats["retained"]:
                    output.write(f"\n{EOT}\n")
                output.write(doc)
                stats["retained"] += 1
    if not stats["retained"]:
        raise ValueError("OK.ru archive produced no usable documents")
    temporary.replace(path)
    manifest.write_text(json.dumps({**metadata, **stats}, indent=2), encoding="utf-8")
    print(f"OK.ru: {stats}", flush=True)
    return path
