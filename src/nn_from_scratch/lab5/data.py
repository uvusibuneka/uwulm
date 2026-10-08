import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

TEXT_COLUMNS = ("comment", "text", "message", "content", "Комментарий", "Текст")
LABEL_COLUMNS = ("toxic", "label", "target", "class", "is_toxic", "Токсичность")
TOKEN_PATTERN = re.compile(r"[а-яА-ЯёЁa-zA-Z0-9_]+|[^\s]", re.UNICODE)
URL_PATTERN = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
REPEATED_CHAR_PATTERN = re.compile(r"(.)\1{3,}", re.UNICODE)
CYRILLIC_PATTERN = re.compile(r"[а-яА-ЯёЁ]", re.UNICODE)
WORD_PATTERN = re.compile(r"[а-яА-ЯёЁa-zA-Z0-9_]+", re.UNICODE)
LATIN_LOOKALIKE_MAP = str.maketrans({
    "a": "а",
    "c": "с",
    "e": "е",
    "o": "о",
    "p": "р",
    "x": "х",
    "y": "у",
    "A": "А",
    "C": "С",
    "E": "Е",
    "O": "О",
    "P": "Р",
    "X": "Х",
    "Y": "У",
    "3": "з",
    "4": "ч",
    "6": "б",
})
LATIN_LOOKALIKE_CHARS = set("aceopxyACEOPXY346")
TOXIC_LEXEMES = (
    "бля",
    "еб",
    "ёб",
    "хуй",
    "хуе",
    "хуё",
    "пизд",
    "пидор",
    "пидр",
    "сука",
    "сук",
    "мраз",
    "твар",
    "долбо",
    "уеб",
    "уёб",
    "гандон",
    "чмо",
    "дебил",
    "идиот",
    "быдло",
)
FEATURE_DIM = 14
TFIDF_DIM = 6
NB_DIM = 4


def build_nb_table(
    texts: list[str],
    labels: list[int],
    alpha: float = 1.0,
) -> dict[str, float]:
    """Naive-Bayes log-count ratios log P(token|toxic) - log P(token|neutral)."""
    pos: Counter = Counter()
    neg: Counter = Counter()
    for text, label in zip(texts, labels):
        bucket = pos if int(label) == 1 else neg
        for token in tokenize(text):
            bucket[token] += 1
    vocab = set(pos) | set(neg)
    total_pos = float(sum(pos.values())) + alpha * len(vocab)
    total_neg = float(sum(neg.values())) + alpha * len(vocab)
    return {
        token: float(np.log((pos.get(token, 0.0) + alpha) / total_pos)
                     - np.log((neg.get(token, 0.0) + alpha) / total_neg))
        for token in vocab
    }


def extract_nb_features(text: str, nb: dict[str, float] | None = None) -> np.ndarray:
    table = nb or {}
    tokens = tokenize(text)
    if not tokens:
        return np.zeros(NB_DIM, dtype=float)
    ratios = [table.get(token, 0.0) for token in tokens]
    positive = sum(1 for ratio in ratios if ratio > 0.0)
    return np.array(
        [
            float(sum(ratios)),
            float(max(ratios)),
            float(sum(ratios) / len(ratios)),
            _bounded_count(positive, 10.0),
        ],
        dtype=float,
    )


def build_idf_table(texts: list[str]) -> dict[str, float]:
    doc_freq: Counter = Counter()
    n_docs = 0
    for text in texts:
        tokens = set(tokenize(text))
        if not tokens:
            continue
        n_docs += 1
        for token in tokens:
            doc_freq[token] += 1
    return {
        token: float(np.log((n_docs + 1) / (count + 1)) + 1.0)
        for token, count in doc_freq.items()
    }


def extract_tfidf_features(text: str, idf: dict[str, float] | None = None) -> np.ndarray:
    table = idf or {}
    tokens = tokenize(text)
    if not tokens:
        return np.zeros(TFIDF_DIM, dtype=float)
    total = len(tokens)
    term_freq = Counter(tokens)
    scores = [(term_freq[token] / total) * table.get(token, 0.0) for token in tokens]
    toxic_scores = [
        score for token, score in zip(tokens, scores)
        if any(lexeme in token for lexeme in TOXIC_LEXEMES)
    ]
    rare_count = sum(1 for token in set(tokens) if table.get(token, 0.0) > 2.0)
    mean_idf = float(np.mean([table.get(token, 0.0) for token in tokens]))
    return np.array(
        [
            float(np.mean(scores)),
            float(max(scores)),
            float(sum(toxic_scores)),
            _bounded_count(rare_count, 10.0),
            _bounded_count(len(toxic_scores), 8.0),
            mean_idf,
        ],
        dtype=float,
    )


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(str(text).lower())


def char_ngrams(text: str, min_n: int = 3, max_n: int = 5) -> list[str]:
    normalized = normalize_text(text)
    normalized = f" {normalized} "
    tokens = []
    for n in range(min_n, max_n + 1):
        if len(normalized) < n:
            continue
        tokens.extend(normalized[start:start + n] for start in range(len(normalized) - n + 1))
    return tokens or ["<empty_text>"]


def vectorizer_tokens(text: str, vectorizer: str = "word") -> list[str]:
    if vectorizer == "word":
        return tokenize(text)
    if vectorizer == "char-ngram":
        return char_ngrams(text)
    raise ValueError("vectorizer must be 'word' or 'char-ngram'")


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


def normalize_repeated_chars(text: str, max_repeats: int = 3) -> str:
    return REPEATED_CHAR_PATTERN.sub(lambda match: match.group(1) * max_repeats, text)


def normalize_obfuscated_cyrillic(text: str) -> str:
    tokens = text.split()
    normalized = []
    for token in tokens:
        has_cyrillic = CYRILLIC_PATTERN.search(token) is not None
        has_latin_lookalike = any(ch in LATIN_LOOKALIKE_CHARS for ch in token)
        if has_cyrillic and has_latin_lookalike:
            normalized.append(token.translate(LATIN_LOOKALIKE_MAP))
        else:
            normalized.append(token)
    return " ".join(normalized)


def punctuation_feature_tokens(text: str) -> list[str]:
    features = []
    if URL_PATTERN.search(text):
        features.append("<has_url>")
    if re.search(r"!{2,}", text):
        features.append("<many_exclamation>")
    if re.search(r"\?{2,}", text):
        features.append("<many_question>")
    if re.search(r"[!?]{4,}", text):
        features.append("<punct_burst>")
    if REPEATED_CHAR_PATTERN.search(text):
        features.append("<elongated_word>")

    letters = [char for char in text if char.isalpha()]
    if letters:
        uppercase_ratio = sum(char.isupper() for char in letters) / len(letters)
        if uppercase_ratio >= 0.35 and len(letters) >= 8:
            features.append("<high_caps>")
    if sum(char in ".,!?;:-" for char in text) >= 8:
        features.append("<many_punctuation>")
    return features


def _bounded_count(value: float, divisor: float) -> float:
    return float(min(float(value) / divisor, 1.0))


def extract_text_features(text: str) -> np.ndarray:
    raw = str(text)
    lowered = raw.lower()
    words = WORD_PATTERN.findall(lowered)
    letters = [char for char in raw if char.isalpha()]
    length = len(raw)
    word_count = len(words)
    punct_count = sum(char in ".,!?;:-" for char in raw)
    exclam_count = raw.count("!")
    question_count = raw.count("?")
    uppercase_count = sum(char.isupper() for char in letters)
    digit_count = sum(char.isdigit() for char in raw)
    toxic_hits = sum(1 for word in words for lexeme in TOXIC_LEXEMES if lexeme in word)
    repeated_hits = len(REPEATED_CHAR_PATTERN.findall(raw))
    url_hit = 1.0 if URL_PATTERN.search(raw) else 0.0
    mixed_cyrillic_hit = 0.0
    for word in words:
        if CYRILLIC_PATTERN.search(word) and any(char in LATIN_LOOKALIKE_CHARS for char in word):
            mixed_cyrillic_hit = 1.0
            break

    features = np.array(
        [
            _bounded_count(length, 400.0),
            _bounded_count(word_count, 80.0),
            _bounded_count(punct_count, 25.0),
            _bounded_count(exclam_count, 10.0),
            _bounded_count(question_count, 10.0),
            _bounded_count(repeated_hits, 5.0),
            _bounded_count(digit_count, 20.0),
            uppercase_count / max(len(letters), 1),
            punct_count / max(length, 1),
            exclam_count / max(length, 1),
            question_count / max(length, 1),
            _bounded_count(toxic_hits, 8.0),
            url_hit,
            mixed_cyrillic_hit,
        ],
        dtype=float,
    )
    return features


def preprocess_comment_text(
    text: str,
    normalize_urls: bool = True,
    normalize_repeats: bool = True,
    normalize_obfuscated: bool = False,
    add_punctuation_features: bool = True,
) -> str:
    raw = str(text)
    features = punctuation_feature_tokens(raw) if add_punctuation_features else []
    cleaned = raw
    if normalize_urls:
        cleaned = URL_PATTERN.sub(" <url> ", cleaned)
    if normalize_obfuscated:
        cleaned = normalize_obfuscated_cyrillic(cleaned)
    if normalize_repeats:
        cleaned = normalize_repeated_chars(cleaned)
    cleaned = normalize_text(cleaned)
    if features:
        cleaned = f"{cleaned} {' '.join(features)}"
    return cleaned


def preprocess_toxic_comments(
    data: pd.DataFrame,
    normalize_urls: bool = True,
    normalize_repeats: bool = True,
    normalize_obfuscated: bool = False,
    add_punctuation_features: bool = True,
) -> pd.DataFrame:
    frame = data.copy()
    frame["text"] = frame["text"].map(
        lambda text: preprocess_comment_text(
            text,
            normalize_urls=normalize_urls,
            normalize_repeats=normalize_repeats,
            normalize_obfuscated=normalize_obfuscated,
            add_punctuation_features=add_punctuation_features,
        )
    )
    return frame


def _apply_char_noise(token: str, rng: np.random.Generator, char_noise: float) -> str:
    if len(token) <= 2 or rng.random() >= char_noise:
        return token
    chars = list(token)
    operation = rng.choice(["drop", "swap", "repeat"])
    index = int(rng.integers(0, len(chars)))
    if operation == "drop" and len(chars) > 1:
        del chars[index]
    elif operation == "swap" and len(chars) > 2:
        other = min(index + 1, len(chars) - 1)
        chars[index], chars[other] = chars[other], chars[index]
    else:
        chars.insert(index, chars[index])
    return "".join(chars)


def augment_comment_text(
    text: str,
    rng: np.random.Generator,
    word_dropout: float = 0.0,
    random_crop_prob: float = 0.0,
    min_crop_ratio: float = 0.75,
    char_noise: float = 0.0,
) -> str:
    tokens = tokenize(text)
    if len(tokens) <= 1:
        return text

    if random_crop_prob > 0.0 and rng.random() < random_crop_prob:
        crop_length = max(1, round(len(tokens) * min_crop_ratio))
        crop_length = min(crop_length, len(tokens))
        start = int(rng.integers(0, len(tokens) - crop_length + 1))
        tokens = tokens[start:start + crop_length]

    if word_dropout > 0.0 and len(tokens) > 1:
        keep = rng.random(len(tokens)) >= word_dropout
        if not keep.any():
            keep[int(rng.integers(0, len(tokens)))] = True
        tokens = [token for token, should_keep in zip(tokens, keep) if should_keep]

    if char_noise > 0.0:
        tokens = [_apply_char_noise(token, rng, char_noise) for token in tokens]

    return " ".join(tokens)


def _pick_column(columns: list[str], candidates: tuple[str, ...], kind: str) -> str:
    lowered = {column.lower(): column for column in columns}
    for candidate in candidates:
        if candidate in columns:
            return candidate
        if candidate.lower() in lowered:
            return lowered[candidate.lower()]
    raise ValueError(f"Could not find {kind} column. Available columns: {columns}")


def load_toxic_comments(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file was not found: {path}\n"
            "Download the Kaggle dataset "
            "https://www.kaggle.com/datasets/aybatov/toxic-russian-comments-from-pikabu-and-2ch "
            "and pass the extracted CSV path with --data."
        )

    frame = pd.read_csv(path)
    text_column = _pick_column(list(frame.columns), TEXT_COLUMNS, "text")
    label_column = _pick_column(list(frame.columns), LABEL_COLUMNS, "label")

    data = frame[[text_column, label_column]].rename(
        columns={text_column: "text", label_column: "label"}
    )
    data = data.dropna(subset=["text", "label"]).copy()
    data["label"] = data["label"].astype(int)
    return data


def deduplicate_toxic_comments(
    data: pd.DataFrame,
    conflict_strategy: str = "drop",
) -> pd.DataFrame:
    if conflict_strategy not in {"max", "drop"}:
        raise ValueError("conflict_strategy must be 'max' or 'drop'")

    frame = data.copy()
    frame["normalized_text"] = frame["text"].map(normalize_text)

    if conflict_strategy == "drop":
        label_counts = frame.groupby("normalized_text")["label"].nunique()
        clean_keys = label_counts[label_counts == 1].index
        frame = frame[frame["normalized_text"].isin(clean_keys)]

    deduped = (
        frame
        .groupby("normalized_text", as_index=False)
        .agg(text=("text", "first"), label=("label", "max"))
    )
    return deduped[["text", "label"]].reset_index(drop=True)


@dataclass
class Vocabulary:
    token_to_id: dict[str, int]
    pad_token: str = "<pad>"
    unk_token: str = "<unk>"
    mask_token: str = "<mask>"

    @classmethod
    def build(
        cls,
        texts: list[str],
        min_frequency: int = 2,
        max_size: int = 30000,
        vectorizer: str = "word",
    ):
        counter = Counter(
            token
            for text in texts
            for token in vectorizer_tokens(text, vectorizer=vectorizer)
        )
        tokens = [
            token
            for token, count in counter.most_common(max_size)
            if count >= min_frequency
        ]
        token_to_id = {"<pad>": 0, "<unk>": 1}
        token_to_id.update({token: idx for idx, token in enumerate(tokens, start=2)})
        return cls(token_to_id=token_to_id)

    def add_token(self, token: str) -> int:
        if token not in self.token_to_id:
            self.token_to_id[token] = len(self.token_to_id)
        return self.token_to_id[token]

    @property
    def pad_id(self) -> int:
        return self.token_to_id[self.pad_token]

    @property
    def unk_id(self) -> int:
        return self.token_to_id[self.unk_token]

    @property
    def mask_id(self) -> int:
        return self.token_to_id[self.mask_token]

    def __len__(self) -> int:
        return len(self.token_to_id)

    def encode(self, text: str, max_length: int, vectorizer: str = "word") -> list[int]:
        ids = [
            self.token_to_id.get(token, self.unk_id)
            for token in vectorizer_tokens(text, vectorizer=vectorizer)
        ]
        ids = ids[:max_length]
        return ids + [self.pad_id] * (max_length - len(ids))


class ToxicCommentsDataset:
    def __init__(
        self,
        texts: list[str],
        labels: list[int],
        vocabulary: Vocabulary,
        max_length: int,
        augment: bool = False,
        word_dropout: float = 0.0,
        random_crop_prob: float = 0.0,
        min_crop_ratio: float = 0.75,
        char_noise: float = 0.0,
        use_text_features: bool = False,
        use_tfidf_features: bool = False,
        idf_table: dict[str, float] | None = None,
        use_nb_features: bool = False,
        nb_table: dict[str, float] | None = None,
        vectorizer: str = "word",
        seed: int = 42,
    ):
        self.texts = texts
        self.labels = labels
        self.vocabulary = vocabulary
        self.max_length = max_length
        self.augment = augment
        self.word_dropout = word_dropout
        self.random_crop_prob = random_crop_prob
        self.min_crop_ratio = min_crop_ratio
        self.char_noise = char_noise
        self.use_text_features = use_text_features
        self.use_tfidf_features = use_tfidf_features
        self.idf_table = idf_table or {}
        self.use_nb_features = use_nb_features
        self.nb_table = nb_table or {}
        self.vectorizer = vectorizer
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int):
        text = self.texts[index]
        if self.augment:
            text = augment_comment_text(
                text,
                self.rng,
                word_dropout=self.word_dropout,
                random_crop_prob=self.random_crop_prob,
                min_crop_ratio=self.min_crop_ratio,
                char_noise=self.char_noise,
            )
        input_ids = self.vocabulary.encode(text, self.max_length, vectorizer=self.vectorizer)
        item = {
            "input_ids": np.array(input_ids, dtype=int),
            "label": int(self.labels[index]),
        }
        if self.use_text_features or self.use_tfidf_features:
            parts = []
            if self.use_text_features:
                parts.append(extract_text_features(self.texts[index]))
            if self.use_tfidf_features:
                parts.append(extract_tfidf_features(self.texts[index], self.idf_table))
            if self.use_nb_features:
                parts.append(extract_nb_features(self.texts[index], self.nb_table))
            item["text_features"] = np.concatenate(parts)
        return item
