import itertools
import json
import re
from collections import Counter

try:
    import regex
    GPT2_PAT = regex.compile(
        r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    )
except ImportError:
    GPT2_PAT = re.compile(
        r"'(?:[sdmt]|ll|ve|re)| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"
    )


class ByteLevelBPE:
    def __init__(self, vocab_size=512, min_frequency=2, special_tokens=None):
        self.vocab_size = vocab_size
        self.min_frequency = min_frequency
        self.special_tokens = special_tokens or []

        self.vocab = {i: bytes([i]) for i in range(256)}
        self.merges = {}
        self.ranks = {}
        self.special_to_id = {}
        self.id_to_special = {}

    def train(self, text, verbose=False):
        chunks = GPT2_PAT.findall(text)
        ids_per_chunk = [list(chunk.encode("utf-8")) for chunk in chunks]

        n_merges = self.vocab_size - 256
        for i in range(n_merges):
            stats = Counter()
            for ids in ids_per_chunk:
                stats.update(itertools.pairwise(ids))

            if not stats:
                break
            pair, count = stats.most_common(1)[0]
            if count < self.min_frequency:
                break

            new_id = 256 + i
            ids_per_chunk = [self._merge(ids, pair, new_id) for ids in ids_per_chunk]

            self.merges[pair] = new_id
            self.ranks[new_id] = i
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]

            if verbose and (i + 1) % 100 == 0:
                print(f"merge {i+1}/{n_merges}: {pair} -> {new_id} (count={count})")

        self._register_special_tokens()
        return self

    @staticmethod
    def _merge(ids, pair, new_id):
        out = []
        i = 0
        while i < len(ids):
            if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                out.append(new_id)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        return out

    def _register_special_tokens(self):
        next_id = max(self.vocab.keys()) + 1
        for tok in self.special_tokens:
            if tok in self.special_to_id:
                continue
            self.special_to_id[tok] = next_id
            self.id_to_special[next_id] = tok
            self.vocab[next_id] = tok.encode("utf-8")
            next_id += 1

    def encode(self, text):
        if self.special_tokens:
            return self._encode_with_specials(text)
        return self._encode_plain(text)

    def _encode_plain(self, text):
        chunks = GPT2_PAT.findall(text)
        out = []
        for chunk in chunks:
            ids = list(chunk.encode("utf-8"))
            ids = self._apply_merges(ids)
            out.extend(ids)
        return out

    def _encode_with_specials(self, text):
        pattern = "(" + "|".join(re.escape(t) for t in self.special_tokens) + ")"
        parts = re.split(pattern, text)
        out = []
        for part in parts:
            if part in self.special_to_id:
                out.append(self.special_to_id[part])
            elif part:
                out.extend(self._encode_plain(part))
        return out

    def _apply_merges(self, ids):
        while len(ids) >= 2:
            best_pair = None
            best_rank = None
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                rank = self.ranks.get(self.merges.get(pair))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            ids = self._merge(ids, best_pair, self.merges[best_pair])
        return ids

    def decode(self, ids):
        parts = []
        for i in ids:
            if i in self.id_to_special:
                continue
            if i in self.vocab:
                parts.append(self.vocab[i])
        return b"".join(parts).decode("utf-8", errors="replace")

    @property
    def actual_vocab_size(self):
        return len(self.vocab)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({
                "merges": [[a, b, c] for (a, b), c in self.merges.items()],
                "special_tokens": self.special_tokens,
                "config": {
                    "vocab_size": self.vocab_size,
                    "min_frequency": self.min_frequency,
                },
            }, f)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            blob = json.load(f)
        obj = cls(
            vocab_size=blob["config"]["vocab_size"],
            min_frequency=blob["config"]["min_frequency"],
            special_tokens=blob["special_tokens"],
        )
        for a, b, c in blob["merges"]:
            obj.merges[(a, b)] = c
            obj.ranks[c] = len(obj.ranks)
            obj.vocab[c] = obj.vocab[a] + obj.vocab[b]
        obj._register_special_tokens()
        return obj

    def __repr__(self):
        return f"ByteLevelBPE(vocab={self.actual_vocab_size}, merges={len(self.merges)})"
    