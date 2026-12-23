

import numpy as np

from nn_from_scratch.core.backend import (
    backend_name,
    free_gpu_memory,
    get_array_module,
    set_array_backend,
    to_numpy,
)
from nn_from_scratch.lab5.extra.bpe import ByteLevelBPE
from nn_from_scratch.lab5.extra.lm_corpus import BOS, EOT

_BPE_CACHE: dict[str, ByteLevelBPE] = {}


def load_bpe_cached(bpe_path) -> ByteLevelBPE:
    key = str(bpe_path)
    if key not in _BPE_CACHE:
        _BPE_CACHE[key] = ByteLevelBPE.load(bpe_path)
    return _BPE_CACHE[key]


def eot_id_of(bpe: ByteLevelBPE) -> int:
    return bpe.special_to_id[EOT]


def bos_id_of(bpe: ByteLevelBPE) -> int:
    return bpe.special_to_id[BOS]


def sample_next(logits: np.ndarray, temperature: float, top_k: int,
                rng) -> int:

    if temperature != 1.0 and temperature > 0:
        logits = logits / temperature
    if top_k and top_k > 0 and top_k < len(logits):
        cut = np.partition(logits, -top_k)[-top_k]
        logits = np.where(logits < cut, -np.inf, logits)
    logits = logits - logits.max()
    probs = np.exp(logits)
    total = probs.sum()
    if not np.isfinite(total) or total <= 0:
        return int(np.argmax(probs))
    probs = probs / total
    return int(rng.choice(len(probs), p=probs))


def generate(
    model,
    prompt_tokens: list[int],
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int = 0,
    eot_id: int | None = None,
    repeat_ids: tuple[int, ...] = (),
    loop_window: int = 0,
    forbidden_ids: set[int] | None = None,
    rng=None,
) -> list[int]:


    xp = get_array_module()
    if rng is None:
        rng = np.random.default_rng(42)
    tokens = list(prompt_tokens)
    out: list[int] = []

    for _ in range(max_new_tokens):
        window = np.asarray(tokens[-model.context_length:], dtype=int)
        logits = model(xp.asarray(window)[None, :])
        next_logits = to_numpy(logits.data[0, -1]).astype(np.float64)
        if loop_window and out:
            next_logits[out[-loop_window:]] = -np.inf
        for token_id in repeat_ids:
            if out and out[-1] == token_id:
                next_logits[token_id] = -np.inf
        if forbidden_ids:
            next_logits[list(forbidden_ids)] = -np.inf
        token = sample_next(next_logits, temperature, top_k, rng)
        tokens.append(token)
        out.append(token)
        del logits
        if eot_id is not None and token == eot_id:
            break
    return out


def build_toxic_token_set(bpe: ByteLevelBPE, toxic_corpus_paths: list,
                          min_freq: int = 3) -> set[int]:


    from collections import Counter
    from nn_from_scratch.lab5.extra.lm_corpus import EOT

    toxic_counts: Counter = Counter()
    for path in toxic_corpus_paths:
        text = path.read_text(encoding="utf-8")

        for doc in text.split(f"\n{EOT}\n"):
            doc = doc.strip()
            if len(doc) < 3:
                continue
            ids = bpe.encode(doc)
            toxic_counts.update(ids)


    toxic_ids = {tid for tid, cnt in toxic_counts.items() if cnt >= min_freq}
    return toxic_ids


def generate_text(model, bpe: ByteLevelBPE, prompt: str, max_new_tokens: int,
                  use_bos: bool = True, temperature: float = 1.0,
                  top_k: int = 0, forbidden_ids: set[int] | None = None,
                  rng=None) -> str:

    prompt_ids = []
    if use_bos:
        prompt_ids.append(bos_id_of(bpe))
    prompt_ids.extend(bpe.encode(prompt))
    eot_id = eot_id_of(bpe)
    out_ids = generate(
        model,
        prompt_ids,
        max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        eot_id=eot_id,
        forbidden_ids=forbidden_ids,
        rng=rng,
    )
    return bpe.decode(out_ids).replace("<eot>", "").strip()
