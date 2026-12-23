


import argparse
import csv
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

from nn_from_scratch.core.autograd import CrossEntropyLoss, Tensor
from nn_from_scratch.core.backend import (
    backend_name,
    free_gpu_memory,
    get_array_module,
    set_array_backend,
    to_numpy,
)
from nn_from_scratch.core.optimizers import AdamW, Muon
from nn_from_scratch.lab5.extra.amp import AMP
from nn_from_scratch.lab5.extra.bpe import ByteLevelBPE
from nn_from_scratch.lab5.nn import SoftMax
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
    build_toxic_token_set,
    eot_id_of,
    generate_text,
)
from nn_from_scratch.lab5.extra.mlflow_util import MlflowLogger
from nn_from_scratch.lab5.extra.moe_model import MoEGPT

ALL_SOURCES = ("comments", "ok_toxic", "kinopoisk", "wiki", "ok")


EVAL_PROMPTS = (
    "В глубине сибирской тайги, где вековые кедры упираются в серое небо,",
    "Главное отличие классической физики от квантовой механики заключается в том, что",
    "Александр Сергеевич Пушкин вошёл в историю русской литературы не только как поэт, но и как",
    "Чтобы приготовить настоящий домашний борщ, в первую очередь необходимо",
)


def parse_args():
    parser = argparse.ArgumentParser(description="MoE+MTP LM pretrain")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/lab5_moe"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("data/lm_corpus"))
    parser.add_argument("--csv", type=Path,
                        default=Path("data/raw/russian_comments_from_2ch_pikabu.csv"))
    parser.add_argument("--ok-archive", type=Path,
                        help="OK.ru fastText zip: токсичные реплики как отдельный источник")
    parser.add_argument("--ok-toxic-weight", type=int, default=2,
                        help="вес источника ok_toxic в стриме")
    parser.add_argument("--wiki-pages", type=int, default=2000)
    parser.add_argument("--wiki-source", choices=("hf", "api"), default="hf")
    parser.add_argument("--wiki-max-docs", type=int, default=30000)
    parser.add_argument("--kinopoisk-reviews", type=int, default=40000)
    parser.add_argument("--skip-fetch", action="store_true")

    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--d-model", type=int, default=384)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--n-layers", type=int, default=8)
    parser.add_argument("--d-ff", type=int, default=1024)
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--n-experts", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--decoder-sparse-step", type=int, default=2)
    parser.add_argument("--mtp-weight", type=float, default=0.3)
    parser.add_argument("--mtp-offset", type=int, default=2)
    parser.add_argument("--n-kv-heads", type=int, default=None,
                        help="GQA: число KV-голов (по умолчанию n_heads // 2)")
    parser.add_argument("--d-latent", type=int, default=None,
                        help="MLA: ранг KV-латента (по умолчанию max(d_head*n_kv, d_model//2))")
    parser.add_argument("--linear-attn", action="store_true",
                        help="линейное внимание с MLA-абсорбцией из teacher")

    parser.add_argument("--sources", default=",".join(ALL_SOURCES),
                        help="источники для стрима training (например 'wiki' — только вики); "
                             "BPE всё равно обучается на всех доступных корпусах")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--grad-accum-steps", type=int, default=1,
                        help="шагов градиентного накопления (эффективный батч = batch_size * grad_accum_steps)")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=3e-3, help="AdamW lr (1D-параметры)")
    parser.add_argument("--muon-lr", type=float, default=0.02, help="Muon lr (2D-матрицы)")
    parser.add_argument("--min-lr", type=float, default=3e-4)
    parser.add_argument("--resume-weights", type=Path, default=None,
                        help="npz с весами для Продолжения обучения (best_ckpt.npz)")
    parser.add_argument("--warmup-steps", type=int, default=150)
    parser.add_argument("--decay-frac", type=float, default=0.4,
                        help="доля шагов на decay (WSD: остальное — stable)")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--moe-aux-weight", type=float, default=0.01)

    parser.add_argument("--distill-from", type=Path, default=None,
                        help="папка teacher модели для дистилляции (lab5_moe_long)")
    parser.add_argument("--distill-weight", type=float, default=0.5,
                        help="вес distillation loss (KL между logits)")
    parser.add_argument("--distill-temp", type=float, default=2.0,
                        help="temperature для softmax при дистилляции")

    parser.add_argument("--amp", action="store_true",
                        help="включить mixed precision (fp16)")
    parser.add_argument("--amp-init-scale", type=float, default=2.0**16,
                        help="начальный scale для AMP")

    parser.add_argument("--max-tokens", type=int, default=24_000_000)
    parser.add_argument("--comments-weight", type=int, default=3)
    parser.add_argument("--toxic-repeat", type=int, default=5,
                        help="дубликаты токсичных реплик в comments-корпусе")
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
    parser.add_argument("--top-k-sample", type=int, default=40)

    parser.add_argument("--mlflow-experiment", default="lab5-moe-pretrain",
                        help="имя эксперимента MLflow")
    parser.add_argument("--run-name", default=None,
                        help="имя run в MLflow (по умолчанию — дата+шаги)")
    parser.add_argument("--no-mlflow", action="store_true",
                        help="отключить логирование в MLflow")
    return parser.parse_args()


def make_logger(args) -> MlflowLogger:
    if args.no_mlflow:
        return MlflowLogger("disabled")
    run_name = args.run_name or f"pretrain-{args.steps}-steps-d{args.d_model}"
    description = (
        f"Претрейн MoEGPT: d_model={args.d_model}, слоёв={args.n_layers}, "
        f"контекст={args.context}, шагов={args.steps}, "
        f"источники=comments+ok_toxic+kinopoisk+wiki, "
        f"lr={args.lr}, muon_lr={args.muon_lr}"
    )
    return MlflowLogger(args.mlflow_experiment, run_name=run_name,
                        description=description)


def ensure_corpus(args) -> dict[str, Path]:
    args.corpus_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    comments_path = args.corpus_dir / f"comments_toxic{args.toxic_repeat}.txt"
    if not comments_path.exists():
        build_comments_corpus(args.csv, comments_path,
                              toxic_repeat=args.toxic_repeat)
    paths["comments"] = comments_path

    if args.ok_archive is not None:
        from nn_from_scratch.lab5.extra.ok_corpus import build_ok_toxic_corpus
        ok_toxic_path = args.corpus_dir / "ok_toxic.txt"
        if not ok_toxic_path.exists():
            build_ok_toxic_corpus(args.ok_archive, args.csv, args.corpus_dir,
                                  repeat=args.ok_toxic_weight)
        paths["ok_toxic"] = ok_toxic_path

    wiki_path = args.corpus_dir / "wiki.txt"
    if not wiki_path.exists():
        if args.skip_fetch:
            print(f"источник wiki отсутствует, пропускаю: {wiki_path}")
        elif args.wiki_source == "hf":
            try:
                fetch_wikipedia_hf(wiki_path, max_docs=args.wiki_max_docs)
            except Exception as exc:
                print(f"wiki(hf): фетч не удался ({exc!r}); откатываюсь на API",
                      flush=True)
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
            fetch_kinopoisk(kinopoisk_path, max_reviews=args.kinopoisk_reviews)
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
    for name in ALL_SOURCES:
        if name not in corpus_paths:
            continue
        text = corpus_paths[name].read_text(encoding="utf-8")
        docs = [doc for doc in text.split(f"\n{EOT}\n")
                if clean_doc(doc, 20) is not None]
        np.random.shuffle(docs)
        while docs and budget > 0:
            doc = docs.pop()
            sample.append(doc)
            budget -= len(doc) + 4
    text = f"\n{EOT}\n".join(sample)
    bpe = train_fast_bpe(text, vocab_size=args.vocab_size, min_frequency=2)
    print(f"тренированный {bpe}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    bpe.save(bpe_path)
    del text, sample
    gc.collect()
    return bpe


def tokens_for_source(args, name: str, corpus_path: Path) -> np.ndarray:
    cache = args.corpus_dir / f"{name}_tokens.npy"
    meta_path = cache.with_suffix(".json")
    stat = corpus_path.stat()
    if cache.exists() and meta_path.exists():
        try:
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
            if meta.get("mtime") == stat.st_mtime and meta.get("size") == stat.st_size:
                return np.load(cache)
        except (OSError, json.JSONDecodeError, KeyError):
            pass

    if cache.exists():
        cache.unlink()
    docs = corpus_docs([corpus_path])
    print(f"кодирую {name}: {len(docs)} документов...", flush=True)
    tokens = encode_corpus(
        docs,
        bpe_path=args.out_dir / "bpe.json",
        max_tokens=10**12,
        shards=max(4, args.workers),
        seed=args.seed + ALL_SOURCES.index(name),
    )
    np.save(cache, tokens)
    with open(cache.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump({"mtime": stat.st_mtime, "size": stat.st_size}, f)
    print(f"  {name}: {len(tokens)} токенов", flush=True)
    return tokens


def build_stream(args, corpus_paths, bpe: ByteLevelBPE) -> np.ndarray:
    eot_id = eot_id_of(bpe)
    weights = {
        "comments": args.comments_weight,
        "ok_toxic": args.ok_toxic_weight,
        "kinopoisk": args.kinopoisk_weight,
        "wiki": 1,
    }
    active_sources = set(args.sources.split(","))
    rng = np.random.default_rng(args.seed)
    pool: list[np.ndarray] = []
    for name in ALL_SOURCES:
        if name not in corpus_paths or name not in active_sources:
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


def lr_at(step: int, args) -> float:

    if args.warmup_steps and step <= args.warmup_steps:
        return args.lr * step / args.warmup_steps
    decay_start = int(args.steps * (1.0 - args.decay_frac))
    if step < decay_start:
        return args.lr
    progress = (step - decay_start) / max(1, args.steps - decay_start)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
    return args.min_lr + (args.lr - args.min_lr) * cosine


def split_params(model: MoEGPT):

    muon_params, adamw_params = [], []
    for p in model.parameters():
        if p.data.ndim == 2 and p.data.shape[0] > 1 and p.data.shape[1] > 1:
            muon_params.append(p)
        else:
            adamw_params.append(p)
    return muon_params, adamw_params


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
    n = stream.shape[0]
    high = n - args.context - 1
    if high <= 0:
        raise ValueError("стрим не придтягивает контекст")
    starts = xp.random.randint(0, high, size=args.batch_size)

    if hasattr(stream, 'device') or xp != np:
        idx = starts[:, None] + xp.arange(args.context)[None, :]
        ids = stream[idx]
        targets = stream[idx + 1]
    else:
        ids = np.stack([stream[s:s + args.context] for s in starts])
        targets = np.stack([stream[s + 1:s + args.context + 1] for s in starts])
    return ids, targets


def save_model(model: MoEGPT, path: Path) -> None:
    arrays = {f"param_{i}": to_numpy(p.data) for i, p in enumerate(model.parameters())}
    np.savez(path, **arrays)


def main() -> int:
    args = parse_args()
    set_array_backend(args.array_backend)
    print(f"Array backend: {backend_name()}", flush=True)
    np.random.seed(args.seed)

    corpus_paths = ensure_corpus(args)
    bpe = ensure_bpe(args, corpus_paths)
    vocab_size = bpe.actual_vocab_size


    toxic_corpus_files = []
    for name in ("comments", "ok_toxic"):
        if name in corpus_paths:
            toxic_corpus_files.append(corpus_paths[name])
    toxic_token_ids = build_toxic_token_set(bpe, toxic_corpus_files, min_freq=3)
    print(f"токсичных токенов для фильтрации: {len(toxic_token_ids)}", flush=True)

    stream = build_stream(args, corpus_paths, bpe)

    split = int(len(stream) * 0.98)
    train_stream = stream[:split]
    val_stream = stream[split: -args.context - 1]

    xp = get_array_module()
    if xp != np:
        train_stream = xp.asarray(train_stream)
        val_stream = xp.asarray(val_stream)
        print(f"stream перенесён на GPU: {train_stream.nbytes / 2**20:.0f} МБ train", flush=True)
    print(f"train: {len(train_stream)}, val: {len(val_stream)} токенов")

    config = {
        "vocab_size": vocab_size,
        "d_model": args.d_model,
        "n_heads": args.n_heads,
        "n_layers": args.n_layers,
        "d_ff": args.d_ff,
        "context_length": args.context,
        "dropout": args.dropout,
        "n_experts": args.n_experts,
        "top_k": args.top_k,
        "decoder_sparse_step": args.decoder_sparse_step,
        "mtp_weight": args.mtp_weight,
        "mtp_offset": args.mtp_offset,
        "n_kv_heads": args.n_kv_heads,
        "d_latent": args.d_latent,
        "architecture": "MoEGPT",
        "cli_args": {k: str(v) if isinstance(v, Path) else v
                     for k, v in vars(args).items()},
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    model = MoEGPT(
        vocab_size=vocab_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        d_ff=args.d_ff,
        context_length=args.context,
        dropout=args.dropout,
        n_experts=args.n_experts,
        top_k=args.top_k,
        decoder_sparse_step=args.decoder_sparse_step,
        mtp_weight=args.mtp_weight,
        mtp_offset=args.mtp_offset,
        n_kv_heads=args.n_kv_heads,
        d_latent=args.d_latent,
    )


    if args.linear_attn and args.distill_from is not None:
        from nn_from_scratch.lab5.extra.moe_model import LinearAttention
        print("преобразование MLA-внимания в линейное (абсорбция из teacher)...", flush=True)
        for block in model.blocks:
            if hasattr(block, 'attn_layer'):
                teacher_attn = block.attn_layer

                linear_attn = LinearAttention(
                    d_model=args.d_model,
                    n_heads=args.n_heads,
                    n_kv_heads=args.n_kv_heads or max(1, args.n_heads // 2),
                    d_head=args.d_model // args.n_heads,
                    d_latent=args.d_latent,
                )

                linear_attn.from_teacher(teacher_attn)

                block.attn_layer = linear_attn
        print("линейное внимание готово", flush=True)

    muon_params, adamw_params = split_params(model)
    print(f"параметров-тензоров: {len(muon_params) + len(adamw_params)} "
          f"(muon {len(muon_params)}, adamw {len(adamw_params)}); "
          f"скаляров: {sum(to_numpy(p.data).size for p in model.parameters())}")

    if args.resume_weights is not None:
        xp0 = get_array_module()
        with np.load(args.resume_weights) as state:
            n_ckpt = len(state.files)
            params = model.parameters()

            shape_index = {}
            for i, param in enumerate(params):
                shape = param.data.shape
                if shape not in shape_index:
                    shape_index[shape] = []
                shape_index[shape].append(i)
            

            loaded = 0
            used_ckpt = set()
            for i, param in enumerate(params):
                shape = param.data.shape

                for j in range(n_ckpt):
                    if j in used_ckpt:
                        continue
                    src = state[f"param_{j}"]
                    if src.shape == shape:
                        param.data[...] = xp0.asarray(src)
                        loaded += 1
                        used_ckpt.add(j)
                        break
            
            print(f"возобновление: загружено {loaded}/{len(params)} "
                  f"параметров из {args.resume_weights}", flush=True)


    teacher_model = None
    if args.distill_from is not None:
        print(f"загрузка teacher из {args.distill_from}...", flush=True)
        with open(args.distill_from / "config.json", encoding="utf-8") as f:
            teacher_config = json.load(f)
        teacher_model = MoEGPT(
            vocab_size=teacher_config["vocab_size"],
            d_model=teacher_config["d_model"],
            n_heads=teacher_config["n_heads"],
            n_layers=teacher_config["n_layers"],
            d_ff=teacher_config["d_ff"],
            context_length=teacher_config["context_length"],
            dropout=0.0,
            n_experts=teacher_config.get("n_experts", 8),
            top_k=teacher_config.get("top_k", 2),
            decoder_sparse_step=teacher_config.get("decoder_sparse_step", 2),
            mtp_weight=0.0,
            mtp_offset=teacher_config.get("mtp_offset", 2),
            n_kv_heads=teacher_config.get("n_kv_heads"),
            d_latent=teacher_config.get("d_latent"),
        )

        xp0 = get_array_module()
        with np.load(args.distill_from / "best_ckpt.npz") as state:
            n_ckpt = len(state.files)
            params = teacher_model.parameters()
            for i, param in enumerate(params):
                if i >= n_ckpt:
                    break
                src = state[f"param_{i}"]
                if src.shape == param.data.shape:
                    param.data[...] = xp0.asarray(src)
        teacher_model.eval()
        print(f"teacher загружен: {sum(to_numpy(p.data).size for p in teacher_model.parameters())} параметров", flush=True)


    amp = None
    if args.amp:
        all_params = muon_params + adamw_params
        amp = AMP(all_params, lr=args.lr, enabled=True, init_scale=args.amp_init_scale)

        xp0 = get_array_module()
        for p in model.parameters():
            p.data = xp0.asarray(p.data, dtype=np.float16)
        print(f"AMP включён: fp16, init_scale={args.amp_init_scale}", flush=True)

    muon = Muon(muon_params, lr=args.muon_lr)
    adamw = AdamW(args.lr, adamw_params, weight_decay=args.weight_decay)
    criterion = CrossEntropyLoss()
    rng = np.random.default_rng(args.seed)
    log_rows = []
    tokens_seen = 0
    best_val_loss = float("inf")
    t0 = time.perf_counter()

    log = make_logger(args)
    n_params = sum(int(to_numpy(p.data).size) for p in model.parameters())
    log.log_params({
        "архитектура": "MoEGPT",
        "d_model": args.d_model,
        "n_layers": args.n_layers,
        "n_heads": args.n_heads,
        "n_kv_heads": args.n_kv_heads or "auto",
        "d_ff": args.d_ff,
        "context": args.context,
        "n_experts": args.n_experts,
        "top_k": args.top_k,
        "decoder_sparse_step": args.decoder_sparse_step,
        "mtp_weight": args.mtp_weight,
        "mtp_offset": args.mtp_offset,
        "vocab_size": vocab_size,
        "параметров": n_params,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "lr_adamw": args.lr,
        "lr_muon": args.muon_lr,
        "min_lr": args.min_lr,
        "warmup_steps": args.warmup_steps,
        "decay_frac": args.decay_frac,
        "max_tokens": args.max_tokens,
        "comments_weight": args.comments_weight,
        "ok_toxic_weight": args.ok_toxic_weight,
        "kinopoisk_weight": args.kinopoisk_weight,
        "seed": args.seed,
    })
    log.set_tag("этап", "претрейн")

    accum_steps = max(1, args.grad_accum_steps)
    for step in range(1, args.steps + 1):
        try:
            model.train()
            lr = lr_at(step, args)
            adamw.lr = lr
            muon.lr = args.muon_lr * (lr / args.lr)


            optimizer_zeroed = False
            for micro in range(accum_steps):
                ids, targets = sample_batch(train_stream, args)


                if amp is not None:
                    if micro == 0:
                        amp.zero_grad()
                        optimizer_zeroed = True
                    with amp.autocast():
                        logits, hidden = model(ids, return_hidden=True)
                else:
                    if micro == 0:
                        model.zero_grad()
                        optimizer_zeroed = True
                    logits, hidden = model(ids, return_hidden=True)

                loss = criterion(logits.reshape(-1, vocab_size), targets.reshape(-1))


                if teacher_model is not None and args.distill_weight > 0:
                    teacher_logits, _ = teacher_model(ids, return_hidden=True)
                    softmax = SoftMax()
                    student_logits_temp = logits / Tensor(args.distill_temp)
                    teacher_logits_temp = teacher_logits / Tensor(args.distill_temp)
                    student_probs = softmax(student_logits_temp)
                    teacher_probs = softmax(teacher_logits_temp)
                    kl_loss = (teacher_probs * (teacher_probs.log() - student_probs.log())).sum(axis=-1).mean()
                    loss = loss + kl_loss * Tensor(args.distill_weight)
                    del teacher_logits, student_logits_temp, teacher_logits_temp, student_probs, teacher_probs, kl_loss


                if model.mtp_head is not None and args.mtp_offset < args.context:
                    mtp_logits = model.mtp_head(hidden, model.embedding.W)
                    shifted = targets[:, args.mtp_offset:]
                    mtp_loss = criterion(
                        mtp_logits[:, :shifted.shape[1]].reshape(-1, vocab_size),
                        shifted.reshape(-1),
                    )
                    loss = loss + mtp_loss * Tensor(args.mtp_weight)
                    del mtp_logits


                aux_terms = [b.aux_loss for b in model.moe_blocks
                             if b.aux_loss is not None]
                if aux_terms and args.moe_aux_weight > 0:
                    aux = aux_terms[0]
                    for term in aux_terms[1:]:
                        aux = aux + term
                    loss = loss + aux * Tensor(args.moe_aux_weight / len(aux_terms))


                if amp is not None:
                    scaled_loss = amp.scale(loss / Tensor(float(accum_steps)))
                    scaled_loss.backward()
                else:
                    (loss / Tensor(float(accum_steps))).backward()

                tokens_seen += int(ids.shape[0] * ids.shape[1])
                loss_value = float(to_numpy(loss.data))
                del ids, targets, logits, loss
                criterion.result = None
                gc.collect()


            if amp is not None:
                amp.step()
            else:
                clip_gradients(model.parameters(), args.grad_clip)
                muon.step()
                adamw.step()

        except KeyboardInterrupt:
            print("прервано: веса сохранены")
            save_model(model, args.out_dir / "ckpt.npz")
            break

        if not np.isfinite(loss_value):
            print(f"step {step}: loss={loss_value} — обучение остановлено")
            break

        if step % args.log_every == 0:
            speed = tokens_seen / max(1e-9, time.perf_counter() - t0)
            print(f"step={step:05d} loss={loss_value:.4f} lr={lr:.2e} "
                  f"{speed:,.0f} tok/s", flush=True)
            log_rows.append({"step": step, "loss": f"{loss_value:.6f}",
                             "lr": f"{lr:.6g}"})
            log.log_metrics({"loss": loss_value, "lr": lr,
                             "tok_s": speed}, step=step)

        if step % args.sample_every == 0:
            model.eval()


            sample_lines = [f"=== шаг {step} (loss {loss_value:.3f}) ==="]
            for prompt in EVAL_PROMPTS:
                text = generate_text(
                    model, bpe, prompt, max_new_tokens=args.sample_tokens,
                    temperature=args.temperature, top_k=args.top_k_sample,
                    forbidden_ids=toxic_token_ids,
                    rng=rng,
                )
                sample_lines.append(f"-> {prompt} {text.strip()}")
                print(f"  sample@{step}: {prompt} {text.strip()}", flush=True)
            with open(args.out_dir / "samples.log", "a", encoding="utf-8") as f:
                f.write("\n".join(sample_lines) + "\n\n")
            model.train()

            if val_stream.size > args.context * args.batch_size + 1:
                val_ids, val_targets = sample_batch(val_stream, args)
                val_logits = model(val_ids)
                val_loss = float(to_numpy(criterion(
                    val_logits.reshape(-1, vocab_size),
                    val_targets.reshape(-1),
                ).data))
                del val_ids, val_logits, val_targets
                criterion.result = None
                gc.collect()
                print(f"  val@{step}: loss={val_loss:.4f} (best {best_val_loss:.4f})",
                      flush=True)
                log.log_metrics({"val_loss": val_loss}, step=step)
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_model(model, args.out_dir / "best_ckpt.npz")
                    log.set_tag("best_val_loss", f"{val_loss:.4f}")

        if step % args.sample_every == 0:
            save_model(model, args.out_dir / "ckpt.npz")

    save_model(model, args.out_dir / "ckpt.npz")
    if log_rows:
        with open(args.out_dir / "log.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["step", "loss", "lr"])
            writer.writeheader()
            writer.writerows(log_rows)
        log.log_artifact(args.out_dir / "log.csv")
    log.log_artifact(args.out_dir / "config.json")
    log.log_metric("итоговый_loss", loss_value)
    log.set_tag("статус", "завершён")
    log.end("FINISHED")
    print(f"артефакты: {args.out_dir}")
    free_gpu_memory()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
