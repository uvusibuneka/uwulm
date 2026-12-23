


import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

from nn_from_scratch.core.autograd import CrossEntropyLoss, Tensor
from nn_from_scratch.core.backend import (
    backend_name,
    get_array_module,
    set_array_backend,
    to_numpy,
)
from nn_from_scratch.core.optimizers import AdamW
from nn_from_scratch.lab5.extra.bpe import ByteLevelBPE
from nn_from_scratch.lab5.data import deduplicate_toxic_comments, load_toxic_comments
from nn_from_scratch.lab5.extra.lm_corpus import BOS, EOT
from nn_from_scratch.lab5.extra.mlflow_util import MlflowLogger
from nn_from_scratch.lab5.extra.nanogpt import NanoGPT


def parse_args():
    parser = argparse.ArgumentParser(description="NanoGPT toxic-comment classifier")
    parser.add_argument("--base", type=Path, default=Path("outputs/lab5_lm"),
                        help="папка претрейна: config.json + best_ckpt.npz + bpe.json")
    parser.add_argument("--csv", type=Path,
                        default=Path("data/raw/russian_comments_from_2ch_pikabu.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/lab5_lm_clf"))
    parser.add_argument("--token-cap", type=int, default=100,
                        help="максимум токенов тела документа (без BOS/EOT)")
    parser.add_argument("--val-share", type=float, default=0.15)
    parser.add_argument("--historical-test", action="store_true")
    parser.add_argument("--scratch", action="store_true", help="Use the base tokenizer and architecture with random weights")

    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--head-lr-mult", type=float, default=5.0,
                        help="голова учится быстрее тела")
    parser.add_argument("--dropout", type=float, default=0.1,
                        help="dropout backbone при файнтюне")
    parser.add_argument("--balanced", action="store_true",
                        help="сбалансированные батчи (50/50 toxic/non-toxic)")
    parser.add_argument("--pool", default="mean|max", choices=("mean", "mean|max"))
    parser.add_argument("--array-backend", choices=("auto", "numpy", "cupy"),
                        default="cupy")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--resume-weights", type=Path)
    parser.add_argument("--patience", type=int, default=0, help="Stop after this many validation checks without improvement")

    parser.add_argument("--mlflow-experiment", default="lab5-clf",
                        help="имя эксперимента MLflow")
    parser.add_argument("--run-name", default=None,
                        help="имя run в MLflow")
    parser.add_argument("--no-mlflow", action="store_true",
                        help="отключить логирование в MLflow")
    return parser.parse_args()


class PooledClassifier:


    def __init__(self, backbone: NanoGPT, pool: str = "mean|max"):
        self.backbone = backbone
        self.pool = pool
        d = backbone.d_model
        in_dim = d * (2 if "|" in pool else 1)
        w = np.random.randn(in_dim, 2) * 0.02
        b = np.zeros(2)
        self.head_w = Tensor(w.astype(np.float32))
        self.head_b = Tensor(b.astype(np.float32))

    def features(self, batch_ids: np.ndarray, widths: np.ndarray) -> tuple[Tensor, ...]:

        xp = get_array_module()
        ids = xp.asarray(batch_ids)
        positions = xp.arange(batch_ids.shape[1])
        blocks = self.backbone.blocks
        layers = blocks.layers if hasattr(blocks, "layers") else blocks
        h = self.backbone.embedding(ids)
        for block in layers:
            h = block(h, positions=positions)
        h = self.backbone.norm(h)

        mask3d_np = (
            np.arange(batch_ids.shape[1])[None, :] < widths[:, None]
        ).astype(np.float32)[:, :, None]
        mask3d = Tensor(xp.asarray(mask3d_np))
        masked_neg = Tensor(xp.asarray((mask3d_np - 1.0) * 1e9))

        parts = []
        if "mean" in self.pool:
            pooled_mean = (h * mask3d).sum(axis=1)
            widths_sum = xp.asarray(widths.astype(np.float32))[:, None]
            parts.append(pooled_mean / Tensor(widths_sum))
        if "max" in self.pool:
            parts.append((h * mask3d + masked_neg).max(axis=1))
        if len(parts) == 1:
            return parts[0]
        return tuple(parts)

    def logits(self, batch_ids: np.ndarray, widths: np.ndarray) -> Tensor:
        pooled = self.features(batch_ids, widths)
        if isinstance(pooled, tuple):
            d = self.backbone.d_model
            return (pooled[0] @ self.head_w[:d]
                    + pooled[1] @ self.head_w[d:]
                    + self.head_b)
        return pooled @ self.head_w + self.head_b

    def parameters(self):
        return self.backbone.parameters() + [self.head_w, self.head_b]


def encode_dataset(bpe: ByteLevelBPE, texts: list[str], bos_id: int, eot_id: int,
                   token_cap: int) -> list[np.ndarray]:

    docs = []
    for text in texts:
        ids = bpe.encode(text)
        arr = np.array(
            [bos_id] + ids[:token_cap] + [eot_id], dtype=np.int32,
        )
        docs.append(arr)
    return docs


def collate(docs: list[np.ndarray], labels: list[int], pad_value: int):

    widths = np.array([len(d) for d in docs], dtype=np.int64)
    width = int(widths.max())
    xs = np.stack([
        np.pad(d, (0, width - len(d)), mode="constant", constant_values=pad_value)
        for d in docs
    ])
    ys = np.array(labels, dtype=np.int64)
    return xs, ys, widths


def confusion_counts(pred: np.ndarray, labels: np.ndarray) -> tuple[int, int, int, int]:
    tp = int(((pred == 1) & (labels == 1)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    tn = int(((pred == 0) & (labels == 0)).sum())
    return tp, fp, fn, tn


def f1_score(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return float(2 * tp) / denom if denom else 0.0


def eval_batch_probs(clf: PooledClassifier, xs: np.ndarray, widths: np.ndarray) -> np.ndarray:

    logits_np = to_numpy(clf.logits(xs, widths).data).astype(np.float64)
    e = np.exp(logits_np - logits_np.max(axis=1, keepdims=True))
    return e[:, 1] / e.sum(axis=1)


def evaluate(clf: PooledClassifier, val: list[tuple[np.ndarray, int]],
             batch_size: int, pad_value: int) -> dict:

    ce = CrossEntropyLoss()
    losses, probs, labels = [], [], []
    order = np.arange(len(val))
    for start in range(0, len(order), batch_size):
        chunk = [val[i] for i in order[start:start + batch_size]]
        xs, ys, widths = collate([d for d, _ in chunk], [y for _, y in chunk],
                                 pad_value)
        logits = clf.logits(xs, widths)
        loss = ce(logits, ys)
        losses.append(float(to_numpy(loss.data)))
        ce.result = None
        probs.append(eval_batch_probs(clf, xs, widths))
        labels.append(ys)
    probs = np.concatenate(probs)
    labels = np.concatenate(labels)

    best = (0.5, 0.0)
    for t in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
        tp, fp, fn, _ = confusion_counts((probs >= t).astype(int), labels)
        f1 = f1_score(tp, fp, fn)
        if f1 > best[1]:
            best = (t, f1, (tp, fp, fn))
    threshold = best[0]
    tp, fp, fn, tn = confusion_counts((probs >= threshold).astype(int), labels)
    return {
        "loss": float(np.mean(losses)),
        "f1": f1_score(tp, fp, fn),
        "threshold": threshold,
        "accuracy": float((np.mean((probs >= threshold).astype(int) == labels))),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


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


def save_model(clf: PooledClassifier, path: Path, config: dict,
               metrics: dict | None = None):
    arrays = {f"param_{i}": to_numpy(p.data) for i, p in enumerate(clf.parameters())}
    np.savez(path, **arrays)
    if metrics is not None:
        with open(path.with_suffix(".json"), "w", encoding="utf-8") as f:
            json.dump({"config": config, "metrics": metrics}, f,
                      ensure_ascii=False, indent=1)


def make_logger(args, config: dict) -> MlflowLogger:
    if args.no_mlflow:
        return MlflowLogger("disabled")
    run_name = args.run_name or f"clf-{config.get('architecture', 'nano')}-{args.steps}-steps"
    description = (
        f"Классификатор токсичности: база={args.base}, "
        f"архитектура={config.get('architecture')}, шагов={args.steps}, "
        f"lr={args.lr}, pool={args.pool}, dropout={args.dropout}"
    )
    return MlflowLogger(args.mlflow_experiment, run_name=run_name,
                        description=description)


def main() -> int:
    args = parse_args()
    set_array_backend(args.array_backend)
    print(f"Array backend: {backend_name()}", flush=True)
    np.random.seed(args.seed)

    with open(args.base / "config.json", encoding="utf-8") as f:
        config = json.load(f)
    bpe = ByteLevelBPE.load(args.base / "bpe.json")
    bos_id = bpe.special_to_id[BOS]
    eot_id = bpe.special_to_id[EOT]

    df = load_toxic_comments(args.csv)
    if args.historical_test:
        from sklearn.model_selection import train_test_split

        df = deduplicate_toxic_comments(df, conflict_strategy="max")
        train_val, test_frame = train_test_split(df, test_size=0.2, random_state=42, stratify=df.label)
        train_frame, val_frame = train_test_split(
            train_val, test_size=0.15, random_state=42, stratify=train_val.label
        )
        df = __import__("pandas").concat([train_frame, val_frame])
    texts = df["text"].astype(str).tolist()
    labels = df["label"].astype(int).to_numpy()
    print(f"данные: {len(texts)} комментариев "
          f"(toxic=1: {int((labels == 1).sum())})", flush=True)

    print("кодирование комментариев BPE...", flush=True)
    encoded = encode_dataset(bpe, texts, bos_id, eot_id, args.token_cap)


    rng = np.random.default_rng(args.seed)
    idx_pos = np.flatnonzero(labels == 1)
    idx_neg = np.flatnonzero(labels == 0)
    rng.shuffle(idx_pos)
    rng.shuffle(idx_neg)
    n_pos_val = int(round(len(idx_pos) * args.val_share))
    n_neg_val = int(round(len(idx_neg) * args.val_share))
    val = [(encoded[i], int(labels[i]))
           for i in list(idx_pos[:n_pos_val]) + list(idx_neg[:n_neg_val])]
    train = [(encoded[i], int(labels[i]))
             for i in list(idx_pos[n_pos_val:]) + list(idx_neg[n_neg_val:])]
    if args.historical_test:
        examples = list(zip(encoded, labels.tolist()))
        train, val = examples[:len(train_frame)], examples[len(train_frame):]
        rng = np.random.default_rng(args.seed)
    print(f"train={len(train)} val={len(val)} "
          f"(val toxic={sum(1 for _, y in val if y == 1)})", flush=True)

    if config.get("architecture") == "MoEGPT":
        from nn_from_scratch.lab5.extra.moe_model import MoEGPT
        backbone = MoEGPT(
            vocab_size=config["vocab_size"],
            d_model=config["d_model"],
            n_heads=config["n_heads"],
            n_layers=config["n_layers"],
            d_ff=config["d_ff"],
            context_length=config["context_length"],
            dropout=args.dropout,
            n_experts=config.get("n_experts", 8),
            top_k=config.get("top_k", 2),
            decoder_sparse_step=config.get("decoder_sparse_step", 2),
            n_kv_heads=config.get("n_kv_heads"),
            d_latent=config.get("d_latent"),
            mtp_weight=0.0,
        )
    else:
        backbone = NanoGPT(
            vocab_size=config["vocab_size"],
            d_model=config["d_model"],
            n_heads=config["n_heads"],
            n_layers=config["n_layers"],
            d_ff=config["d_ff"],
            context_length=config["context_length"],
            dropout=args.dropout,
        )
    clf = PooledClassifier(backbone, pool=args.pool)
    n_params = sum(int(p.data.size) for p in clf.parameters())
    print(f"параметров всего: {n_params / 1e6:.2f}M "
          f"(pool={args.pool}, dropout={args.dropout})", flush=True)

    back_params = clf.backbone.parameters()
    head_params = [clf.head_w, clf.head_b]
    xp0 = get_array_module()
    if not args.scratch:
        with np.load(args.base / "best_ckpt.npz") as state:
            n_ckpt = len(state.files)
            loaded = 0
            for i, param in enumerate(back_params):
                if i >= n_ckpt:
                    break
                arr = xp0.asarray(state[f"param_{i}"])
                if arr.shape == param.data.shape:
                    param.data[...] = arr
                    loaded += 1
            print(f"загружено {loaded}/{len(back_params)} параметров из чекпоинта "
                  f"(в чекпоинте {n_ckpt})", flush=True)

    body_optimizer = AdamW(lr=args.lr, params=back_params,
                           weight_decay=args.weight_decay)
    head_optimizer = AdamW(lr=args.lr * args.head_lr_mult, params=head_params,
                           weight_decay=args.weight_decay)
    criterion = CrossEntropyLoss()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    config_out = {
        **config,
        "task": "toxic_classification",
        "historical_test": args.historical_test,
        "scratch": args.scratch,
        "token_cap": args.token_cap,
        "head": {"type": "mean_pool_linear", "classes": 2, "pool": args.pool},
        "dropout": args.dropout,
        "balanced": bool(args.balanced),
        "val_share": args.val_share,
        "seed": args.seed,
        "steps": args.steps,
        "lr": args.lr,
    }
    with open(args.out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config_out, f, ensure_ascii=False, indent=1)

    log_path = args.out_dir / "log.csv"
    with open(log_path, "w", encoding="utf-8") as f_log:
        csv.writer(f_log).writerow(
            ["step", "loss", "val_loss", "val_f1", "val_acc", "lr"])

    log = make_logger(args, config)
    log.log_params({
        "база": str(args.base),
        "архитектура": config.get("architecture"),
        "d_model": config.get("d_model"),
        "n_layers": config.get("n_layers"),
        "token_cap": args.token_cap,
        "batch_size": args.batch_size,
        "steps": args.steps,
        "lr": args.lr,
        "head_lr_mult": args.head_lr_mult,
        "dropout": args.dropout,
        "pool": args.pool,
        "balanced": bool(args.balanced),
        "seed": args.seed,
    })
    log.set_tag("этап", "классификатор")

    best_f1 = -1.0
    best_step = 0
    if args.resume_weights:
        with np.load(args.resume_weights) as state:
            for i, param in enumerate(clf.parameters()):
                param.data[...] = xp0.asarray(state[f"param_{i}"])
        backbone.eval()
        initial = evaluate(clf, val, args.batch_size, pad_value=eot_id)
        best_f1 = initial["f1"]
        save_model(clf, args.out_dir / "best_ckpt.npz", config_out, metrics={"step": 0, **initial})
        print(f"  val@0: f1={best_f1:.4f}", flush=True)
    stale = 0
    start_time = time.time()

    order = np.arange(len(train))
    rng.shuffle(order)
    cursor = 0
    if args.balanced:
        pos_pool = [i for i, (_, y) in enumerate(train) if y == 1]
        neg_pool = [i for i, (_, y) in enumerate(train) if y == 0]
        rng.shuffle(pos_pool)
        rng.shuffle(neg_pool)
        pos_cur = neg_cur = 0
        print(f"balanced-батчи: {len(pos_pool)} toxic / {len(neg_pool)} non",
              flush=True)

    def next_index_even(odd: bool) -> int:
        nonlocal pos_cur, neg_cur
        pool, attr = (pos_pool, "pos") if odd else (neg_pool, "neg")
        cur = pos_cur if odd else neg_cur
        if cur >= len(pool):
            cur = 0
            rng.shuffle(pool)
        idx = pool[cur]
        if odd:
            pos_cur = cur + 1
        else:
            neg_cur = cur + 1
        return idx

    for step in range(1, args.steps + 1):
        if args.balanced:
            half = args.batch_size // 2
            idx = []
            for parity in (False, True) * half:
                idx.append(next_index_even(parity))
            for _ in range(args.batch_size - len(idx)):
                if cursor >= len(order):
                    cursor = 0
                    rng.shuffle(order)
                idx.append(order[cursor])
                cursor += 1
        else:
            idx = []
            while len(idx) < args.batch_size:
                if cursor >= len(order):
                    cursor = 0
                    rng.shuffle(order)
                idx.append(order[cursor])
                cursor += 1
        chunk = [train[i] for i in idx]
        docs = [d for d, _ in chunk]
        ys = [y for _, y in chunk]
        xs, ys_arr, widths = collate(docs, ys, pad_value=eot_id)

        body_optimizer.lr = lr_at(step, args)
        head_optimizer.lr = body_optimizer.lr * args.head_lr_mult
        backbone.train()
        body_optimizer.zero_grad()
        head_optimizer.zero_grad()

        logits = clf.logits(xs, widths)
        loss = criterion(logits, ys_arr)
        loss.backward()
        clip_gradients(clf.parameters(), args.grad_clip)
        body_optimizer.step()
        head_optimizer.step()
        criterion.result = None

        loss_value = float(to_numpy(loss.data))
        if not np.isfinite(loss_value):
            print(f"step {step}: loss={loss_value} — обучение остановлено")
            break

        if step % args.log_every == 0 or step == 1:
            print(f"step={step:04d} loss={loss_value:.4f} "
                  f"lr={body_optimizer.lr:.2e} "
                  f"({(time.time() - start_time) / step:.2f} s/шаг)", flush=True)
            with open(log_path, "a", encoding="utf-8") as f_log:
                csv.writer(f_log).writerow(
                    [step, loss_value, "", "", "", body_optimizer.lr])
            log.log_metric("loss", loss_value, step=step)

        if step % args.eval_every == 0 or step == args.steps:
            backbone.eval()
            metrics = evaluate(clf, val, args.batch_size, pad_value=eot_id)
            print(f"  val@{step}: loss={metrics['loss']:.4f} f1={metrics['f1']:.4f} "
                  f"acc={metrics['accuracy']:.4f} thr={metrics['threshold']:.2f} "
                  f"conf={metrics['confusion']}", flush=True)
            if metrics["f1"] > best_f1:
                stale = 0
                best_f1 = metrics["f1"]
                best_step = step
                save_model(clf, args.out_dir / "best_ckpt.npz", config_out,
                           metrics={"step": step, **metrics})
                print(f"    новый best f1={metrics['f1']:.4f}", flush=True)
            else:
                stale += 1
            with open(log_path, "a", encoding="utf-8") as f_log:
                csv.writer(f_log).writerow([
                    step, "", metrics["loss"], metrics["f1"], metrics["accuracy"],
                    body_optimizer.lr])
            log.log_metrics({"val_loss": metrics["loss"], "val_f1": metrics["f1"],
                             "val_acc": metrics["accuracy"]}, step=step)
            if args.patience and stale >= args.patience:
                print(f"Early stopping at step {step}", flush=True)
                break

    backbone.eval()
    final = evaluate(clf, val, args.batch_size, pad_value=eot_id)
    save_model(clf, args.out_dir / "ckpt.npz", config_out, metrics=final)
    summary = {"best_f1": best_f1, "best_step": best_step, **final}
    if args.historical_test:
        from sklearn.metrics import average_precision_score, f1_score as sklearn_f1, roc_auc_score

        best_path = args.out_dir / "best_ckpt.npz"
        with np.load(best_path) as state:
            for i, param in enumerate(clf.parameters()):
                param.data[...] = xp0.asarray(state[f"param_{i}"])
        threshold = json.loads(best_path.with_suffix(".json").read_text(encoding="utf-8"))["metrics"]["threshold"]
        docs = encode_dataset(bpe, test_frame.text.tolist(), bos_id, eot_id, args.token_cap)
        y = test_frame.label.to_numpy(dtype=int)
        scores = []
        for start in range(0, len(docs), args.batch_size):
            end = start + args.batch_size
            xs, _, widths = collate(docs[start:end], y[start:end], eot_id)
            scores.append(eval_batch_probs(clf, xs, widths))
        scores = np.concatenate(scores)
        pred = scores >= threshold
        tp, fp, fn, tn = confusion_counts(pred, y)
        summary["test"] = dict(
            n=len(y), threshold=threshold, f1=f1_score(tp, fp, fn),
            macro_f1=float(sklearn_f1(y, pred, average="macro")), accuracy=float(np.mean(pred == y)),
            roc_auc=float(roc_auc_score(y, scores)), average_precision=float(average_precision_score(y, scores)),
            tp=tp, fp=fp, fn=fn, tn=tn,
        )
        np.savez_compressed(args.out_dir / "test_predictions.npz", labels=y, scores=scores, predictions=pred)
    with open(args.out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    log.log_artifact(args.out_dir / "metrics.json")
    log.log_artifact(args.out_dir / "log.csv")
    log.log_metric("итоговый_f1", best_f1)
    log.set_tag("best_f1", f"{best_f1:.4f}")
    log.set_tag("статус", "завершён")
    log.end("FINISHED")
    print(f"итог: best f1={best_f1:.4f} (шаг {best_step}), "
          f"final f1={final['f1']:.4f}, "
          f"время {(time.time() - start_time):.0f}s", flush=True)
    print("артефакты:", args.out_dir, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
