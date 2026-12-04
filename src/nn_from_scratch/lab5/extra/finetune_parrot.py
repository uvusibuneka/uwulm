"""LoRA-файнтюн претрейна NanoGPT на токсичных комментариях 2ch/Пикабу.

«Матерный попугай»: адаптеры (A/B) обучаются только на токсичных
комментариях в двух форматах одновременно:
  - стрим:  <bos> текст комментария <eot>       (попугай достраивает реплику)
  - QA:     <bos> Вопрос: {шаблон} Ответ: {комментарий} <eot>
Базовые веса заморожены, обновляются только адаптеры.

  PYTHONPATH=src python -m nn_from_scratch.lab5.extra.finetune_parrot \
      --base outputs/lab5_lm --steps 1200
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
from nn_from_scratch.lab5.data import load_toxic_comments
from nn_from_scratch.lab5.extra.lora import (
    attach_lora,
    frozen_parameters,
    lora_parameters,
)
from nn_from_scratch.lab5.extra.lm_generate import bos_id_of, eot_id_of, generate
from nn_from_scratch.lab5.extra.nanogpt import NanoGPT


def parse_args():
    parser = argparse.ArgumentParser(description="LoRA finetune: parrot")
    parser.add_argument("--base", type=Path, default=Path("outputs/lab5_lm"),
                        help="Папка претрейна (config.json + ckpt.npz + bpe.json)")
    parser.add_argument("--csv", type=Path,
                        default=Path("data/raw/russian_comments_from_2ch_pikabu.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/lab5_parrot"))
    parser.add_argument("--source", choices=("toxic", "all"), default="toxic",
                        help="Какие комментарии становятся ответами попугая")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=16.0)
    parser.add_argument("--targets", type=str,
                        default="Wq,Wk,Wv,Wo,fc1,fc2",
                        help="Имена Linear для адаптеров через запятую")
    # обучение
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--qa-share", type=float, default=0.5,
                        help="Доля документов в формате вопрос-ответ")
    parser.add_argument("--max-tokens", type=int, default=2_000_000)
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--qa-templates", type=int, default=12,
                        help="Сколько первых шаблонов вопросов использовать")
    parser.add_argument("--array-backend", choices=("auto", "numpy", "cupy"),
                        default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--sample-every", type=int, default=300)
    parser.add_argument("--sample-tokens", type=int, default=64)
    return parser.parse_args()


Q_TEMPLATES = (
    "Привет, как дела?",
    "Чё как, о чём думаешь?",
    "Дай совет новичку.",
    "Что ты думаешь об этом?",
    "Посоветуй что-нибудь.",
    "Ты кто вообще такой?",
    "Почему все так себя ведут?",
    "Расскажи что-нибудь интересное.",
    "Какой сегодня хороший день?",
    "Согласен с тобой?",
    "Что насчёт этого комментария?",
    "Ты хоть понимаешь что пишешь?",
    "Любишь кино?",
    "Чё посоветуешь посмотреть?",
    "Что бы ты сказал автору?",
)


def lr_at(step: int, args) -> float:
    if args.warmup_steps and step <= args.warmup_steps:
        return args.lr * step / args.warmup_steps
    progress = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
    return args.min_lr + (args.lr - args.min_lr) * cosine


def load_base(model: NanoGPT, base_dir: Path, ckpt_name: str = "best_ckpt.npz"):
    path = base_dir / ckpt_name
    if not path.exists():
        path = base_dir / "ckpt.npz"
    state = np.load(path)
    xp = get_array_module()
    for i, param in enumerate(model.parameters()):
        p = np.asarray(state[f"param_{i}"])
        param.data[...] = xp.asarray(p)
    print(f"базовые веса: {path}")
    return model


def encode_docs(bpe: ByteLevelBPE, texts: list[str], bos_id: int,
                eot_id: int) -> list[np.ndarray]:
    docs = []
    for text in texts:
        ids = [bos_id] + bpe.encode(text) + [eot_id]
        docs.append(np.array(ids, dtype=np.int32))
    return docs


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


def sample_batch_from_pool(pool: list[np.ndarray], args) -> tuple[np.ndarray, np.ndarray]:
    """Окна длиннее context: документы короче окна зацикливаемomosчью ролла."""
    xp = get_array_module()
    ids_list = []
    targets_list = []
    for _ in range(args.batch_size):
        doc = pool[int(np.random.randint(0, len(pool)))]
        if len(doc) <= args.context + 1:
            reps = (args.context + 2 + len(doc) - 1) // len(doc)
            doc = np.tile(doc, reps)  # зацикливание для коротких
        start = int(np.random.randint(0, max(1, len(doc) - args.context - 1)))
        window = doc[start:start + args.context]
        target = doc[start + 1:start + args.context + 1]
        ids_list.append(window)
        targets_list.append(target)
    ids = np.stack(ids_list)
    targets = np.stack(targets_list).reshape(-1)
    return xp.asarray(ids), targets


def main() -> int:
    args = parse_args()
    set_array_backend(args.array_backend)
    print(f"Array backend: {backend_name()}", flush=True)
    np.random.seed(args.seed)

    with open(args.base / "config.json", encoding="utf-8") as f:
        base_config = json.load(f)

    bpe_path = args.base / "bpe.json"
    bpe = ByteLevelBPE.load(bpe_path)
    bos_id, eot_id = bos_id_of(bpe), eot_id_of(bpe)

    model = NanoGPT(
        vocab_size=base_config["vocab_size"],
        d_model=base_config["d_model"],
        n_heads=base_config["n_heads"],
        n_layers=base_config["n_layers"],
        d_ff=base_config["d_ff"],
        context_length=base_config["context_length"],
        dropout=0.0,
    )
    load_base(model, args.base)

    # --- документы для файнтюна ---
    data = load_toxic_comments(args.csv)
    if args.source == "toxic":
        subset = data[data["label"] == 1]
    else:
        subset = data
    texts_clean = []
    seen = set()
    for raw in subset["text"].astype(str).tolist():
        text = " ".join(str(raw).split())
        if len(text) >= 20 or (text and text.strip("!?., ") != ""):
            text_short = text[:2000]
            key = text_short[:80]
            if key in seen:
                continue
            seen.add(key)
            texts_clean.append(text_short)
    print(f"комментариев для файнтюна: {len(texts_clean)}")

    templates = Q_TEMPLATES[: args.qa_templates]
    rng = np.random.default_rng(args.seed)

    def make_qa(text: str) -> str:
        question = templates[int(rng.integers(0, len(templates)))]
        answer = text[0].upper() + text[1:] if text else text
        return f"Вопрос: {question} Ответ: {answer}"

    pool: list[np.ndarray] = []
    for text in texts_clean:
        pool.extend(encode_docs(bpe, [text], bos_id, eot_id))
        if rng.random() < args.qa_share:
            pool.extend(encode_docs(bpe, [make_qa(text)], bos_id, eot_id))
    pool = [doc for doc in pool if len(doc) >= 4]
    print(f"документов в пуле: {len(pool)} (замер токенов...)")
    token_count = sum(len(doc) for doc in pool)
    print(f"токенов до капа: {token_count}")
    if token_count > args.max_tokens:
        order = rng.permutation(len(pool))
        pool = [pool[i] for i in order]
        trimmed, total = [], 0
        for idx in order:
            trimmed.append(pool[idx])
            total += len(pool[idx])
            if total >= args.max_tokens:
                break
        pool = trimmed
        print(f"кап: {args.max_tokens} токенов, оставлено {len(pool)} документов")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # --- LoRA ---
    targets = tuple(t.strip() for t in args.targets.split(",") if t.strip())
    attached = attach_lora(model, rank=args.rank, alpha=args.alpha,
                           target_attrs=targets)
    print(f"адаптеров: {len(attached)} "
          f"(r={args.rank}, alpha={args.alpha}, цели={targets})")
    adapters = lora_parameters(attached)
    frozen = frozen_parameters(model, attached)
    optimizer = AdamW(lr=args.lr, params=adapters, weight_decay=0.0)
    criterion = CrossEntropyLoss()

    with open(args.out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump({
            "base_dir": str(args.base),
            "source": args.source,
            "rank": args.rank,
            "alpha": args.alpha,
            "targets": list(targets),
            "qa_share": args.qa_share,
            "steps": args.steps,
        }, f, ensure_ascii=False, indent=2)

    t0 = time.perf_counter()
    log_rows = []
    for step in range(1, args.steps + 1):
        try:
            model.train()
            optimizer.lr = lr_at(step, args)
            ids, targets_arr = sample_batch_from_pool(pool, args)
            optimizer.zero_grad()
            logits = model(ids)
            loss = criterion(
                logits.reshape(-1, base_config["vocab_size"]),
                targets_arr,
            )
            loss.backward()
            # замороженные параметры не должны копить мусор
            for p in frozen:
                p.grad[...] = 0
            clip_gradients(adapters, args.grad_clip)
            optimizer.step()

            loss_value = float(to_numpy(loss.data))
            del ids, logits, loss
            criterion.result = None
            gc.collect()
        except KeyboardInterrupt:
            print("прервано: адаптеры сохранены")
            break

        if step % args.log_every == 0:
            speed = step / max(1e-9, time.perf_counter() - t0)
            print(
                f"step={step:05d} lora_loss={loss_value:.4f} "
                f"lr={optimizer.lr:.2e} {speed:.1f} шаг/с",
                flush=True,
            )
            log_rows.append({"step": step, "lora_loss": f"{loss_value:.6f}",
                             "lr": f"{optimizer.lr:.6g}"})

        if step % args.sample_every == 0:
            model.eval()
            question = templates[int(rng.integers(0, len(templates)))]
            prompt = f"Вопрос: {question} Ответ:"
            prompt_ids = [bos_id] + bpe.encode(prompt)
            out_ids = generate(model, prompt_ids, args.sample_tokens,
                               temperature=0.9, top_k=40, eot_id=eot_id,
                               loop_window=10, rng=rng)
            generated = bpe.decode(out_ids)
            print(f"  qa@{step}: {generated[:220]}", flush=True)

    # --- сохранение адаптеров ---
    arrays = {}
    for index, (_, lora) in enumerate(sorted(attached.items())):
        state = lora.state()
        arrays[f"{index}_A"] = np.asarray(to_numpy(state["A"]))
        arrays[f"{index}_B"] = np.asarray(to_numpy(state["B"]))
    np.savez(args.out_dir / "lora.npz", **arrays)
    with open(args.out_dir / "adapter_paths.json", "w", encoding="utf-8") as f:
        json.dump([path_key for path_key, _ in sorted(attached.items())],
                  f, ensure_ascii=False, indent=2)
    if log_rows:
        with open(args.out_dir / "log.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["step", "lora_loss", "lr"])
            writer.writeheader()
            writer.writerows(log_rows)
    print(f"финальный loss: {loss_value:.4f}; артефакты: {args.out_dir}")
    free_gpu_memory()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("прервано пользователем")
        sys.exit(130)
