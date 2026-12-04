"""Чат с «матерным попугаем»: LoRA-NanoGPT поверх претрейна.

Два режима:
  - chat: попугай продолжает вашу реплику (достраивание комментария);
  - qa:   формат «Вопрос: ... Ответ: ...» — попугай отвечает.

Команды: /mode qa|chat, /temp <x>, /topk <k>, /exit (или Ctrl+C два раза).
Пример:
  PYTHONPATH=src python -m nn_from_scratch.lab5.extra.chat \
      --lm-dir outputs/lab5_lm --lora outputs/lab5_parrot --mode qa
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from nn_from_scratch.core.backend import get_array_module, set_array_backend
from nn_from_scratch.lab5.extra.bpe import ByteLevelBPE
from nn_from_scratch.lab5.extra.lm_generate import (
    bos_id_of,
    eot_id_of,
    generate,
    load_bpe_cached,
)
from nn_from_scratch.lab5.extra.lora import attach_lora, load_lora_into_model
from nn_from_scratch.lab5.extra.nanogpt import NanoGPT


def parse_args():
    parser = argparse.ArgumentParser(description="Chat: nanoGPT parrot")
    parser.add_argument("--lm-dir", type=Path, default=Path("outputs/lab5_lm"))
    parser.add_argument("--lora", type=Path, default=Path("outputs/lab5_parrot"),
                        help="Папка с lora.npz или пусто для чистого претрейна")
    parser.add_argument("--mode", choices=("chat", "qa"), default="qa")
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--loop-window", type=int, default=8,
                        help="блокировать токены из последних N сгенерированных")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--array-backend", choices=("auto", "numpy"), default="numpy")
    parser.add_argument("--rollback", action="store_true",
                        help="Показывать чат без LoRA (базовый претрейн)")
    return parser.parse_args()


def build_model(args) -> tuple[NanoGPT, ByteLevelBPE]:
    with open(args.lm_dir / "config.json", encoding="utf-8") as f:
        config = json.load(f)
    model = NanoGPT(
        vocab_size=config["vocab_size"],
        d_model=config["d_model"],
        n_heads=config["n_heads"],
        n_layers=config["n_layers"],
        d_ff=config["d_ff"],
        context_length=config["context_length"],
        dropout=0.0,
    )
    ckpt = args.lm_dir / "ckpt.npz"
    if not ckpt.exists():
        ckpt = args.lm_dir / "best_ckpt.npz"
    best_ckpt = args.lm_dir / "best_ckpt.npz"
    if best_ckpt.exists():
        ckpt = best_ckpt
    state = np.load(ckpt)
    xp = get_array_module()
    for i, param in enumerate(model.parameters()):
        param.data[...] = xp.asarray(np.asarray(state[f"param_{i}"]))
    print(f"веса: {ckpt}")

    if args.lora and not args.rollback and (args.lora / "lora.npz").exists():
        load_lora_into_model(model, args.lora / "lora.npz")
        print(f"LoRA: {args.lora / 'lora.npz'}")
    model.eval()
    bpe = load_bpe_cached(args.lm_dir / "bpe.json")
    return model, bpe


def reply(model, bpe, prompt: str, mode: str, args, rng) -> str:
    xp = get_array_module()
    bos_id = bos_id_of(bpe)
    eot_id = eot_id_of(bpe)

    if mode == "qa":
        prefix = f"Вопрос: {prompt.strip()} Ответ:"
        prompt_ids = [bos_id] + bpe.encode(prefix)
    else:
        prompt_ids = [bos_id] + bpe.encode(prompt.strip())
        if not prompt.strip():
            prompt_ids = [bos_id]

    out_ids = generate(
        model,
        prompt_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        eot_id=eot_id,
        loop_window=args.loop_window,
        rng=rng,
    )
    text = bpe.decode(out_ids)
    # обрезаем возможный хвост служебных маркеров/инструкций
    text = text.replace("<eot>", "").replace("<bos>", " ")
    text = " ".join(text.split())
    return text


def main() -> int:
    args = parse_args()
    set_array_backend(args.array_backend)
    model, bpe = build_model(args)
    rng = np.random.default_rng(args.seed or np.random.randint(0, 2**32))

    mode = args.mode
    print("=" * 60)
    print("Матерный попугай готов. Режим:", mode)
    print("Команды: /mode qa|chat  /temp 0.9  /topk 50  /exit")
    print("=" * 60)
    while True:
        try:
            user = input("\n[вы] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nпопугай ушёл")
            return 0
        if not user:
            continue
        if user.startswith("/"):
            parts = user.split(maxsplit=1)
            command = parts[0]
            value = parts[1] if len(parts) > 1 else None
            if command in ("/exit", "/quit", "/q"):
                print("попугай ушёл")
                return 0
            if command == "/mode" and value in ("qa", "chat"):
                mode = value
                print(f"режим: {mode}")
                continue
            if command == "/temp" and value is not None:
                args.temperature = float(value)
                print(f"temperature={args.temperature}")
                continue
            if command == "/topk" and value is not None:
                args.top_k = int(value)
                print(f"top_k={args.top_k}")
                continue
            print("не понял команду")
            continue

        speech = reply(model, bpe, user, mode, args, rng)
        print(f"[попугай] > {speech}")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nпрервано")
        sys.exit(130)
