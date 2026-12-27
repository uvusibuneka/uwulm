import copy
import math
from pathlib import Path

import mlflow
import numpy as np
import os
import torch
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F
from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM
from transformers.models.qwen2_moe.modeling_qwen2_moe import load_balancing_loss_func

torch.manual_seed(42)


class RuSLM(nn.Module):
    def __init__(self):
        super().__init__()
        config = Qwen2MoeConfig(vocab_size=32768, hidden_size=768, intermediate_size=2304,
            num_hidden_layers=22, num_attention_heads=12, num_key_value_heads=2,
            max_position_embeddings=4096, rope_theta=100000., tie_word_embeddings=True,
            decoder_sparse_step=2, num_experts=12, num_experts_per_tok=2,
            moe_intermediate_size=1024, shared_expert_intermediate_size=1024,
            norm_topk_prob=True, router_aux_loss_coef=0.001, output_router_logits=True,
            attn_implementation="sdpa", use_cache=False)
        self.lm = Qwen2MoeForCausalLM(config)
        self.lm.gradient_checkpointing_enable()
        dense = copy.deepcopy(config)
        dense.num_hidden_layers = 1
        dense.decoder_sparse_step = 99
        self.block = Qwen2MoeForCausalLM(dense).model.layers[0]
        self.proj = nn.Linear(1536, 768, bias=False)
        self.norm = nn.RMSNorm(768)
        self.lm.config.to_json_file("config.json")

    def forward(self, tokens):
        x = tokens[:, :-2]
        out = self.lm.model(x, output_router_logits=True)
        h = out.last_hidden_state
        ce = F.cross_entropy(self.lm.lm_head(h).flatten(0, 1), tokens[:, 1:-1].flatten())
        if not self.training:
            return ce

        future = self.lm.model.embed_tokens(tokens[:, 1:-1])
        z = self.proj(torch.cat([h, future], dim=-1))
        pos = torch.arange(x.size(1), device=x.device)[None]
        rotary = self.lm.model.rotary_emb(z, pos)
        mask = torch.full((x.size(1), x.size(1)), -torch.inf, device=x.device, dtype=z.dtype).triu(1)
        z = self.block(z, attention_mask=mask[None, None], position_embeddings=rotary)
        mtp = F.cross_entropy(self.lm.lm_head(self.norm(z[0])).flatten(0, 1), tokens[:, 2:].flatten())
        aux = load_balancing_loss_func(out.router_logits, 12, 2)
        return ce + 0.3 * mtp + 0.001 * aux


def train():
    micro = int(os.environ.get("MICRO_BATCH", 7))
    accumulation = 252 // micro
    assert micro * accumulation == 252
    if not Path("READY").exists():
        raise RuntimeError("Run prepare.py before training")
    tokenizer = Tokenizer.from_file("bpe.json")
    data = np.memmap("train.bin", dtype=np.uint16, mode="r")
    val = np.memmap("val.bin", dtype=np.uint16, mode="r")
    model = RuSLM().cuda()
    matrices, rest = [], []
    for name, p in model.named_parameters():
        (matrices if p.ndim == 2 and "embed_tokens" not in name else rest).append(p)

    muon = torch.optim.Muon(matrices, lr=.002, momentum=.95, weight_decay=.01)
    adam = torch.optim.AdamW(rest, lr=.0003, betas=(.9, .95), weight_decay=.1)
    scaler = torch.amp.GradScaler("cuda")
    mlflow.log_params(dict(train_tokens=len(data), val_tokens=len(val), micro_batch=micro,
                           accumulation=accumulation, context=1024, parameters=sum(p.numel() for p in model.parameters())))
    mlflow.log_artifact("config.json")
    mlflow.log_artifact("bpe.json")

    def batch(stream, offset, count=6):
        indices = (offset + np.arange(count)[:, None] * 1024 + np.arange(1026)) % len(stream)
        return torch.as_tensor(stream[indices].astype(np.int64), device="cuda")

    checkpoints = sorted(Path(".").glob("step-*.pt"))
    start = 0
    if checkpoints:
        state = torch.load(checkpoints[-1], map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        muon.load_state_dict(state["muon"])
        adam.load_state_dict(state["adam"])
        scaler.load_state_dict(state["scaler"])
        torch.cuda.set_rng_state(state["rng"])
        start = state["step"]
        del state
    mlflow.log_params({"grad_clip": 1.0, "start_step": start, "total_steps": 38000, "seed": 42,
                       "muon_lr": .002, "adam_lr": .0003, "mtp_weight": .3})

    for step in range(start, 38000):
        factor = min((step + 1) / 1000, 1)
        if step >= 32300:
            factor = .05 + .475 * (1 + math.cos(math.pi * (step - 32300) / 5700))
        for opt, lr in [(muon, .002), (adam, .0003)]:
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]["lr"] = lr * factor

        total = 0.
        for i in range(accumulation):
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(batch(data, step * 258048 + i * micro * 1024, micro)) / accumulation
            scaler.scale(loss).backward()
            total += loss.item()
        if micro > 6 and torch.cuda.mem_get_info()[0] < 4 * 2**30:
            raise SystemExit(75)
        scaler.unscale_(muon)
        scaler.unscale_(adam)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        scaler.step(muon)
        scaler.step(adam)
        scaler.update()
        done = step + 1
        metrics = dict(grad_norm_before_clip=float(grad_norm), train_loss=total, muon_lr=muon.param_groups[0]["lr"],
                       adam_lr=adam.param_groups[0]["lr"], tokens=done * 258048,
                       vram_gb=torch.cuda.max_memory_allocated() / 2**30)
        if done % 500 == 0:
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                losses = [model(batch(val, i)).item() for i in range(0, len(val)-6146, 6144)]
                metrics["val_loss"] = float(np.mean(losses))
                metrics["perplexity"] = math.exp(metrics["val_loss"])
                samples = []
                for prompt in ["В глубине сибирской тайги", "Александр Сергеевич Пушкин", "Я прочитал этот комментарий и"]:
                    ids = torch.tensor([tokenizer.encode(prompt).ids], device="cuda")
                    generated = model.lm.generate(ids, attention_mask=torch.ones_like(ids),
                                                  max_new_tokens=128, do_sample=True, top_p=.9,
                                                  temperature=.8, eos_token_id=0, pad_token_id=1)
                    samples.append(tokenizer.decode(generated[0].tolist()))
                mlflow.log_text("\n\n".join(samples), f"samples/{done}.txt")
            model.train()

        mlflow.log_metrics(metrics, step=done)
        print(done, metrics, flush=True)
        if done % 100 == 0 or done == start + 1:
            path = Path(f"step-{done:05d}.pt")
            torch.save(dict(model=model.state_dict(), muon=muon.state_dict(), adam=adam.state_dict(),
                            scaler=scaler.state_dict(), step=done, rng=torch.cuda.get_rng_state()), "pending.pt")
            os.replace("pending.pt", path)
            for stale in sorted(Path(".").glob("step-*.pt"))[:-3]:
                stale.unlink()


if __name__ == "__main__":
    mlflow.set_experiment("uwulm-ruslm-full")
    with mlflow.start_run(run_name="variant-c-toxic-clip"):
        train()

