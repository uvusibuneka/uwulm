import copy
import math
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from torch import nn
from torch.nn import functional as F
from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM
from transformers.models.qwen2_moe.modeling_qwen2_moe import load_balancing_loss_func

root = Path("../uwulm/data")
torch.manual_seed(42)
rng = np.random.default_rng(42)


def corpus():
    comments = pd.read_csv(root / "raw/russian_comments_from_2ch_pikabu.csv")
    toxic = comments.loc[comments.toxic == 1, "comment"].dropna().tolist()
    toxic += pd.read_csv("train.tsv", sep="\t").ru_toxic_comment.dropna().tolist()
    texts = list(dict.fromkeys(" ".join(t.split()).lower() for t in toxic if t.strip()))
    rng.shuffle(texts)
    print("unique toxic comments", len(texts), flush=True)

    for split in ("train", "val"):
        with open(split + ".txt", "w", encoding="utf8") as out:
            for t in texts[:500] if split == "val" else texts[500:]:
                print(t, file=out)
            for name in ("wiki", "kinopoisk"):
                with open(root / "lm_corpus" / (name + ".txt"), encoding="utf8") as f:
                    for i, line in enumerate(f):
                        if (i % 100 == 0) == (split == "val") and len(line.strip()) >= 300:
                            print(line.strip(), file=out)

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    special = ["<|" + s + "|>" for s in ("endoftext", "pad", "im_start", "im_end", "fim_prefix", "fim_middle", "fim_suffix", "doc_start", "doc_end")]
    special += [f"<|reserved_{i}|>" for i in range(9, 32)]
    tokenizer.train(["train.txt"], trainers.BpeTrainer(vocab_size=32768, min_frequency=5,
                    special_tokens=special, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tokenizer.save("bpe.json")

    for split in ("train", "val"):
        with open(split + ".txt", encoding="utf8") as f, open(split + ".bin", "wb") as out:
            for line in f:
                np.asarray(tokenizer.encode(line).ids + [0], dtype=np.uint16).tofile(out)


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
    if not Path("val.bin").exists():
        corpus()
    data = np.memmap("train.bin", dtype=np.uint16, mode="r")
    val = np.memmap("val.bin", dtype=np.uint16, mode="r")
    model = RuSLM().cuda()
    matrices, rest = [], []
    for name, p in model.named_parameters():
        (matrices if p.ndim == 2 and "embed_tokens" not in name else rest).append(p)

    muon = torch.optim.Muon(matrices, lr=.002, momentum=.95, weight_decay=.01)
    adam = torch.optim.AdamW(rest, lr=.0003, betas=(.9, .95), weight_decay=.1)
    scaler = torch.amp.GradScaler("cuda")
    mlflow.log_params(dict(train_tokens=len(data), val_tokens=len(val), micro_batch=6,
                           accumulation=42, context=1024, parameters=sum(p.numel() for p in model.parameters())))
    mlflow.log_artifact("config.json")
    mlflow.log_artifact("bpe.json")

    def batch(stream, offset):
        indices = (offset + np.arange(6)[:, None] * 1024 + np.arange(1026)) % len(stream)
        return torch.as_tensor(stream[indices].astype(np.int64), device="cuda")

    for step in range(100):
        factor = min((step + 1) / 1000, 1)
        if step >= 32300:
            factor = .05 + .475 * (1 + math.cos(math.pi * (step - 32300) / 5700))
        for opt, lr in [(muon, .002), (adam, .0003)]:
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]["lr"] = lr * factor

        total = 0.
        for i in range(42):
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(batch(data, (step * 42 + i) * 6144)) / 42
            scaler.scale(loss).backward()
            total += loss.item()
        scaler.step(muon)
        scaler.step(adam)
        scaler.update()
        model.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            val_loss = model(batch(val, 0)).item()
        model.train()
        metrics = dict(train_loss=total, val_loss=val_loss, perplexity=math.exp(val_loss),
                       vram_gb=torch.cuda.max_memory_allocated() / 2**30)
        mlflow.log_metrics(metrics, step=step+1)
        print(step+1, metrics, flush=True)
    torch.save(model.state_dict(), "pilot.pt")


if __name__ == "__main__":
    mlflow.set_experiment("uwulm-ruslm-pilot")
    with mlflow.start_run(run_name="variant-c-toxic"):
        train()

