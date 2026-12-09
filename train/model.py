"""nanoGPT-style GPT-2 model.

    from train.model import GPT, CONFIGS
    model = GPT(CONFIGS["124M"], checkpoint=False)
    logits, loss = model(idx, targets)

Standard GPT-2 block (pre-LN, GELU MLP 4x, biases), tied token embedding / LM head, vocab padded to 50304,
attention via F.scaled_dot_product_attention (on sm_75 fp16 that is the memory-efficient kernel; flash needs sm_80).
Init as in GPT-2: N(0, 0.02), residual output projections scaled by 1/sqrt(2 * n_layer), zero biases.
`checkpoint=True` recomputes each block in backward (torch.utils.checkpoint, non-reentrant, DDP-safe).
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _ckpt


@dataclass(frozen=True)
class GPTConfig:
    n_layer: int
    n_head: int
    n_embd: int
    vocab_size: int = 50304  # 50257 padded to a multiple of 64
    block_size: int = 1024


CONFIGS = {
    "124M": GPTConfig(n_layer=12, n_head=12, n_embd=768),
    "350M": GPTConfig(n_layer=24, n_head=16, n_embd=1024),
    "774M": GPTConfig(n_layer=36, n_head=20, n_embd=1280),
    "1.5B": GPTConfig(n_layer=48, n_head=25, n_embd=1600),  # GPT-2 XL shape (head dim 64), ~1.56B params
    # for tests only: runs on CPU in milliseconds
    "tiny": GPTConfig(n_layer=2, n_head=2, n_embd=64, vocab_size=256, block_size=32),
}


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_head = cfg.n_head
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.c_proj.residual_proj = True

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)
        # (B, T, C) -> (B, nh, T, hs)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd)
        self.c_proj.residual_proj = True

    def forward(self, x):
        return self.c_proj(F.gelu(self.c_fc(x), approximate="tanh"))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig, checkpoint: bool = False, loss_chunk: int = 0):
        super().__init__()
        self.cfg = cfg
        self.checkpoint = checkpoint
        # loss_chunk > 0 (training only): LM head + cross-entropy per chunk of loss_chunk tokens, each chunk
        # checkpointed, so only one chunk's logits (fp16 + fp32) exist at a time, in forward and in backward.
        # At 1.5B mb 2 the full fp32 logits are 2 x 1024 x 50304 x 4 B = 393 MiB.
        # forward() then returns (None, loss): no full logits tensor is ever built.
        self.loss_chunk = loss_chunk
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(cfg.vocab_size, cfg.n_embd),
            wpe=nn.Embedding(cfg.block_size, cfg.n_embd),
            h=nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer)),
            ln_f=nn.LayerNorm(cfg.n_embd),
        ))
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.transformer.wte.weight  # tied: one parameter, grads from both ends
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, nn.Linear):
            std = 0.02 / math.sqrt(2 * self.cfg.n_layer) if getattr(m, "residual_proj", False) else 0.02
            nn.init.normal_(m.weight, 0.0, std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())  # tied weight counted once

    def _chunk_loss_sum(self, h, t):
        return F.cross_entropy(self.lm_head(h).float(), t, reduction="sum")

    def forward(self, idx, targets=None):
        B, T = idx.shape
        if T > self.cfg.block_size:
            raise ValueError(f"sequence length {T} > block_size {self.cfg.block_size}")
        pos = torch.arange(T, device=idx.device)
        x = self.transformer.wte(idx) + self.transformer.wpe(pos)
        for block in self.transformer.h:
            x = _ckpt(block, x, use_reentrant=False) if (self.checkpoint and self.training) else block(x)
        h = self.transformer.ln_f(x)
        if targets is not None and self.loss_chunk > 0 and self.training:
            h, t = h.reshape(-1, h.size(-1)), targets.reshape(-1)
            total = None
            for s in range(0, t.numel(), self.loss_chunk):
                part = _ckpt(self._chunk_loss_sum, h[s:s + self.loss_chunk], t[s:s + self.loss_chunk],
                             use_reentrant=False)
                total = part if total is None else total + part
            return None, total / t.numel()
        logits = self.lm_head(h)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), targets.reshape(-1))
        return logits, loss
