from __future__ import annotations

import math

import torch
from torch import nn

from .text import PAD, VOCAB_SIZE


def sinusoidal_positions(length: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    half = dim // 2
    pos = torch.arange(length, device=device, dtype=torch.float32)[:, None]
    freq = torch.exp(-math.log(10000.0) * torch.arange(half, device=device) / max(1, half - 1))[None, :]
    emb = torch.cat([torch.sin(pos * freq), torch.cos(pos * freq)], dim=-1)
    if dim % 2:
        emb = torch.nn.functional.pad(emb, (0, 1))
    return emb.to(dtype=dtype)


class TimeEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.SiLU(), nn.Linear(dim * 4, dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freq = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half - 1)
        )
        x = t.float()[:, None] * 1000.0 * freq[None, :]
        x = torch.cat([x.sin(), x.cos()], dim=-1)
        if self.dim % 2:
            x = torch.nn.functional.pad(x, (0, 1))
        return self.mlp(x.to(dtype=next(self.parameters()).dtype))


class TextEncoder(nn.Module):
    def __init__(self, dim: int, layers: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.emb = nn.Embedding(VOCAB_SIZE, dim, padding_idx=PAD)
        enc = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.net = nn.TransformerEncoder(enc, num_layers=layers, norm=nn.LayerNorm(dim))

    def forward(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mask = ids.eq(PAD)
        x = self.emb(ids)
        x = x + sinusoidal_positions(x.size(1), x.size(2), x.device, x.dtype)[None]
        return self.net(x, src_key_padding_mask=mask), mask


class FlowBlock(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ln3 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 4, dim)
        )
        self.cond = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 3))

    def forward(
        self,
        x: torch.Tensor,
        text: torch.Tensor,
        cond: torch.Tensor,
        text_pad: torch.Tensor | None,
        frame_pad: torch.Tensor | None,
    ) -> torch.Tensor:
        a, b, c = self.cond(cond).chunk(3, dim=-1)
        h = self.ln1(x) * (1 + a[:, None]) + b[:, None]
        y, _ = self.self_attn(h, h, h, key_padding_mask=frame_pad, need_weights=False)
        x = x + y
        h = self.ln2(x) + c[:, None]
        y, _ = self.cross_attn(h, text, text, key_padding_mask=text_pad, need_weights=False)
        x = x + y
        x = x + self.ff(self.ln3(x))
        return x


class FlowTTS(nn.Module):
    def __init__(
        self,
        n_mels: int = 100,
        dim: int = 512,
        layers: int = 12,
        heads: int = 8,
        text_layers: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_mels = n_mels
        self.text = TextEncoder(dim, text_layers, heads, dropout)
        self.in_proj = nn.Linear(n_mels * 2 + 1, dim)
        self.time = TimeEmbedding(dim)
        self.style = nn.Sequential(nn.Linear(n_mels, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.duration = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, 1)
        )
        self.blocks = nn.ModuleList([FlowBlock(dim, heads, dropout) for _ in range(layers)])
        self.out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, n_mels))

    def _style_vector(self, prompt_mel: torch.Tensor, prompt_mask: torch.Tensor) -> torch.Tensor:
        if prompt_mel.size(1) == 0:
            style_mel = torch.zeros(
                prompt_mel.size(0), self.n_mels, device=prompt_mel.device, dtype=prompt_mel.dtype
            )
        else:
            pm = prompt_mask.unsqueeze(-1).to(prompt_mel.dtype)
            denom = pm.sum(dim=1).clamp_min(1.0)
            style_mel = (prompt_mel * pm).sum(dim=1) / denom
        return self.style(style_mel)

    def duration_log_frames(
        self, text_ids: torch.Tensor, prompt_mel: torch.Tensor, prompt_mask: torch.Tensor
    ) -> torch.Tensor:
        text, text_pad = self.text(text_ids)
        valid = (~text_pad).unsqueeze(-1).to(text.dtype)
        pooled = (text * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        cond = pooled + self._style_vector(prompt_mel, prompt_mask)
        return self.duration(cond).squeeze(-1).clamp(0.0, 9.0)

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        text_ids: torch.Tensor,
        prompt_mel: torch.Tensor,
        prompt_mask: torch.Tensor,
        frame_pad: torch.Tensor | None = None,
    ) -> torch.Tensor:
        text, text_pad = self.text(text_ids)
        pm = prompt_mask.unsqueeze(-1).to(x_t.dtype)
        h = self.in_proj(torch.cat([x_t, prompt_mel, pm], dim=-1))
        h = h + sinusoidal_positions(h.size(1), h.size(2), h.device, h.dtype)[None]

        cond = self.time(t) + self._style_vector(prompt_mel, prompt_mask)
        for block in self.blocks:
            h = block(h, text, cond, text_pad, frame_pad)
        return self.out(h)
