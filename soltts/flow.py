from __future__ import annotations

import torch


def cfm_loss(
    model,
    mel: torch.Tensor,
    text_ids: torch.Tensor,
    prompt_mask: torch.Tensor,
    frame_pad: torch.Tensor | None = None,
) -> torch.Tensor:
    b = mel.size(0)
    t = torch.rand(b, device=mel.device).clamp(1e-4, 1 - 1e-4)
    x0 = torch.randn_like(mel)
    x_t = (1 - t[:, None, None]) * x0 + t[:, None, None] * mel
    prompt = mel * prompt_mask.unsqueeze(-1)
    # Known prompt frames are clamped to ground truth and excluded from loss.
    x_t = torch.where(prompt_mask.unsqueeze(-1), mel, x_t)
    target_v = mel - x0
    pred = model(x_t, t, text_ids, prompt, prompt_mask, frame_pad)
    valid = ~prompt_mask
    if frame_pad is not None:
        valid = valid & ~frame_pad
    loss = (pred - target_v).pow(2).mean(dim=-1)
    return (loss * valid).sum() / valid.sum().clamp_min(1)


@torch.no_grad()
def sample_flow(
    model,
    text_ids: torch.Tensor,
    prompt_mel: torch.Tensor,
    prompt_frames: int,
    total_frames: int,
    steps: int = 24,
    temperature: float = 1.0,
) -> torch.Tensor:
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    b = text_ids.size(0)
    n_mels = model.n_mels
    x = torch.randn(b, total_frames, n_mels, device=device, dtype=dtype) * temperature
    pmask = torch.zeros(b, total_frames, dtype=torch.bool, device=device)
    cond = torch.zeros_like(x)
    if prompt_frames > 0:
        p = prompt_mel[:, :prompt_frames].to(device=device, dtype=dtype)
        cond[:, :prompt_frames] = p
        pmask[:, :prompt_frames] = True
        x[:, :prompt_frames] = p

    dt = 1.0 / steps
    for i in range(steps):
        t = torch.full((b,), (i + 0.5) / steps, device=device, dtype=dtype)
        v = model(x, t, text_ids, cond, pmask, None)
        x = x + dt * v
        if prompt_frames > 0:
            x[:, :prompt_frames] = cond[:, :prompt_frames]
    return x
