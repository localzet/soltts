from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from soltts.audio import MelSpec
from soltts.data import ManifestDataset, build_text_batch, collate_audio
from soltts.flow import cfm_loss
from soltts.model import FlowTTS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--config", default="configs/base.json")
    ap.add_argument("--out", default="checkpoints/acoustic.pt")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--steps", type=int, default=200000)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--save-every", type=int, default=5000)
    args = ap.parse_args()

    cfg = json.load(open(args.config, encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = ManifestDataset(args.manifest, cfg["sample_rate"])
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=0, collate_fn=collate_audio, drop_last=True)
    mel_fn = MelSpec(cfg["sample_rate"], cfg["n_fft"], cfg["win_length"], cfg["hop_length"], cfg["n_mels"], cfg["f_min"], cfg["f_max"]).to(device)
    model = FlowTTS(cfg["n_mels"], cfg["model_dim"], cfg["model_layers"], cfg["model_heads"], cfg["text_layers"], cfg["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    it = iter(dl)
    model.train()
    for step in range(1, args.steps + 1):
        try:
            audio, sample_lengths, texts = next(it)
        except StopIteration:
            it = iter(dl)
            audio, sample_lengths, texts = next(it)
        audio = audio.to(device)
        with torch.no_grad():
            mel = mel_fn(audio)
            frame_lengths = torch.div(sample_lengths + cfg["hop_length"] - 1, cfg["hop_length"], rounding_mode="floor").clamp(max=mel.size(1)).to(device)
            mel = (mel - cfg["mel_mean"]) / max(cfg["mel_std"], 1e-6)

        prompt_fracs = [0.0 if random.random() < 0.15 else random.uniform(0.10, 0.40) for _ in texts]
        text_ids = build_text_batch(texts, prompt_fracs).to(device)
        frame_pad = torch.arange(mel.size(1), device=device)[None, :] >= frame_lengths[:, None]
        prompt_mask = torch.zeros_like(frame_pad)
        for i, (n, frac) in enumerate(zip(frame_lengths.tolist(), prompt_fracs)):
            prompt_mask[i, : int(n * frac)] = True
        prompt_mask &= ~frame_pad

        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            flow_loss = cfm_loss(model, mel, text_ids, prompt_mask, frame_pad)
            prompt = mel * prompt_mask.unsqueeze(-1)
            pred_log_frames = model.duration_log_frames(text_ids, prompt, prompt_mask)
            duration_loss = torch.nn.functional.mse_loss(
                pred_log_frames, frame_lengths.float().log().clamp(0.0, 9.0)
            )
            loss = flow_loss + 0.05 * duration_loss
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        if step % 50 == 0:
            print(
                f"step={step} loss={loss.item():.5f} "
                f"flow={flow_loss.item():.5f} duration={duration_loss.item():.5f}"
            )
        if step % args.save_every == 0 or step == args.steps:
            torch.save({"model": model.state_dict(), "config": cfg, "step": step}, out)


if __name__ == "__main__":
    main()
