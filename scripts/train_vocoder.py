from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from soltts.audio import MelSpec
from soltts.data import ManifestDataset, collate_audio
from soltts.vocoder import (
    MultiDiscriminator,
    Vocoder,
    discriminator_loss,
    feature_matching_loss,
    generator_adv_loss,
    multi_resolution_stft_loss,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--config", default="configs/base.json")
    ap.add_argument("--out", default="checkpoints/vocoder.pt")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--steps", type=int, default=500000)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--segment", type=int, default=24576, help="wave samples, divisible by hop")
    args = ap.parse_args()

    cfg = json.load(open(args.config, encoding="utf-8"))
    assert args.segment % cfg["hop_length"] == 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = ManifestDataset(args.manifest, cfg["sample_rate"])
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=0, collate_fn=collate_audio, drop_last=True)
    mel_fn = MelSpec(cfg["sample_rate"], cfg["n_fft"], cfg["win_length"], cfg["hop_length"], cfg["n_mels"], cfg["f_min"], cfg["f_max"]).to(device)
    gen = Vocoder(cfg["n_mels"], cfg["vocoder_base_channels"], tuple(cfg["vocoder_upsample_rates"]), tuple(cfg["vocoder_upsample_kernels"])).to(device)
    disc = MultiDiscriminator().to(device)
    go = torch.optim.AdamW(gen.parameters(), lr=args.lr, betas=(0.8, 0.99))
    do = torch.optim.AdamW(disc.parameters(), lr=args.lr, betas=(0.8, 0.99))
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    it = iter(dl)

    for step in range(1, args.steps + 1):
        try:
            audio, lengths, _ = next(it)
        except StopIteration:
            it = iter(dl); audio, lengths, _ = next(it)
        # Crop a common training segment. Dataset should contain utterances >= segment.
        chunks = []
        for x, n in zip(audio, lengths):
            n = int(n)
            if n < args.segment:
                x = torch.nn.functional.pad(x[:n], (0, args.segment - n))
                s = 0
            else:
                s = torch.randint(0, n - args.segment + 1, (1,)).item()
            chunks.append(x[s:s + args.segment])
        real = torch.stack(chunks).to(device)
        mel = mel_fn(real)
        fake = gen(mel)
        n = min(real.size(1), fake.size(1)); real = real[:, :n]; fake = fake[:, :n]

        do.zero_grad(set_to_none=True)
        r_out = disc(real)
        f_out = disc(fake.detach())
        dloss = discriminator_loss(r_out, f_out)
        dloss.backward(); do.step()

        go.zero_grad(set_to_none=True)
        with torch.no_grad():
            r_out = disc(real)
        f_out = disc(fake)
        gloss = generator_adv_loss(f_out) + 2.0 * feature_matching_loss(r_out, f_out) + 45.0 * multi_resolution_stft_loss(real, fake)
        gloss.backward()
        torch.nn.utils.clip_grad_norm_(gen.parameters(), 10.0)
        go.step()

        if step % 50 == 0:
            print(f"step={step} d={dloss.item():.4f} g={gloss.item():.4f}")
        if step % 5000 == 0 or step == args.steps:
            torch.save({"generator": gen.state_dict(), "config": cfg, "step": step}, out)


if __name__ == "__main__":
    main()
