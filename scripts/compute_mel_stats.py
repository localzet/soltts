from __future__ import annotations

import argparse
import json

import torch
from torch.utils.data import DataLoader

from soltts.audio import MelSpec
from soltts.data import ManifestDataset, collate_audio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--config", default="configs/base.json")
    ap.add_argument("--max-batches", type=int, default=500)
    args = ap.parse_args()
    cfg = json.load(open(args.config, encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = ManifestDataset(args.manifest, cfg["sample_rate"])
    dl = DataLoader(ds, batch_size=4, shuffle=True, collate_fn=collate_audio)
    mel_fn = MelSpec(cfg["sample_rate"], cfg["n_fft"], cfg["win_length"], cfg["hop_length"], cfg["n_mels"], cfg["f_min"], cfg["f_max"]).to(device)
    count = 0; s = 0.0; ss = 0.0
    with torch.no_grad():
        for i, (audio, lengths, _) in enumerate(dl):
            if i >= args.max_batches: break
            mel = mel_fn(audio.to(device))
            for j, n in enumerate(lengths):
                frames = min(mel.size(1), int(n.item() / cfg["hop_length"]) + 1)
                x = mel[j, :frames].float()
                count += x.numel(); s += x.sum().item(); ss += x.square().sum().item()
    mean = s / count; var = max(ss / count - mean * mean, 1e-12)
    print(json.dumps({"mel_mean": mean, "mel_std": var ** 0.5}, ensure_ascii=False, indent=2))

if __name__ == "__main__": main()
