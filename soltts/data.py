from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .audio import read_wav, linear_resample
from .text import encode_bytes, insert_training_sep


class ManifestDataset(Dataset):
    def __init__(self, manifest: str, sample_rate: int) -> None:
        self.sample_rate = sample_rate
        self.base = Path(manifest).resolve().parent
        self.items = []
        with open(manifest, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    self.items.append(item)
        if not self.items:
            raise ValueError("Manifest is empty")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        item = self.items[i]
        p = Path(item["audio"])
        if not p.is_absolute():
            p = self.base / p
        wav, sr = read_wav(p)
        if sr != self.sample_rate:
            wav = linear_resample(wav, sr, self.sample_rate)
        wav = wav.clamp(-1, 1)
        text = str(item["text"])
        return wav, text


def collate_audio(batch):
    wavs, texts = zip(*batch)
    lengths = torch.tensor([w.numel() for w in wavs], dtype=torch.long)
    max_n = int(lengths.max())
    audio = torch.zeros(len(wavs), max_n)
    for i, w in enumerate(wavs):
        audio[i, : w.numel()] = w
    return audio, lengths, list(texts)


def build_text_batch(texts: list[str], prompt_fractions: list[float]) -> torch.Tensor:
    rows = []
    for text, frac in zip(texts, prompt_fractions):
        ids = encode_bytes(text)
        rows.append(insert_training_sep(ids, frac))
    m = max(map(len, rows))
    out = torch.zeros(len(rows), m, dtype=torch.long)
    for i, row in enumerate(rows):
        out[i, : len(row)] = torch.tensor(row, dtype=torch.long)
    return out
