from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

import torch
from torch import nn


def read_wav(path: str | Path) -> tuple[torch.Tensor, int]:
    """Read mono/stereo PCM WAV without soundfile/torchaudio. Returns mono float32 [-1, 1]."""
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        n = wf.getnframes()
        raw = wf.readframes(n)

    if sampwidth == 1:
        x = torch.tensor(list(raw), dtype=torch.float32).sub_(128.0).div_(128.0)
    elif sampwidth == 2:
        vals = struct.unpack("<" + "h" * (len(raw) // 2), raw)
        x = torch.tensor(vals, dtype=torch.float32).div_(32768.0)
    elif sampwidth == 4:
        vals = struct.unpack("<" + "i" * (len(raw) // 4), raw)
        x = torch.tensor(vals, dtype=torch.float32).div_(2147483648.0)
    else:
        raise ValueError(f"Unsupported PCM width: {sampwidth * 8} bit")

    if channels > 1:
        x = x.view(-1, channels).mean(dim=1)
    return x.contiguous(), sr


def write_wav(path: str | Path, audio: torch.Tensor, sr: int) -> None:
    y = audio.detach().float().cpu().flatten().clamp(-1, 1)
    pcm = (y * 32767.0).round().to(torch.int16).tolist()
    raw = struct.pack("<" + "h" * len(pcm), *pcm)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(raw)


def linear_resample(x: torch.Tensor, src_sr: int, dst_sr: int) -> torch.Tensor:
    if src_sr == dst_sr:
        return x
    n = max(1, round(x.numel() * dst_sr / src_sr))
    return torch.nn.functional.interpolate(
        x.view(1, 1, -1), size=n, mode="linear", align_corners=False
    ).view(-1)


def _hz_to_mel(hz: torch.Tensor) -> torch.Tensor:
    return 2595.0 * torch.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: torch.Tensor) -> torch.Tensor:
    return 700.0 * (torch.pow(10.0, mel / 2595.0) - 1.0)


def mel_filterbank(sr: int, n_fft: int, n_mels: int, f_min: float, f_max: float) -> torch.Tensor:
    f_max = min(float(f_max), sr / 2)
    lo = _hz_to_mel(torch.tensor(float(f_min)))
    hi = _hz_to_mel(torch.tensor(float(f_max)))
    mel_pts = torch.linspace(lo, hi, n_mels + 2)
    hz = _mel_to_hz(mel_pts)
    bins = torch.floor((n_fft + 1) * hz / sr).long().clamp(0, n_fft // 2)
    fb = torch.zeros(n_mels, n_fft // 2 + 1)
    for m in range(1, n_mels + 1):
        l, c, r = int(bins[m - 1]), int(bins[m]), int(bins[m + 1])
        if c <= l:
            c = min(l + 1, n_fft // 2)
        if r <= c:
            r = min(c + 1, n_fft // 2)
        if c > l:
            fb[m - 1, l:c] = torch.linspace(0, 1, c - l)
        if r > c:
            fb[m - 1, c:r] = torch.linspace(1, 0, r - c)
    # Slaney-like area normalization.
    enorm = 2.0 / (hz[2 : n_mels + 2] - hz[:n_mels]).clamp_min(1e-6)
    return fb * enorm[:, None]


class MelSpec(nn.Module):
    def __init__(
        self,
        sample_rate: int = 24000,
        n_fft: int = 1024,
        win_length: int = 1024,
        hop_length: int = 256,
        n_mels: int = 100,
        f_min: float = 20.0,
        f_max: float = 12000.0,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.register_buffer("window", torch.hann_window(win_length), persistent=False)
        self.register_buffer(
            "fb",
            mel_filterbank(sample_rate, n_fft, n_mels, f_min, f_max),
            persistent=False,
        )

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        # audio: [B, N] or [N]
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        spec = torch.stft(
            audio,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window.to(audio.device),
            center=True,
            return_complex=True,
        ).abs()
        mel = torch.einsum("mf,bft->bmt", self.fb.to(spec.device, spec.dtype), spec)
        return torch.log(mel.clamp_min(1e-5)).transpose(1, 2)  # [B, T, M]
