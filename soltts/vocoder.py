from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class Snake(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.alpha.abs().clamp_min(1e-4)
        return x + torch.sin(a * x).pow(2) / a


class ResBlock(nn.Module):
    def __init__(self, channels: int, kernel: int = 3, dilations=(1, 3, 5)) -> None:
        super().__init__()
        self.a = nn.ModuleList()
        self.b = nn.ModuleList()
        for d in dilations:
            pad = (kernel * d - d) // 2
            self.a.append(nn.Sequential(Snake(channels), nn.Conv1d(channels, channels, kernel, dilation=d, padding=pad)))
            self.b.append(nn.Sequential(Snake(channels), nn.Conv1d(channels, channels, kernel, padding=kernel // 2)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for a, b in zip(self.a, self.b):
            x = x + b(a(x))
        return x


class Vocoder(nn.Module):
    """Compact BigVGAN/HiFi-GAN-inspired generator, implemented only with torch."""
    def __init__(
        self,
        n_mels: int = 100,
        base_channels: int = 256,
        upsample_rates=(8, 8, 2, 2),
        upsample_kernels=(16, 16, 4, 4),
    ) -> None:
        super().__init__()
        self.pre = nn.Conv1d(n_mels, base_channels, 7, padding=3)
        ups, blocks = [], []
        ch = base_channels
        for u, k in zip(upsample_rates, upsample_kernels):
            out = max(32, ch // 2)
            pad = (k - u) // 2
            ups.append(nn.ConvTranspose1d(ch, out, k, stride=u, padding=pad))
            blocks.append(nn.ModuleList([ResBlock(out, 3), ResBlock(out, 7), ResBlock(out, 11)]))
            ch = out
        self.ups = nn.ModuleList(ups)
        self.blocks = nn.ModuleList(blocks)
        self.post = nn.Sequential(Snake(ch), nn.Conv1d(ch, 1, 7, padding=3), nn.Tanh())

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        # mel [B, T, M]
        x = self.pre(mel.transpose(1, 2))
        for up, bank in zip(self.ups, self.blocks):
            x = up(F.silu(x))
            x = sum(block(x) for block in bank) / len(bank)
        return self.post(x).squeeze(1)


class PeriodDiscriminator(nn.Module):
    def __init__(self, period: int) -> None:
        super().__init__()
        self.period = period
        chans = [1, 32, 128, 512, 1024]
        layers = []
        for i in range(len(chans) - 1):
            layers.append(nn.Conv2d(chans[i], chans[i + 1], (5, 1), stride=(3 if i < 3 else 1, 1), padding=(2, 0)))
        self.layers = nn.ModuleList(layers)
        self.post = nn.Conv2d(chans[-1], 1, (3, 1), padding=(1, 0))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        # x [B, N]
        b, n = x.shape
        if n % self.period:
            x = F.pad(x, (0, self.period - n % self.period), mode="reflect")
        x = x.view(b, 1, -1, self.period)
        feats = []
        for layer in self.layers:
            x = F.leaky_relu(layer(x), 0.1)
            feats.append(x)
        x = self.post(x)
        feats.append(x)
        return x.flatten(1), feats


class ScaleDiscriminator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        cfg = [
            (1, 64, 15, 1, 7, 1),
            (64, 128, 41, 4, 20, 4),
            (128, 256, 41, 4, 20, 16),
            (256, 512, 41, 4, 20, 16),
            (512, 1024, 41, 4, 20, 16),
            (1024, 1024, 5, 1, 2, 1),
        ]
        self.layers = nn.ModuleList([
            nn.Conv1d(a, b, k, stride=s, padding=p, groups=g) for a, b, k, s, p, g in cfg
        ])
        self.post = nn.Conv1d(1024, 1, 3, padding=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = x.unsqueeze(1)
        feats = []
        for layer in self.layers:
            x = F.leaky_relu(layer(x), 0.1)
            feats.append(x)
        x = self.post(x)
        feats.append(x)
        return x.flatten(1), feats


class MultiDiscriminator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.period = nn.ModuleList([PeriodDiscriminator(p) for p in (2, 3, 5, 7, 11)])
        self.scale = nn.ModuleList([ScaleDiscriminator() for _ in range(3)])

    def forward(self, x: torch.Tensor):
        out = []
        for d in self.period:
            out.append(d(x))
        cur = x
        for i, d in enumerate(self.scale):
            out.append(d(cur))
            if i < len(self.scale) - 1:
                cur = F.avg_pool1d(cur.unsqueeze(1), 4, 2, 1).squeeze(1)
        return out


def discriminator_loss(real_out, fake_out) -> torch.Tensor:
    loss = 0.0
    for (r, _), (f, _) in zip(real_out, fake_out):
        loss = loss + (r - 1).pow(2).mean() + f.pow(2).mean()
    return loss


def generator_adv_loss(fake_out) -> torch.Tensor:
    return sum((f - 1).pow(2).mean() for f, _ in fake_out)


def feature_matching_loss(real_out, fake_out) -> torch.Tensor:
    loss = 0.0
    for (_, rf), (_, ff) in zip(real_out, fake_out):
        for a, b in zip(rf, ff):
            loss = loss + (a.detach() - b).abs().mean()
    return loss


def multi_resolution_stft_loss(real: torch.Tensor, fake: torch.Tensor) -> torch.Tensor:
    total = 0.0
    for n_fft, hop, win in ((1024, 256, 1024), (512, 128, 512), (2048, 512, 2048)):
        window = torch.hann_window(win, device=real.device, dtype=real.dtype)
        r = torch.stft(real, n_fft, hop, win, window, return_complex=True).abs().clamp_min(1e-5)
        f = torch.stft(fake, n_fft, hop, win, window, return_complex=True).abs().clamp_min(1e-5)
        total = total + (r - f).abs().mean() + (r.log() - f.log()).abs().mean()
    return total / 3.0
