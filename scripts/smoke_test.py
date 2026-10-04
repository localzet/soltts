import json
import torch

from soltts.audio import MelSpec
from soltts.flow import cfm_loss, sample_flow
from soltts.model import FlowTTS
from soltts.text import encode_bytes
from soltts.vocoder import Vocoder

cfg = json.load(open("configs/base.json", encoding="utf-8"))
# Tiny variants for a fast structural test.
model = FlowTTS(n_mels=32, dim=64, layers=2, heads=4, text_layers=1, dropout=0.0)
mel = torch.randn(1, 24, 32)
ids = torch.tensor([encode_bytes("Привет, мир!")])
pm = torch.zeros(1, 24, dtype=torch.bool); pm[:, :6] = True
loss = cfm_loss(model, mel, ids, pm)
out = sample_flow(model, ids, mel[:, :6], 6, 24, steps=2)
voc = Vocoder(n_mels=32, base_channels=64, upsample_rates=(4, 4, 4, 4), upsample_kernels=(8, 8, 8, 8))
wave = voc(out)
print("loss", float(loss), "mel", tuple(out.shape), "wave", tuple(wave.shape))
