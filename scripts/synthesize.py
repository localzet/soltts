from __future__ import annotations

import argparse
import math

import torch

from soltts.audio import MelSpec, linear_resample, read_wav, write_wav
from soltts.flow import sample_flow
from soltts.model import FlowTTS
from soltts.text import encode_bytes, encode_prompt_target, visible_len
from soltts.vocoder import Vocoder


def load_models(acoustic_path: str, vocoder_path: str, device: torch.device):
    a = torch.load(acoustic_path, map_location="cpu", weights_only=False)
    v = torch.load(vocoder_path, map_location="cpu", weights_only=False)
    cfg = a["config"]
    model = FlowTTS(cfg["n_mels"], cfg["model_dim"], cfg["model_layers"], cfg["model_heads"], cfg["text_layers"], cfg["dropout"])
    model.load_state_dict(a["model"]); model.to(device).eval()
    voc = Vocoder(cfg["n_mels"], cfg["vocoder_base_channels"], tuple(cfg["vocoder_upsample_rates"]), tuple(cfg["vocoder_upsample_kernels"]))
    voc.load_state_dict(v["generator"]); voc.to(device).eval()
    return model, voc, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acoustic", required=True)
    ap.add_argument("--vocoder", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", default="out.wav")
    ap.add_argument("--ref-wav")
    ap.add_argument("--ref-text", default="")
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--temperature", type=float, default=0.9)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, voc, cfg = load_models(args.acoustic, args.vocoder, device)
    mel_fn = MelSpec(cfg["sample_rate"], cfg["n_fft"], cfg["win_length"], cfg["hop_length"], cfg["n_mels"], cfg["f_min"], cfg["f_max"]).to(device)

    if args.ref_wav:
        wav, sr = read_wav(args.ref_wav)
        wav = linear_resample(wav, sr, cfg["sample_rate"]).to(device)
        ref_mel_raw = mel_fn(wav)[0]
        ref_mel = (ref_mel_raw - cfg["mel_mean"]) / max(cfg["mel_std"], 1e-6)
        ref_frames = ref_mel.size(0)
        ids = encode_prompt_target(args.ref_text, args.text)
        prompt = ref_mel.unsqueeze(0)
        prompt_frames = ref_frames
    else:
        ids = encode_bytes(args.text)
        prompt = torch.zeros(1, 0, cfg["n_mels"], device=device)
        prompt_frames = 0

    text_ids = torch.tensor(ids, device=device, dtype=torch.long).unsqueeze(0)
    if prompt_frames:
        dur_mask = torch.ones(1, prompt_frames, dtype=torch.bool, device=device)
    else:
        dur_mask = torch.zeros(1, 0, dtype=torch.bool, device=device)
    with torch.no_grad():
        predicted_total = int(torch.exp(model.duration_log_frames(text_ids, prompt, dur_mask))[0].item() + 0.5)
    # Keep the prompt intact; speed scales only newly synthesized speech.
    if prompt_frames:
        generated = max(8, predicted_total - prompt_frames)
        total_frames = prompt_frames + max(8, round(generated / max(args.speed, 1e-3)))
    else:
        total_frames = max(8, round(predicted_total / max(args.speed, 1e-3)))
    # Guard against a bad early-training duration predictor.
    heuristic_seconds = max(0.25, visible_len(args.text) / 13.0)
    heuristic_frames = round(heuristic_seconds * cfg["sample_rate"] / cfg["hop_length"])
    if total_frames <= prompt_frames + 4 or total_frames > prompt_frames + max(heuristic_frames * 4, 256):
        total_frames = prompt_frames + max(8, round(heuristic_frames / max(args.speed, 1e-3)))

    mel_norm = sample_flow(model, text_ids, prompt, prompt_frames, total_frames, args.steps, args.temperature)
    if prompt_frames:
        mel_norm = mel_norm[:, prompt_frames:]
    mel = mel_norm * cfg["mel_std"] + cfg["mel_mean"]
    audio = voc(mel)[0]
    write_wav(args.out, audio, cfg["sample_rate"])
    print(args.out)

if __name__ == "__main__": main()
