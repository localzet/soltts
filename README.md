# SolTTS — fully local, dependency-minimal neural TTS

SolTTS is a from-scratch research stack for high-naturalness TTS. It does **not** call any cloud service and does not require `ffmpeg`, `librosa`, `torchaudio`, `phonemizer`, `espeak`, NumPy, or a web connection at inference. The only non-stdlib runtime dependency is **PyTorch**.

This repository contains architecture and training code, **not pretrained weights**. Human-like quality comes from training on enough clean, licensed speech data.

## Architecture

```text
UTF-8 text ── byte tokenizer ── Transformer text encoder ─────────────┐
                                                                      │ cross-attention
reference WAV ── STFT+mel ── prompt mel/style ──┐                     ▼
                                                ├── Conditional Flow Transformer ── mel
noise ──────────────────────────────────────────┘                           │
                                                                            ▼
                                                               periodic neural vocoder
                                                                            │
                                                                            ▼
                                                                      24 kHz WAV
```

Core choices:

- **Byte-level UTF-8 text frontend**: multilingual and no G2P system dependency. Russian works natively if the training corpus has enough Russian text/audio coverage.
- **Conditional Flow Matching**: non-autoregressive mel generation; prompt audio provides zero-shot voice/style conditioning.
- **Reference transcript separator**: during training a separator is inserted around an approximate prompt boundary, so inference can condition on `ref_text + target_text` without a forced aligner.
- **Learned utterance-duration head**: predicts total mel length from text + reference style, reducing compressed speech and unnatural trailing silence.
- **Periodic-activation GAN vocoder**: implemented from scratch in PyTorch, inspired by modern BigVGAN/HiFi-GAN design patterns.
- **No network calls** anywhere in the code.

## What “no dependencies” realistically means

For SOTA neural TTS, matrix kernels, autograd and GPU support need a tensor runtime. SolTTS therefore uses one heavy dependency during the practical phase: `torch`. Everything else is standard library code. After the model is stable, the inference graph can be ported to a small C++/CUDA runtime or a statically linked backend, but doing that first would add a large amount of engineering without improving voice quality.

## Dataset

Use short, clean utterances (roughly 2–15 s), PCM WAV, and JSONL:

```json
{"audio":"wav/000001.wav","text":"Добрый вечер. Это тест синтеза речи."}
{"audio":"wav/000002.wav","text":"Интонация должна звучать естественно."}
```

Recommended data strategy:

- dedicated single voice: 20–50 h excellent studio speech can already become strong;
- robust expressive single voice: 100–300 h with conversational/prosodic variety;
- zero-shot multi-speaker: thousands of hours across many speakers;
- remove clipping, music, reverb, duplicated takes, wrong transcripts and aggressive denoising artifacts;
- preserve breaths and natural pauses unless they are genuinely bad recordings.

For Russian, keep `ё` where it is pronounced, normalize numbers consistently, and include questions, dialogue, abbreviations, dates, names and loanwords. Byte-level modeling avoids a phonemizer dependency but makes corpus coverage more important.

## Install

```bash
python -m venv .venv
# activate it
pip install -e . --no-build-isolation
```

CUDA is optional but training a serious model without a GPU is impractical.

## 1. Estimate mel statistics

```bash
python scripts/compute_mel_stats.py --manifest data/train.jsonl
```

Copy `mel_mean` and `mel_std` into `configs/base.json` before acoustic training.

## 2. Train vocoder

```bash
python scripts/train_vocoder.py \
  --manifest data/train.jsonl \
  --config configs/base.json \
  --batch 8 \
  --steps 500000
```

The default 24 kHz / hop 256 generator upsamples by 256x.

## 3. Train acoustic flow model

```bash
python scripts/train_acoustic.py \
  --manifest data/train.jsonl \
  --config configs/base.json \
  --batch 8 \
  --steps 300000
```

For a multi-speaker model, random reference prompts are learned implicitly from each utterance. For a single-speaker model, the 15% prompt-free training examples let it synthesize without a reference clip.

## 4. Synthesize

Single-speaker / prompt-free:

```bash
python scripts/synthesize.py \
  --acoustic checkpoints/acoustic.pt \
  --vocoder checkpoints/vocoder.pt \
  --text "Привет. Это полностью локальный синтез речи." \
  --out out.wav
```

Reference-conditioned voice/style:

```bash
python scripts/synthesize.py \
  --acoustic checkpoints/acoustic.pt \
  --vocoder checkpoints/vocoder.pt \
  --ref-wav samples/ref.wav \
  --ref-text "Точная расшифровка референсной фразы." \
  --text "Новый текст тем же голосом и близкой манерой." \
  --steps 24 \
  --out out.wav
```

Use reference voices you have permission to synthesize.

## Quality knobs

- `configs/quality_250m.json`: ~250M acoustic parameters; the recommended serious training tier.
- `configs/max_560m.json`: ~560M acoustic parameters; a multi-GPU / high-memory research tier.
- `flow_steps`: 16–32 is the normal range; more steps can help slightly but costs latency.
- training utterances should be semantically and prosodically diverse; data cleanup often matters more than another 20% parameters.
- a 44.1/48 kHz vocoder can add high-frequency realism, but 24 kHz is a better first target for model iteration.

## Deliberate omissions in v0.1

The code is intentionally dependency-minimal, so v0.1 does not include a pretrained ASR, forced aligner, external pitch extractor, emotion classifier, or pronunciation dictionary. Those are useful during dataset preparation and evaluation, but they are not required by the runtime architecture.

For production quality, the next upgrades should be: learned utterance-duration prediction, text normalization for numbers/dates, explicit prosody/style tokens, EMA weights, distributed training, bucketing by duration, and a 44.1 kHz vocoder.
