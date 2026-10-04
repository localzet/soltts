from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

PAD = 0
BOS = 1
EOS = 2
SEP = 3
BYTE_OFFSET = 4
VOCAB_SIZE = BYTE_OFFSET + 256

_ws = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00a0", " ")
    text = _ws.sub(" ", text).strip()
    return text


def visible_len(text: str) -> int:
    # A dependency-free proxy for speaking-length estimation.
    return sum(1 for ch in normalize_text(text) if not ch.isspace())


def encode_bytes(text: str, *, bos: bool = True, eos: bool = True) -> list[int]:
    raw = normalize_text(text).encode("utf-8")
    ids = [BYTE_OFFSET + b for b in raw]
    if bos:
        ids.insert(0, BOS)
    if eos:
        ids.append(EOS)
    return ids


def encode_prompt_target(ref_text: str, target_text: str) -> list[int]:
    a = encode_bytes(ref_text, bos=True, eos=False)
    b = encode_bytes(target_text, bos=False, eos=True)
    return a + [SEP] + b


def insert_training_sep(ids: list[int], fraction: float) -> list[int]:
    if len(ids) <= 2:
        return ids
    core = ids[1:-1]
    k = max(0, min(len(core), round(len(core) * fraction)))
    return [BOS] + core[:k] + [SEP] + core[k:] + [EOS]


@dataclass(frozen=True)
class TextBatch:
    ids: "object"
    mask: "object"
