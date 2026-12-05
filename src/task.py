"""The verification task, independent of any model.

Shared by every system we evaluate (Qwen zero-shot, Qwen + LoRA, Claude, GPT),
so they all see the same pairs, the same task wording, and the same pixels.
Deliberately torch-free so the API baselines run on a laptop.
"""

import io
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent.parent

LABELS = ("genuine", "forged")

# Signature scans are near-binary line drawings, so little is lost at low
# resolution. Every model gets images downscaled to at most this many pixels.
MAX_PIXELS = 448 * 448

TASK = (
    "You are assisting with mail-ballot signature verification. "
    "The first image is a known genuine reference signature from a voter. "
    "The second image is a questioned signature. "
    "Compare overall shape, letter forms, slant, proportions, and pen rhythm. "
)

# Open-weight models: a one-word answer, scored from the first answer token.
PROMPT = TASK + (
    "Answer with exactly one word: 'genuine' if the questioned signature was "
    "written by the same person, or 'forged' if it was not."
)

# Verdict first, explanation after (Inkling, from 2026-11-24). The first token is
# still the verdict and is scored exactly like PROMPT; the explanation is only
# generated when a human reviewer needs it, and cannot influence the verdict.
EXPLAIN_PROMPT = TASK + (
    "Start your answer with exactly one word: 'genuine' if the questioned "
    "signature was written by the same person, or 'forged' if it was not. Then "
    "briefly explain which features led to your decision."
)

# Reason first, then the verdict (GRPO on Qwen3.5-2B, 2026-11-26). The model
# writes a short comparison and a final "Answer: genuine|forged" line; the
# verdict is scored from the token after "Answer:" (vlm_common.score_pair_reasoning).
REASON_PROMPT = TASK + (
    "First compare the two signatures in two or three short sentences, naming "
    "the specific features that match or differ. Then write a final line "
    "'Answer: genuine' if the questioned signature was written by the same "
    "person, or 'Answer: forged' if it was not."
)

# API models expose no token probabilities (Claude) or not reliably (reasoning
# GPT models), so they state a verdict plus a 0-100 confidence instead.
API_PROMPT = TASK + (
    "Decide whether the questioned signature was written by the same person "
    "('genuine') or not ('forged'), and give your confidence in that verdict "
    "from 50 (a coin flip) to 100 (certain)."
)

API_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": list(LABELS)},
        "confidence": {"type": "integer", "minimum": 0, "maximum": 100},
    },
    "required": ["verdict", "confidence"],
    "additionalProperties": False,
}


def verbal_to_p_genuine(verdict: str, confidence: int) -> float:
    c = min(max(confidence, 0), 100) / 100
    return c if verdict == "genuine" else 1 - c


def load_pairs(split: str, limit: int = 0) -> list:
    path = ROOT / "data" / f"pairs_{split}.jsonl"
    pairs = [json.loads(line) for line in path.read_text().splitlines()]
    return pairs[:limit] if limit else pairs


def otsu_threshold(gray: np.ndarray) -> int:
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    w = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mu[-1] * w - mu) ** 2 / (w * (1 - w))
    return int(np.nanargmax(between))


def binarize_crop(gray: np.ndarray, margin: int = 10) -> np.ndarray:
    """Black ink on pure white, cropped to the ink's bounding box.

    CEDAR's genuine scans have a light-gray background and its forgeries a
    pure-white one: from global brightness statistics alone a logistic
    regression separates them perfectly on unseen writers (src/check_shortcut.py).
    Binarizing (Otsu) removes the background, and cropping removes the scan
    crop's size/aspect, so models have to compare the handwriting itself.
    """
    ink = gray <= otsu_threshold(gray)
    ys, xs = np.nonzero(ink)
    if len(ys) == 0:
        return np.full_like(gray, 255)
    y0, y1 = max(ys.min() - margin, 0), min(ys.max() + margin + 1, gray.shape[0])
    x0, x1 = max(xs.min() - margin, 0), min(xs.max() + margin + 1, gray.shape[1])
    return np.where(ink[y0:y1, x0:x1], 0, 255).astype(np.uint8)


def augment(im: Image.Image, rng: random.Random) -> Image.Image:
    """Mild, label-preserving variation (training only): pen width, a small
    rotation, and a small change of size/aspect -- the kind of variation
    between two genuine signatures, or between a scan and a phone photo."""
    r = rng.random()
    if r < 0.25:
        im = im.filter(ImageFilter.MinFilter(3))  # thicker strokes (ink is dark)
    elif r < 0.40:
        im = im.filter(ImageFilter.MaxFilter(3))  # thinner strokes
    im = im.rotate(rng.uniform(-5, 5), resample=Image.BICUBIC, expand=True, fillcolor=255)
    s, a = rng.uniform(0.9, 1.1), rng.uniform(0.95, 1.05)
    w, h = im.size
    return im.resize((max(1, round(w * s * a)), max(1, round(h * s / a))), Image.LANCZOS)


def load_image(rel_path: str, rng: random.Random | None = None) -> Image.Image:
    """The image every system sees: binarized, cropped, (augmented if rng is
    given), then downscaled to at most MAX_PIXELS."""
    path = Path(rel_path)
    gray = np.asarray(Image.open(path if path.is_absolute() else ROOT / path).convert("L"))
    im = Image.fromarray(binarize_crop(gray))
    if rng is not None:
        im = augment(im, rng)
    w, h = im.size
    if w * h > MAX_PIXELS:
        s = (MAX_PIXELS / (w * h)) ** 0.5
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    return im.convert("RGB")


def load_splits() -> dict:
    return json.loads((ROOT / "data" / "splits.json").read_text())


def sample_pair(writer: str, entry: dict, label: str, rng: random.Random) -> dict:
    """One (reference, query) pair of a single writer.
    genuine: two different genuine samples; forged: a genuine reference and a
    skilled forgery of the same writer."""
    if label == "genuine":
        ref, query = rng.sample(entry["genuine"], 2)
    else:
        ref, query = rng.choice(entry["genuine"]), rng.choice(entry["forgery"])
    return {"writer": writer, "ref": ref, "query": query, "label": label}


def sample_sigcomp_pair(writer: str, entry: dict, label: str, rng: random.Random) -> dict:
    """One SigComp training pair, shaped like the evaluation pairs: a reference
    signature plus a questioned one (genuine, or a skilled forgery of the same
    writer). Entries come from data/sigcomp_manifest.json (src/split_sigcomp.py)."""
    query = rng.choice(entry["genuine" if label == "genuine" else "forgery"])
    return {"writer": writer, "ref": rng.choice(entry["reference"]), "query": query, "label": label}


def png_bytes(rel_path: str) -> bytes:
    buf = io.BytesIO()
    load_image(rel_path).save(buf, format="PNG")
    return buf.getvalue()
