"""Shared helpers for the multilingual Transformer: data, tokenisation and prediction."""

import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SPLITS = ROOT / "Dataset" / "splits"
RESULTS = ROOT / "results" / "transformer"
MODELS = ROOT / "models"
LABELS = {0: "Negative", 1: "Positive"}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_split(name):
    """Read an approved split, refusing to continue if the file differs from the shared copy."""
    path = SPLITS / f"{name}.csv"
    summary = json.loads((ROOT / "results" / "baseline_summary.json").read_text(encoding="utf-8"))
    if hashlib.sha256(path.read_bytes()).hexdigest() != summary["dataset"]["split_sha256"][name]:
        raise SystemExit(f"{path.name} does not match the shared hash. Restore the original file.")
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def encode(tokenizer, texts, max_length, truncation):
    """Tokenise to lists of ids.

    "head" keeps the start of a long review. "head_tail" keeps the first quarter
    and the last three quarters of the budget, because verdicts often come last.
    """
    budget = max_length - tokenizer.num_special_tokens_to_add()
    encoded = []
    for ids in tokenizer(list(texts), add_special_tokens=False, verbose=False)["input_ids"]:
        if len(ids) > budget:
            if truncation == "head_tail":
                head = budget // 4
                ids = ids[:head] + ids[-(budget - head):]
            else:
                ids = ids[:budget]
        encoded.append([tokenizer.cls_token_id, *ids, tokenizer.sep_token_id])
    return encoded


def collate(tokenizer, batch_ids):
    """Pad to the longest sequence in the batch and move to the device."""
    batch = tokenizer.pad({"input_ids": batch_ids}, padding=True, return_tensors="pt")
    return {key: value.to(DEVICE) for key, value in batch.items()}


@torch.inference_mode()
def predict(model, tokenizer, encoded, batch_size):
    """Return the probability of the Positive class for each encoded review."""
    model.eval()
    probabilities = []
    for start in range(0, len(encoded), batch_size):
        batch = collate(tokenizer, encoded[start:start + batch_size])
        with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
            logits = model(**batch).logits
        probabilities.extend(logits.float().softmax(-1)[:, 1].tolist())
    return probabilities
