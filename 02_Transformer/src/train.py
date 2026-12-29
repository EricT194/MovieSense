"""Fine-tune a multilingual encoder on train.csv and select the best epoch on validation.csv.

The test split is never read here.

    python src/train.py --run-name xlmr-head256
"""

import argparse
import csv
import json
import platform
import time
from pathlib import Path

import torch
import transformers
from huggingface_hub import try_to_load_from_cache
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from common import (DEVICE, LABELS, MODELS, RESULTS, collate, encode, load_split,
                    predict, set_seed)
from src.evaluation import evaluate_predictions


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--model", default="xlm-roberta-base")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--truncation", choices=["head", "head_tail"], default="head")
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def resolved_revision(model, revision):
    """Commit hash of the downloaded checkpoint, taken from its cache folder name."""
    path = try_to_load_from_cache(model, "config.json", revision=revision)
    return Path(path).parent.name if isinstance(path, str) else None


def fit(args, save=True):
    """Train one configuration and return its record. Timing includes tokenisation."""
    set_seed(args.seed)
    train_rows, val_rows = load_split("train"), load_split("validation")
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, revision=args.revision, num_labels=2, id2label=LABELS,
        label2id={name: index for index, name in LABELS.items()},
    ).to(DEVICE)
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()

    started = time.perf_counter()
    train_ids = encode(tokenizer, [r["text"] for r in train_rows], args.max_length, args.truncation)
    val_ids = encode(tokenizer, [r["text"] for r in val_rows], args.max_length, args.truncation)
    loader = DataLoader(
        list(zip(train_ids, [int(r["label"]) for r in train_rows])),
        batch_size=args.batch_size, shuffle=True,
        collate_fn=lambda items: (collate(tokenizer, [i for i, _ in items]),
                                  torch.tensor([y for _, y in items], device=DEVICE)),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    steps = len(loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(steps * args.warmup_ratio), steps)
    scaler = torch.amp.GradScaler(enabled=DEVICE == "cuda")

    history, best = [], None
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch, labels in loader:
            optimizer.zero_grad()
            with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                loss = model(**batch, labels=labels).loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.item()

        guesses = [int(p >= 0.5) for p in predict(model, tokenizer, val_ids, args.batch_size)]
        scores = evaluate_predictions([int(r["label"]) for r in val_rows], guesses,
                                      [r["language"] for r in val_rows])
        row = {"epoch": epoch, "train_loss": total_loss / len(loader),
               **{f"{group}_macro_f1": scores[group]["macro_f1"] for group in scores}}
        history.append(row)
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()),
              flush=True)

        if best is None or row["overall_macro_f1"] > best["overall_macro_f1"]:
            best = row
            if save:
                model.save_pretrained(MODELS / args.run_name)
                tokenizer.save_pretrained(MODELS / args.run_name)

    truncated = {}
    for name, rows in (("train", train_rows), ("validation", val_rows)):
        lengths = [len(ids) for ids in tokenizer([r["text"] for r in rows], verbose=False)["input_ids"]]
        for language in ("en", "ms"):
            group = [n for n, r in zip(lengths, rows) if r["language"] == language]
            truncated[f"{name}_{language}"] = sum(n > args.max_length for n in group) / len(group)

    return {
        "config": vars(args),
        "resolved_revision": resolved_revision(args.model, args.revision),
        "selection_criterion": "highest validation overall macro F1 across epochs",
        "padding": "longest in batch",
        "share_truncated": truncated,
        "best": best,
        "history": history,
        "training_seconds": time.perf_counter() - started,
        "peak_gpu_bytes": torch.cuda.max_memory_allocated() if DEVICE == "cuda" else None,
        "parameters": sum(p.numel() for p in model.parameters()),
        "environment": {
            "python": platform.python_version(), "os": platform.platform(),
            "torch": torch.__version__, "transformers": transformers.__version__,
            "device": torch.cuda.get_device_name() if DEVICE == "cuda" else "cpu",
        },
    }


def main():
    args = parse_args()
    record = fit(args)
    (MODELS / args.run_name / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")

    RESULTS.mkdir(parents=True, exist_ok=True)
    table = RESULTS / "validation_selection.csv"
    row = {**record["config"], "best_epoch": record["best"]["epoch"],
           **{k: v for k, v in record["best"].items() if k.endswith("macro_f1")},
           "training_seconds": round(record["training_seconds"], 1)}
    new = not table.exists()
    with table.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)
    print(f"Saved models/{args.run_name} and added a row to {table.name}")


if __name__ == "__main__":
    main()
