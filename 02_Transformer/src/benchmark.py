"""Time the selected run as described in results/benchmark_protocol.md.

    python src/benchmark.py --run-name xlmr-head256
    python src/benchmark.py --run-name xlmr-head256 --training-repeats 5

Inference timing covers tokenisation, device transfer, forward pass and argmax.
"raw" mode also runs the shared cleaner. Loading includes the device transfer.
"""

import argparse
import json
import os
import platform
import statistics
import time
from datetime import date

import numpy as np
import psutil
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import DEVICE, MODELS, RESULTS, encode, load_split, predict
from src.preprocessing import clean_text


def sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def timed(function):
    sync()
    started = time.perf_counter()
    result = function()
    sync()
    return (time.perf_counter() - started) * 1000, result


def summary(values):
    return {"count": len(values), "mean": statistics.mean(values), "median": statistics.median(values),
            "p95": float(np.percentile(values, 95)),
            "sample_std": statistics.stdev(values) if len(values) > 1 else 0.0}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--split", default="test", choices=["test", "validation"])
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--batches", type=int, default=10)
    parser.add_argument("--training-repeats", type=int, default=0)
    args = parser.parse_args()

    folder = MODELS / args.run_name
    record = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    config = record["config"]

    def load():
        return (AutoTokenizer.from_pretrained(folder),
                AutoModelForSequenceClassification.from_pretrained(folder).to(DEVICE).eval())

    loads = []
    for _ in range(6):
        elapsed, (tokenizer, model) = timed(load)
        loads.append(elapsed)

    rows = load_split(args.split)

    def classify(texts, batch_size, clean=False):
        if clean:
            texts = [clean_text(t) for t in texts]
        encoded = encode(tokenizer, texts, config["max_length"], config["truncation"])
        return [int(p >= 0.5) for p in predict(model, tokenizer, encoded, batch_size)]

    for row in rows[:10]:  # warm-up
        classify([row["text"]], 1)

    observations = []
    for mode, column, clean in (("model_only", "text", False), ("raw", "original_text", True)):
        for round_number in range(1, args.rounds + 1):
            for row in rows:
                elapsed, _ = timed(lambda: classify([row[column]], 1, clean))
                observations.append({"mode": mode, "round": round_number, "review_id": row["review_id"],
                                     "language": row["language"], "ms": elapsed})

    single = {}
    for mode in ("model_only", "raw"):
        for group in ("overall", "en", "ms"):
            single[f"{mode}_{group}"] = summary([o["ms"] for o in observations if o["mode"] == mode
                                                 and group in ("overall", o["language"])])

    texts = [r["text"] for r in rows]
    classify(texts, config["batch_size"])  # warm-up
    batches = [timed(lambda: classify(texts, config["batch_size"]))[0] for _ in range(args.batches)]

    process = psutil.Process()
    peak_rss = process.memory_info().rss  # sampled in an untimed pass, after each batch
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for start in range(0, len(texts), config["batch_size"]):
        classify(texts[start:start + config["batch_size"]], config["batch_size"])
        peak_rss = max(peak_rss, process.memory_info().rss)

    artifact = sum(f.stat().st_size for f in folder.iterdir() if f.is_file())
    result = {
        "run_name": args.run_name, "run_date": date.today().isoformat(), "split": args.split,
        "environment": {**record["environment"], "cpu": platform.processor(),
                        "logical_processors": os.cpu_count(), "torch_threads": torch.get_num_threads(),
                        "ram_bytes": psutil.virtual_memory().total,
                        "vram_bytes": torch.cuda.get_device_properties(0).total_memory
                        if DEVICE == "cuda" else None},
        "settings": {"precision": "fp16 autocast" if DEVICE == "cuda" else "fp32",
                     "max_length": config["max_length"], "truncation": config["truncation"],
                     "padding": "longest in batch", "deployment": "local"},
        "loading_ms": {"first": loads[0], "repeated": summary(loads[1:]),
                       "cache": "first load may already be in the OS file cache"},
        "single_inference_ms": single,
        "batch": {"reviews_per_pass": len(texts), "batch_size": config["batch_size"],
                  "full_pass_ms": summary(batches),
                  "reviews_per_second": len(texts) * len(batches) / (sum(batches) / 1000)},
        "size_and_memory": {"artifact_bytes": artifact, "artifact_mib": artifact / 2**20,
                            "sampled_peak_rss_bytes": peak_rss,
                            "rss_sampling": "after each inference batch",
                            "peak_gpu_bytes": torch.cuda.max_memory_allocated()
                            if DEVICE == "cuda" else None},
        "raw_loading_ms": loads,
        "raw_batch_ms": batches,
        "raw_single_observations": observations,
    }

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"benchmark_{args.split}.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")  # keep inference timings if training fails

    if args.training_repeats:
        from train import fit
        del model
        torch.cuda.empty_cache()
        namespace = argparse.Namespace(**config)
        seconds = [fit(namespace, save=False)["training_seconds"] for _ in range(args.training_repeats)]
        result["training_seconds"] = {**summary(seconds), "raw": seconds,
                                      "includes": "tokenisation and per-epoch validation"}

    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("loading_ms", "batch", "size_and_memory")}, indent=2))
    print(json.dumps(single["model_only_overall"], indent=2))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
