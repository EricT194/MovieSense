"""Zero-shot vs few-shot LLM sentiment evaluation and benchmarking.

Run from the project root (the folder holding Dataset/ and src/):
    python src/llm_eval.py validate   # choose prompts using VALIDATION only
    python src/llm_eval.py test       # frozen prompts on TEST, with timings
"""

import argparse
import gc
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluation import evaluate_predictions  # shared team evaluator

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
SEED = 42
TEST_SHA256 = "15d0d07a62d6c8a4d4a9797a2cf294d26d739404c1da4e5c26751a94edd08206"
SPLITS = Path("Dataset/splits")
OUT = Path("results_llm")
NAMES = {0: "Negative", 1: "Positive"}

INSTRUCTIONS = {
    "plain": (
        "Classify the sentiment of the movie review as Positive or Negative. "
        "Reply with exactly one word: Positive or Negative."
    ),
    "guided": (
        "You label movie reviews written in English or Malay. Decide the reviewer's "
        "overall opinion of the film, even if the review is mixed or is only one "
        "sentence. Always answer in English with exactly one word: Positive or Negative."
    ),
}


# ---------------------------------------------------------------- prompts
def pick_demos(train, per_cell):
    """Balanced demonstrations from TRAIN only: per_cell for each language x label."""
    pool = train[train.text.str.len().between(80, 600)]
    cells = [
        pool[(pool.language == lang) & (pool.label == label)]
        .sample(per_cell, random_state=SEED)
        for lang in ("en", "ms")
        for label in (0, 1)
    ]
    # Fixed shuffle so labels and languages are not grouped
    return pd.concat(cells).sample(frac=1, random_state=SEED).review_id.tolist()


def build_messages(text, instruction, demo_ids, train_by_id):
    messages = [{"role": "system", "content": instruction}]
    for review_id in demo_ids:
        demo = train_by_id.loc[review_id]
        messages.append({"role": "user", "content": f"Review: {demo.text}"})
        messages.append({"role": "assistant", "content": NAMES[int(demo.label)]})
    messages.append({"role": "user", "content": f"Review: {text}"})
    return messages


def parse(output):
    """Return 1, 0, or None (invalid). Malay label words are accepted."""
    word = output.strip().lower().lstrip("*\"'` ")
    if word.startswith(("positive", "positif")):
        return 1
    if word.startswith(("negative", "negatif")):
        return 0
    return None


# ---------------------------------------------------------------- model
class Runner:
    def load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not torch.cuda.is_available():
            sys.exit("No GPU. In Colab: Runtime > Change runtime type > T4 GPU.")
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, torch_dtype=torch.float16, device_map="cuda"
        ).eval()

    def unload(self):
        del self.model, self.tokenizer
        gc.collect()
        self.torch.cuda.empty_cache()

    def generate(self, message_lists):
        prompts = [
            self.tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
            for m in message_lists
        ]
        batch = self.tokenizer(
            prompts, return_tensors="pt", padding=True, add_special_tokens=False
        ).to("cuda")
        with self.torch.inference_mode():
            out = self.model.generate(
                **batch, max_new_tokens=3, do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        return self.tokenizer.batch_decode(
            out[:, batch["input_ids"].shape[1]:], skip_special_tokens=True
        )

    def sync(self):
        self.torch.cuda.synchronize()


# ---------------------------------------------------------------- helpers
def timed_call(runner, texts, instruction, demos, train_by_id):
    """Time prompt building + tokenising + generation + parsing."""
    runner.sync()
    start = time.perf_counter_ns()
    raw = runner.generate([build_messages(t, instruction, demos, train_by_id) for t in texts])
    labels = [parse(r) for r in raw]
    runner.sync()
    return (time.perf_counter_ns() - start) / 1e6, raw, labels


def score(frame, predictions):
    """Invalid outputs stay in the denominator and count as wrong."""
    scored = [1 - int(a) if p is None else p for a, p in zip(frame.label, predictions)]
    return evaluate_predictions(
        frame.label.to_numpy(), np.array(scored, dtype=int), frame.language.to_numpy()
    )


def stats(values):
    v = np.asarray(values, dtype=float)
    return {
        "n": int(v.size), "mean": float(v.mean()), "median": float(np.median(v)),
        "sample_std": float(v.std(ddof=1)) if v.size > 1 else None,
        "p95": float(np.percentile(v, 95)),
    }


def save_json(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2), encoding="utf-8")


# ---------------------------------------------------------------- stages
def validate(runner, train, train_by_id):
    valid = pd.read_csv(SPLITS / "validation.csv")
    runner.load()
    rows, frozen = [], {"model": MODEL_ID, "seed": SEED, "setups": {}}

    def run(setup, name, instruction_key, demos):
        preds = []
        for text in valid.text:
            _, _, labels = timed_call(
                runner, [text], INSTRUCTIONS[instruction_key], demos, train_by_id
            )
            preds.append(labels[0])
        result = score(valid, preds)
        rows.append({
            "setup": setup, "candidate": name, "invalid": preds.count(None),
            "macro_f1": result["overall"]["macro_f1"],
            "en_macro_f1": result["en"]["macro_f1"],
            "ms_macro_f1": result["ms"]["macro_f1"],
        })
        print(rows[-1])
        best = frozen["setups"].get(setup)
        # Strictly better only, so ties keep the simpler (earlier) candidate
        if best is None or result["overall"]["macro_f1"] > best["validation_macro_f1"]:
            frozen["setups"][setup] = {
                "candidate": name, "instruction_key": instruction_key,
                "instruction": INSTRUCTIONS[instruction_key], "demo_ids": demos,
                "validation_macro_f1": result["overall"]["macro_f1"],
            }

    for key in INSTRUCTIONS:
        run("zero_shot", f"zero_{key}", key, [])
    best_key = frozen["setups"]["zero_shot"]["instruction_key"]
    for per_cell in (1, 2):
        run("few_shot", f"few_{per_cell * 4}_{best_key}", best_key, pick_demos(train, per_cell))

    pd.DataFrame(rows).to_csv(OUT / "validation_candidates.csv", index=False)
    save_json("frozen_config.json", frozen)
    print(f"Frozen. Check {OUT}/frozen_config.json, then run the test stage.")


def test(runner, train, train_by_id, args):
    config_path = OUT / "frozen_config.json"
    if not config_path.exists():
        sys.exit("Run the validate stage first.")
    frozen = json.loads(config_path.read_text(encoding="utf-8"))

    digest = hashlib.sha256((SPLITS / "test.csv").read_bytes()).hexdigest()
    if digest != TEST_SHA256:
        sys.exit(f"test.csv differs from the team's file (sha256 {digest}).")
    frame = pd.read_csv(SPLITS / "test.csv")
    process = psutil.Process()

    # Load timing: first observed load, then repeated loads
    rss_before = process.memory_info().rss
    load_ms = []
    for i in range(args.load_repeats + 1):
        start = time.perf_counter_ns()
        runner.load()
        runner.sync()
        load_ms.append((time.perf_counter_ns() - start) / 1e6)
        if i < args.load_repeats:
            runner.unload()
    rss_after = process.memory_info().rss
    torch = runner.torch

    raw_times, summary = [], {}
    for setup, cfg in frozen["setups"].items():
        print(f"Testing {setup} ({cfg['candidate']})")
        inst, demos = cfg["instruction"], cfg["demo_ids"]
        texts = frame.text.tolist()
        for text in texts[:5]:  # warm-up
            timed_call(runner, [text], inst, demos, train_by_id)
        torch.cuda.reset_peak_memory_stats()

        # Individual latency; round 1 supplies the scored predictions
        preds, outputs, singles = [], [], []
        for round_no in range(1, args.rounds + 1):
            for review_id, language, text in zip(frame.review_id, frame.language, texts):
                ms, raw, labels = timed_call(runner, [text], inst, demos, train_by_id)
                if round_no == 1:
                    preds.append(labels[0])
                    outputs.append(raw[0])
                singles.append((language, ms))
                raw_times.append((setup, "single", round_no, review_id, language, 1, ms))
            print(f"  single round {round_no}/{args.rounds} done")
        peak_single = torch.cuda.max_memory_allocated()

        # Throughput: each observation is the whole 200-review set
        torch.cuda.reset_peak_memory_stats()
        size = args.batch_size
        timed_call(runner, texts[:size], inst, demos, train_by_id)  # warm-up
        full_ms, mismatches = [], 0
        for round_no in range(1, args.batch_rounds + 1):
            total, batch_preds = 0.0, []
            for i in range(0, len(texts), size):
                ms, _, labels = timed_call(runner, texts[i:i + size], inst, demos, train_by_id)
                total += ms
                batch_preds += labels
                raw_times.append((setup, "batch", round_no, "", "all", len(labels), ms))
            full_ms.append(total)
            if round_no == 1:
                mismatches = sum(a != b for a, b in zip(preds, batch_preds))
            print(f"  batch round {round_no}/{args.batch_rounds} done")

        # Prediction export in the baseline's column layout
        export = frame[["review_id", "text", "language"]].copy()
        export["actual_label"] = frame.label
        export["predicted_label"] = pd.array(preds, dtype="Int64")
        export["correct_prediction"] = [p == a for p, a in zip(preds, frame.label)]
        export["probability_negative"] = ""
        export["probability_positive"] = ""
        export.to_csv(OUT / f"{setup}_predictions.csv", index=False)

        errors = export.assign(raw_output=outputs)
        errors[~errors.correct_prediction].to_csv(OUT / f"{setup}_errors.csv", index=False)

        metrics = score(frame, preds)
        save_json(f"{setup}_metrics.json", metrics)
        prompt_tokens = [
            len(runner.tokenizer.apply_chat_template(
                build_messages(t, inst, demos, train_by_id),
                tokenize=True, add_generation_prompt=True, return_dict=True,
            )["input_ids"])
            for t in texts
        ]
        summary[setup] = {
            "candidate": cfg["candidate"],
            "valid_predictions": len(preds) - preds.count(None),
            "invalid_predictions": preds.count(None),
            "metrics": {g: {k: m[k] for k in (
                "accuracy", "macro_precision", "macro_recall", "macro_f1")}
                for g, m in metrics.items()},
            "latency_ms": {
                "overall": stats([ms for _, ms in singles]),
                "en": stats([ms for lang, ms in singles if lang == "en"]),
                "ms": stats([ms for lang, ms in singles if lang == "ms"]),
            },
            "full_200_review_ms": stats(full_ms),
            "batch_size": size,
            "throughput_reviews_per_s": len(texts) * len(full_ms) / (sum(full_ms) / 1000),
            "batch_vs_single_mismatches": mismatches,
            "mean_prompt_tokens": float(np.mean(prompt_tokens)),
            "max_prompt_tokens": int(max(prompt_tokens)),
            "peak_vram_single_MiB": peak_single / 2**20,
            "peak_vram_batch_MiB": torch.cuda.max_memory_allocated() / 2**20,
        }

    pd.DataFrame(raw_times, columns=[
        "setup", "mode", "round", "review_id", "language", "batch_size", "ms",
    ]).to_csv(OUT / "llm_benchmark_runs.csv", index=False)

    from huggingface_hub import snapshot_download
    snapshot = Path(snapshot_download(MODEL_ID, local_files_only=True))
    save_json("llm_summary.json", {
        "model": MODEL_ID,
        "model_revision": snapshot.name,
        "parameters": int(sum(p.numel() for p in runner.model.parameters())),
        "model_files_bytes": sum(f.stat().st_size for f in snapshot.rglob("*") if f.is_file()),
        "precision": "float16",
        "training_time": "not applicable (no training; prompting only)",
        "load_ms": {"first_observed": load_ms[0], "repeated": stats(load_ms[1:]),
                    "note": "includes GPU transfer; filesystem cache not reset"},
        "process_rss_MiB": {"before_load": rss_before / 2**20, "after_load": rss_after / 2**20,
                            "note": "point readings, not sampled peaks"},
        "timing_boundary": "prompt building, tokenising, GPU transfer, generation, parsing",
        "warmup": "5 single calls and 1 batch per setup",
        "environment": {
            "run_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "os": platform.platform(), "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "cpu": platform.processor(), "logical_processors": psutil.cpu_count(),
            "ram_bytes": psutil.virtual_memory().total,
            "gpu": torch.cuda.get_device_name(0),
            "vram_bytes": torch.cuda.get_device_properties(0).total_memory,
            "cpu_threads": torch.get_num_threads(),
        },
        "setups": summary,
    })
    print(f"Done. Results are in {OUT}/")


def main(runner=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["validate", "test"])
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--batch-rounds", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--load-repeats", type=int, default=5)
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    train = pd.read_csv(SPLITS / "train.csv")
    train_by_id = train.set_index("review_id")
    runner = runner or Runner()
    if args.stage == "validate":
        validate(runner, train, train_by_id)
    else:
        test(runner, train, train_by_id, args)


if __name__ == "__main__":
    main()
