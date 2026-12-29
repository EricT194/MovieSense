"""Collect the figures that llm_summary.json should have held (no full retest).

Run from the project root:  python src/llm_extra.py
"""

import json
import platform
import sys
import time
from pathlib import Path

import pandas as pd
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm_eval as e


def main(runner=None):
    runner = runner or e.Runner()
    train_by_id = pd.read_csv(e.SPLITS / "train.csv").set_index("review_id")
    texts = pd.read_csv(e.SPLITS / "test.csv").text.tolist()
    frozen = json.loads((e.OUT / "frozen_config.json").read_text(encoding="utf-8"))
    out = {"note": "measured in a separate run after the timed test"}

    load_ms = []
    for i in range(6):
        start = time.perf_counter_ns()
        runner.load()
        runner.sync()
        load_ms.append((time.perf_counter_ns() - start) / 1e6)
        if i < 5:
            runner.unload()
    torch = runner.torch
    out["load_ms"] = {"first_observed": load_ms[0], "repeated": e.stats(load_ms[1:])}
    out["parameters"] = int(sum(p.numel() for p in runner.model.parameters()))
    out["model_weights_bytes_in_memory"] = int(
        sum(p.numel() * p.element_size() for p in runner.model.parameters()))
    out["process_rss_MiB"] = psutil.Process().memory_info().rss / 2**20
    out["environment"] = {
        "os": platform.platform(), "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "gpu": torch.cuda.get_device_name(0),
        "vram_bytes": torch.cuda.get_device_properties(0).total_memory,
        "logical_processors": psutil.cpu_count(),
        "ram_bytes": psutil.virtual_memory().total,
    }
    e.save_json("llm_extra.json", out)

    for setup, cfg in frozen["setups"].items():
        messages = [e.build_messages(t, cfg["instruction"], cfg["demo_ids"], train_by_id)
                    for t in texts]
        tokens = [len(runner.tokenizer.apply_chat_template(
            m, tokenize=True, add_generation_prompt=True, return_dict=True)["input_ids"])
            for m in messages]
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        for m in messages:
            runner.generate([m])
        out[setup] = {
            "mean_prompt_tokens": sum(tokens) / len(tokens),
            "max_prompt_tokens": max(tokens),
            "peak_vram_single_MiB": torch.cuda.max_memory_allocated() / 2**20,
        }
        e.save_json("llm_extra.json", out)
        print(setup, out[setup])
    print(f"Done. Saved {e.OUT}/llm_extra.json")


if __name__ == "__main__":
    main()
