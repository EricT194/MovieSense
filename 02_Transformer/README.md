# Arif · Multilingual Transformer handover

All group members use the same approved CSVs. Keep these files read-only. Use the split hashes in [the baseline summary](results/baseline_summary.json) to confirm that your copy matches.

| Split | Path | Rows | Rows per language–sentiment group | Use |
|---|---|---:|---:|---|
| Train | [train.csv](Dataset/splits/train.csv) | 920 | 230 | Fine-tuning |
| Validation | [validation.csv](Dataset/splits/validation.csv) | 196 | 49 | Checkpoint and hyperparameter selection |
| Test | [test.csv](Dataset/splits/test.csv) | 200 | 50 | Final scoring of the selected model |

The columns are `review_id`, `original_text`, `text`, `language`, `label`, `source`, and `original_split`. Feed the shared cleaned `text` to the tokenizer. Labels are integer 0 for Negative and 1 for Positive. Language codes are `en` and `ms`. Keep `review_id` for alignment and `language` for group scoring. English train and validation come from the source IMDb training partition. English test comes from the source test partition. Malay has a blank `original_split` because the source had none.

Choose settings on validation before evaluating test. Export one predicted label per review ID. Join predictions to the exact test IDs, check that the join is one-to-one and complete, then call the [shared evaluator](src/evaluation.py) from the project root.

```python
from src.evaluation import evaluate_predictions

# records contains the approved test labels/languages joined to your predictions by review_id.
scores = evaluate_predictions(
    [int(row["label"]) for row in records],
    [int(row["predicted_label"]) for row in records],
    [row["language"] for row in records],
)
print(scores["overall"]["macro_f1"])
```

Report overall, English and Malay accuracy, macro precision, macro recall, macro F1, and confusion counts. Macro scores weight classes equally. Matrix rows are actual labels, columns predicted labels, and both use `[0, 1]`. Use the [benchmark protocol](results/benchmark_protocol.md) to record hardware, device, tokenisation, timing boundaries and batch size. Keep Transformer dependencies in your own environment so the baseline's verified environment stays reproducible.

## Assignment and recommended approach

The project compares English and Bahasa Melayu movie-review sentiment classifiers on identical data. Your contribution is a multilingual Transformer baseline comparison. Start with a multilingual encoder such as XLM-RoBERTa base and a two-label sequence classification head. Use a dev setup you can reproduce, and record the exact checkpoint and revision, tokenizer, maximum sequence length, truncation and padding, seed, training settings and model-selection criterion. Review truncation on training and validation because English reviews are generally much longer than Malay translations.

Fine-tune using only train. Select checkpoints and hyperparameters using validation, preferably by overall Macro F1, and report language-specific results. Freeze the setup before scoring the 200 test reviews. Keep all split CSVs unchanged and preserve review ID alignment. Report per-class precision, recall, F1 and support, alongside the shared overall and per-language metrics and confusion counts described above. [Dataset preparation and scope](docs/dataset_preparation.md) · [Split counts](results/split_summary.csv) · [Pool counts](results/experimental_dataset_summary.csv) · [Baseline test metrics](results/baseline_metrics.csv)

## Environment and benchmarking

The included requirements pin the shared evaluation runtime verified on Windows 11 with CPython 3.14.6. Install with `python -m pip install -r requirements.txt` in an isolated environment. Record your own compatible Python, Transformer framework and accelerator stack separately. Transformer setup and Google Colab execution were not verified for this package. Use the same 200 test texts for timing, and record device, synchronization, tokenisation boundaries, warm-up, single-call latency, batch size, throughput and any unavailable measurements according to the shared protocol.

## Return to the group

- Final checkpoint or reproducible artifact reference, tokenizer files, label mapping and loading instructions.
- Executable training and evaluation code, dependency versions, seed and selected configuration.
- Validation selection table, held-out prediction CSV with review IDs, metrics and classification report, confusion matrices and a brief error analysis.
- Benchmark trace and environment, including training, loading and inference measurements where available, and a short report contribution.
