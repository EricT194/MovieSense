# How to run the Transformer part

## Install (Windows, PowerShell)

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
```

```powershell
.venv\Scripts\python -m pip install -r requirements-transformer.txt
```

## Use the shipped model

The selected model is `xlmr-headtail256` (test Macro F1 0.885). Extract both zips into the same
folder so that it sits at `models/xlmr-headtail256/`, then install as above. Use Python 3.12.
The saved results are in `results/transformer/`. To score the model again, which overwrites
those result files:

```powershell
.venv\Scripts\python src/evaluate_test.py --run-name xlmr-headtail256 --force
```

Long reviews need the same head-and-tail truncation used in training, so predict through
`encode` in `src/common.py` with `max_length=256` and `truncation="head_tail"`.

## Demo app

With the model in place, start the web demo and open http://127.0.0.1:7860. Loading takes a few
seconds. It runs only on your computer and also works without a GPU, more slowly. Press Ctrl+C to stop.

```powershell
.venv\Scripts\python app/demo.py
```

## Retraining from scratch

The steps below show how the results were produced. You do not need them to use the shipped model.
Retraining under an existing run name overwrites that model.

### 1. Try settings (train and validation only)

Each run needs a new `--run-name` and adds a row to `results/transformer/validation_selection.csv`.

```powershell
.venv\Scripts\python src/train.py --run-name xlmr-head256
```

```powershell
.venv\Scripts\python src/train.py --run-name xlmr-headtail256 --truncation head_tail
```

```powershell
.venv\Scripts\python src/train.py --run-name xlmr-head256-lr3e5 --learning-rate 3e-5
```

### 2. Pick the run with the highest validation overall Macro F1, then score test

Do this only after you stop changing settings. The selected run is `xlmr-headtail256`. `--force` overwrites the saved test results.

```powershell
.venv\Scripts\python src/evaluate_test.py --run-name xlmr-headtail256 --force
```

### 3. Benchmark the same run

```powershell
.venv\Scripts\python src/benchmark.py --run-name xlmr-headtail256 --training-repeats 5
```

Keep the laptop plugged in and close other GPU programs before timing.

## Outputs

| Path | Contents |
|---|---|
| `models/<run>/` | Checkpoint, tokenizer, label mapping and `run.json` (config, revision, history, environment) |
| `results/transformer/` | Validation table, test predictions, metrics, classification report, errors and benchmark |

Load a saved model with `AutoTokenizer.from_pretrained("models/<run>")` and
`AutoModelForSequenceClassification.from_pretrained("models/<run>")`. Labels: 0 Negative, 1 Positive.
