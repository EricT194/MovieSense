# Eric · Baseline integration handover

Keep the following project-relative layout in the app repository or bundle.

```text
models/baseline_pipeline.joblib
src/baseline_predict.py
src/preprocessing.py
requirements.txt
```

Install the [verified requirements](requirements.txt) in a CPython 3.14.6 environment with `python -m pip install -r requirements.txt`. The inference module uses Joblib and the approved Scikit-learn pipeline, plus the standard-library cleaner. Invoke it from the project root or make the project root importable if the app entry point lives elsewhere. Model resolution is relative to the module, so it works from other working directories.

```python
from src.baseline_predict import predict_sentiment

try:
    result = predict_sentiment("Saya suka lakonannya. Penutup filem ini sangat menyentuh hati!")
except (TypeError, ValueError) as exc:
    # Display a validation message near the review input.
    print(exc)
else:
    print(result["sentiment"], result["probability_positive"])
```

Give the function the raw string. The shared cleaner runs automatically, and the bilingual model takes no language selection. The first valid request loads the artifact; later requests in the same process use the cached pipeline. The return value is a plain dictionary.

| Field | Type | Meaning |
|---|---|---|
| `label` | int | 0 Negative or 1 Positive |
| `sentiment` | str | Negative or Positive |
| `probability_negative`, `probability_positive` | float | Uncalibrated class estimates in [0, 1] |
| `latency_ms` | float | Cleaner, scoring and probability conversion time in ms, excluding model load |

A non-string input raises `TypeError`. Empty, whitespace-only or markup-only input raises `ValueError` when the cleaned string is empty. Treat `latency_ms` as the time for that call under the current environment.

## Verified reference for the application

The [summary JSON](results/baseline_summary.json) reports 80.00% accuracy and 0.7995 Macro F1 overall, 87.00% and 0.8699 for English, and 73.00% and 0.7287 for Malay. These are results on the 200 approved held-out reviews. Keep the approved group split files unchanged. The app can use aggregated metrics and figures without bundling the dataset.

- [Metrics CSV](results/baseline_metrics.csv) and [classification report](results/baseline_classification_report.csv)
- [Test performance](figures/baseline_test_performance.png) and [validation-to-test comparison](figures/baseline_validation_test_comparison.png)
- Confusion matrices for [overall](figures/baseline_confusion_matrix_overall.png), [English](figures/baseline_confusion_matrix_english.png) and [Malay](figures/baseline_confusion_matrix_malay.png)
- [Feature associations](figures/baseline_feature_importance.png) and [benchmark summary](results/computational_benchmark.csv)

## Assignment and intended application

Build the Streamlit integration for the group's English–Malay movie-review sentiment comparison. The baseline can accept one raw review in either language. A model selector can later expose Arif's Transformer and Vino's LLM. Show the predicted sentiment, probability estimates only where supplied, and clearly labelled latency. Keep the existing held-out metrics in a separate results view so the live demo is distinct from scoring.

The bundled [example](demo_baseline.py) runs without Streamlit. Use Windows 11 with CPython 3.14.6 for the verified path. From the extracted directory run the following, using the new environment's Python executable.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe demo_baseline.py
```

For direct pipeline inspection, `joblib.load` the model from the package's `models/` folder and apply the shared cleaner before calling `predict`. For the app use `predict_sentiment` so the helper handles cleaning, lazy caching and the probability field mapping. The included requirements are for the baseline runtime. Streamlit, future adapters and Google Colab were not verified here.

Use the summary JSON and supplied figures for offline results. When the other models arrive, keep one adapter per model, with a consistent label and sentiment schema and optional probability fields. Report distinct timing boundaries for local inference and remote API round trips. Keep deployment credentials outside the repository and inject them through your deployment environment. Keep the approved splits unchanged if you consult them through the shared project. This package does not need those review files for inference.

For the presentation, demonstrate a new supportive English review, a critical Malay review and blank-input validation. Explain the common test split, then show the per-language metrics and a confusion matrix. Keep uncalibrated estimates and runtime scope visible. [Individual latency](figures/baseline_inference_latency.png) · [Latency by language](figures/baseline_inference_by_language.png) · [Shared split counts](results/split_summary.csv)

## Return to the group

- Streamlit source, run and deployment instructions, dependencies and provider configuration instructions without credentials.
- Baseline integration checks and any later Transformer or LLM adapters with the model or endpoint versions used.
- A short demo script or presentation walkthrough and the verified evaluation figures displayed in the app.
