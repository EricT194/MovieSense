"""Score the frozen, selected run on test.csv and export predictions, metrics and errors.

    python src/evaluate_test.py --run-name xlmr-head256
"""

import argparse
import csv
import json

from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import DEVICE, LABELS, MODELS, RESULTS, encode, load_split, predict
from src.evaluation import evaluate_predictions


def write_csv(path, rows, fieldnames):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--force", action="store_true", help="overwrite earlier test results")
    args = parser.parse_args()

    metrics_path = RESULTS / "test_metrics.json"
    if metrics_path.exists() and not args.force:
        raise SystemExit("Test results already exist. Choosing settings from test scores is not allowed.")

    folder = MODELS / args.run_name
    config = json.loads((folder / "run.json").read_text(encoding="utf-8"))["config"]
    tokenizer = AutoTokenizer.from_pretrained(folder)
    model = AutoModelForSequenceClassification.from_pretrained(folder).to(DEVICE)

    rows = load_split("test")
    encoded = encode(tokenizer, [r["text"] for r in rows], config["max_length"], config["truncation"])
    probabilities = predict(model, tokenizer, encoded, config["batch_size"])
    predictions = [{"review_id": r["review_id"], "language": r["language"], "label": int(r["label"]),
                    "predicted_label": int(p >= 0.5), "probability_positive": round(p, 6)}
                   for r, p in zip(rows, probabilities)]
    if len({p["review_id"] for p in predictions}) != len(rows):
        raise SystemExit("Review IDs are not unique, so predictions cannot be aligned.")

    scores = evaluate_predictions([p["label"] for p in predictions],
                                  [p["predicted_label"] for p in predictions],
                                  [p["language"] for p in predictions])
    RESULTS.mkdir(parents=True, exist_ok=True)
    write_csv(RESULTS / "test_predictions.csv", predictions, list(predictions[0]))
    metrics_path.write_text(json.dumps({"run_name": args.run_name, "test": scores}, indent=2),
                            encoding="utf-8")

    report = []
    for group, result in scores.items():
        for label in LABELS.values():
            report.append({"group": group, "class": label, **result["classification_report"][label]})
    write_csv(RESULTS / "classification_report.csv", report, list(report[0]))

    errors = [{**p, "text": r["text"]} for p, r in zip(predictions, rows)
              if p["label"] != p["predicted_label"]]
    write_csv(RESULTS / "errors.csv", errors, list(predictions[0]) + ["text"])

    for group, result in scores.items():
        print(f"{group}: accuracy={result['accuracy']:.4f} macro_f1={result['macro_f1']:.4f} "
              f"confusion={result['confusion_matrix']}")
    print(f"{len(errors)} errors written to {RESULTS / 'errors.csv'}")


if __name__ == "__main__":
    main()
