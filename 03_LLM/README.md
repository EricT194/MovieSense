# LLM sentiment module (Qwen3-4B-Instruct-2507)

## Setup
No API key is needed: the model runs locally and downloads from Hugging Face on first use
(about 8 GB). Use a GPU (tested on a Colab T4, peak about 8.5 GB of GPU memory).

    pip install -r requirements.txt

## Integration
Keep `llm_predict.py`, `prompts.json` and `model_config.json` in the same folder.

    from llm_predict import predict_sentiment
    label = predict_sentiment(review_text, setup="zero_shot")  # or "few_shot"

It returns "Positive", "Negative", or None if the answer is unreadable.
Zero-shot is the suggested default: same overall score as few-shot and about 3x faster.

## Files
- llm_metrics.csv: scores per setup and language
- llm_predictions.csv: 400 rows (200 test reviews x 2 setups, see `setup`)
- llm_benchmark.csv: speed, memory and size
- model_comparison.csv: baseline vs LLM (Transformer results still to be added)

## Notes
Benchmarks used batch size 2 (8 ran out of memory). Load and memory figures come from a
separate run. The baseline ran on a CPU, so speed comparisons are indicative only.
The full evaluation code is in llm_eval.py and llm_extra.py.
