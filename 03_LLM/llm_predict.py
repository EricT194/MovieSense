"""Reusable LLM sentiment prediction.

    from llm_predict import predict_sentiment
    predict_sentiment("Filem ini sangat bagus!")          # 'Positive', 'Negative' or None
    predict_sentiment("Boring.", setup="few_shot")
"""
import json
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_ID = json.loads((HERE / "model_config.json").read_text(encoding="utf-8"))["model"]
PROMPTS = json.loads((HERE / "prompts.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_model():
    """Load once and reuse. A GPU is strongly recommended."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device).eval()
    return tokenizer, model


def build_messages(text, setup="zero_shot"):
    cfg = PROMPTS[setup]
    messages = [{"role": "system", "content": cfg["instruction"]}]
    for ex in cfg["examples"]:
        messages.append({"role": "user", "content": f"Review: {ex['text']}"})
        messages.append({"role": "assistant", "content": ex["label"]})
    messages.append({"role": "user", "content": f"Review: {text}"})
    return messages


def parse(output):
    word = output.strip().lower().lstrip("*\"'` ")
    if word.startswith(("positive", "positif")):
        return "Positive"
    if word.startswith(("negative", "negatif")):
        return "Negative"
    return None


def predict_sentiment(text, setup="zero_shot"):
    import torch

    tokenizer, model = load_model()
    prompt = tokenizer.apply_chat_template(
        build_messages(text, setup), tokenize=False, add_generation_prompt=True
    )
    batch = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.inference_mode():
        out = model.generate(**batch, max_new_tokens=3, do_sample=False)
    return parse(tokenizer.decode(out[0, batch["input_ids"].shape[1]:], skip_special_tokens=True))


if __name__ == "__main__":
    print(predict_sentiment(input("Review: ")))
