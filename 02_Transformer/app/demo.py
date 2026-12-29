"""Local web demo for the selected Transformer: type a review, get Positive or Negative.

    python app/demo.py            then open http://127.0.0.1:7860

Runs only on this computer. Uses the standard library for the web server.
"""

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import DEVICE, MODELS, encode, predict
from src.preprocessing import clean_text

RUN_NAME = "xlmr-headtail256"
MAX_LENGTH = 256
PORT = 7860
LOCK = threading.Lock()  # one prediction on the GPU at a time

PAGE = (Path(__file__).with_name("index.html")).read_bytes()


def load():
    folder = MODELS / RUN_NAME
    if not folder.is_dir():
        raise SystemExit(f"Model not found at {folder}. Extract the model zip first.")
    return (AutoTokenizer.from_pretrained(folder),
            AutoModelForSequenceClassification.from_pretrained(folder).to(DEVICE).eval())


def classify(tokenizer, model, text):
    started = time.perf_counter()
    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError("Type a review first.")
    tokens = len(tokenizer(cleaned, verbose=False)["input_ids"])
    encoded = encode(tokenizer, [cleaned], MAX_LENGTH, "head_tail")
    positive = predict(model, tokenizer, encoded, 1)[0]
    return {"label": "Positive" if positive >= 0.5 else "Negative", "positive": positive,
            "milliseconds": (time.perf_counter() - started) * 1000,
            "tokens": tokens, "truncated": tokens > MAX_LENGTH, "device": DEVICE}


class Handler(BaseHTTPRequestHandler):
    def send(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        if self.path == "/":
            self.send(200, "text/html; charset=utf-8", PAGE)
        else:
            self.send(404, "text/plain", b"Not found")

    def do_POST(self):
        # Requiring JSON stops other websites from posting here without a preflight check.
        if self.path != "/predict" or self.headers.get("Content-Type") != "application/json":
            self.send(404, "text/plain", b"Not found")
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 100_000:
                raise ValueError("The review is too long.")
            text = json.loads(self.rfile.read(length))["text"]
            with LOCK:
                status, result = 200, classify(*self.server.parts, text)
        except (ValueError, KeyError, TypeError) as error:
            status, result = 400, {"error": str(error)}
        self.send(status, "application/json", json.dumps(result).encode())


def main():
    parts = load()
    classify(*parts, "warm up")
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    server.parts = parts
    print(f"Demo ready at http://127.0.0.1:{PORT} on {DEVICE}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
