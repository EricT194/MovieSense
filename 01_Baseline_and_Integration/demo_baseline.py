"""Run the packaged baseline from a terminal without a web interface."""

import argparse
import json

from src.baseline_predict import predict_sentiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", nargs="*", help="Optional raw English or Malay reviews.")
    reviews = parser.parse_args().review or [
        "The acting was wonderful, and I loved the ending.",
        "Saya tidak suka filem ini. Lakonannya buruk dan ceritanya membosankan.",
    ]
    for review in reviews:
        result = predict_sentiment(review)
        print(json.dumps({"review": review, **result}, ensure_ascii=False))


if __name__ == "__main__":
    main()
