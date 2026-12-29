
import sys
import time
from pathlib import Path

import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# =====================================================
# GITHUB REPOSITORY PATHS
# =====================================================

REPO_ROOT = Path(__file__).resolve().parent.parent

BASELINE_DIR = REPO_ROOT / "01_Baseline_and_Integration"
TRANSFORMER_DIR = REPO_ROOT / "02_Transformer"
LLM_DIR = REPO_ROOT / "03_LLM"
APP_DIR = REPO_ROOT / "04_Application"

sys.path[:0] = [
    str(TRANSFORMER_DIR / "src"),
    str(BASELINE_DIR),
    str(LLM_DIR),
]

from preprocessing import clean_text
from common import encode, collate, predict, LABELS, DEVICE
from src.baseline_predict import predict_sentiment


# =====================================================
# MODEL CONFIGURATION
# =====================================================

TRANSFORMER_PATH = (
    TRANSFORMER_DIR / "models" / "xlmr-headtail256"
)


# =====================================================
# TRANSFORMER LOADING
# =====================================================

@st.cache_resource
def load_transformer():

    tokenizer = AutoTokenizer.from_pretrained(
        TRANSFORMER_PATH,
        local_files_only=True
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        TRANSFORMER_PATH,
        local_files_only=True
    )

    model.to(DEVICE)
    model.eval()

    return tokenizer, model


# =====================================================
# BASELINE ADAPTER
# =====================================================

def predict_baseline(text):

    result = predict_sentiment(text)

    probabilities = {
        "Positive": result["probability_positive"],
        "Negative": result["probability_negative"]
    }

    return {
        "model": "TF-IDF + Logistic Regression",
        "sentiment": result["sentiment"],
        "confidence": max(probabilities.values()),
        "probabilities": probabilities,
        "latency_ms": result["latency_ms"]
    }


# =====================================================
# TRANSFORMER ADAPTER
# =====================================================

def predict_transformer(text):

    tokenizer, model = load_transformer()

    cleaned_text = clean_text(text)

    start = time.perf_counter()

    encoded = encode(
        tokenizer,
        [cleaned_text],
        max_length=256,
        truncation="head_tail"
    )

    probabilities = predict(
        model,
        tokenizer,
        encoded,
        batch_size=1
    )

    positive = float(probabilities[0])
    negative = 1.0 - positive

    sentiment = (
        LABELS[1] if positive >= 0.5 else LABELS[0]
    )

    latency = (time.perf_counter() - start) * 1000

    return {
        "model": "Fine-tuned XLM-R",
        "sentiment": sentiment,
        "confidence": max(positive, negative),
        "probabilities": {
            "Positive": positive,
            "Negative": negative
        },
        "latency_ms": latency
    }


# =====================================================
# QWEN ADAPTER — original handover module
# =====================================================
@st.cache_resource
def load_llm_predictor():
    from llm_predict import predict_sentiment as original_predict, load_model
    load_model()
    return original_predict

def predict_llm(text):
    import torch

    if not torch.cuda.is_available():
        st.warning(
            "GPU unavailable. Qwen3 requires additional "
            "computational resources. Please use the "
            "Baseline or XLM-RoBERTa model."
        )
        st.stop()

    predictor = load_llm_predictor()
    start = time.perf_counter()
    sentiment = predictor(text, setup="zero_shot")
    latency = (time.perf_counter() - start) * 1000
    return {
        "model": "Qwen3-4B-Instruct (Zero-shot)",
        "sentiment": sentiment,
        "confidence": None,
        "probabilities": None,
        "latency_ms": latency
    }

# =====================================================
# MODEL ROUTER
# =====================================================

def analyze_sentiment(text, model_name):

    if model_name == "baseline":
        return predict_baseline(text)

    elif model_name == "transformer":
        return predict_transformer(text)

    elif model_name == "llm":
        return predict_llm(text)

    raise ValueError("Unsupported model.")


# =====================================================
# STREAMLIT INTERFACE
# =====================================================

st.set_page_config(
    page_title="MovieSense",
    page_icon="🎬",
    layout="centered"
)

st.title("🎬 MovieSense")

st.caption(
    "English and Malay movie review sentiment analysis"
)

st.divider()

page = st.sidebar.radio(
    "Navigation", ["Sentiment Analysis", "Model Evaluation"]
)

if page == "Sentiment Analysis":

    review = st.text_area(
        "Movie Review",
        placeholder="Enter an English or Malay movie review...",
        height=180
    )

    selected_model = st.selectbox(
        "Select Model",
        [
            "TF-IDF + Logistic Regression",
            "Fine-tuned XLM-R",
            "Qwen3-4B-Instruct (Zero-shot)"
        ]
    )

    model_mapping = {
        "TF-IDF + Logistic Regression": "baseline",
        "Fine-tuned XLM-R": "transformer",
        "Qwen3-4B-Instruct (Zero-shot)": "llm"
    }

    if st.button("Analyze Sentiment", type="primary"):

        if not review.strip():

            st.warning("Please enter a movie review.")

        else:

            with st.spinner("Analyzing sentiment..."):

                result = analyze_sentiment(
                    review,
                    model_mapping[selected_model]
                )

            st.divider()

            st.subheader("Analysis Result")

            if result["sentiment"] == "Positive":
                st.success("Positive Sentiment")
            elif result["sentiment"] == "Negative":
                st.error("Negative Sentiment")
            else:
                st.warning("The model did not return a recognized sentiment.")

            col1, col2 = st.columns(2)

            col1.metric(
                "Prediction Score",
                f"{result['confidence'] * 100:.2f}%" if result["confidence"] is not None else "N/A"
            )

            col2.metric(
                "Inference Latency",
                f"{result['latency_ms']:.2f} ms"
            )

            if result["probabilities"] is not None:
                st.subheader("Sentiment Scores")
                st.write("Positive")
                st.progress(result["probabilities"]["Positive"])
                st.write("Negative")
                st.progress(result["probabilities"]["Negative"])
            else:
                st.caption("Qwen returns a sentiment label only; no probability scores.")

            st.caption(f"Model used: {result['model']}")

elif page == "Model Evaluation":
    import json
    import pandas as pd
    from pathlib import Path

    st.subheader("Model Evaluation")
    st.caption("Held-out test set: 200 English and Malay reviews.")

    evaluation_dir = APP_DIR / "moviesense_evaluation"

    baseline = pd.read_csv(
        evaluation_dir / "baseline_metrics.csv"
    )

    with open(
        evaluation_dir / "transformer_metrics.json",
        "r"
    ) as f:
        transformer = json.load(f)

    evaluation_group = st.selectbox(
        "Evaluation group",
        {
            "Overall": "overall",
            "English": "en",
            "Malay": "ms"
        }
    )

    group_key = {
        "Overall": "overall",
        "English": "en",
        "Malay": "ms"
    }[evaluation_group]

    baseline_overall = baseline.loc[
        baseline["group"] == group_key
    ].iloc[0]

    transformer_overall = transformer["test"][group_key]

    st.caption(
        f"Reviews evaluated: {int(baseline_overall['reviews'])}"
    )

    comparison = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Macro Precision",
            "Macro Recall",
            "Macro F1"
        ],
        "TF-IDF + Logistic Regression": [
            baseline_overall["accuracy"],
            baseline_overall["macro_precision"],
            baseline_overall["macro_recall"],
            baseline_overall["macro_f1"]
        ],
        "Fine-tuned XLM-R": [
            transformer_overall["accuracy"],
            transformer_overall["macro_precision"],
            transformer_overall["macro_recall"],
            transformer_overall["macro_f1"]
        ]
    })

    llm_metrics = pd.read_csv(evaluation_dir / "llm_metrics.csv")
    llm_overall = llm_metrics.loc[
        (llm_metrics["setup"] == "zero_shot") & (llm_metrics["group"] == group_key)
    ].iloc[0]
    llm_name = "Qwen3-4B-Instruct (Zero-shot)"
    comparison[llm_name] = [llm_overall[k] for k in
        ["accuracy", "macro_precision", "macro_recall", "macro_f1"]]

    st.dataframe(
        comparison,
        hide_index=True,
        width="stretch",
        column_config={
            "TF-IDF + Logistic Regression": st.column_config.NumberColumn(
                format="%.4f"
            ),
            "Fine-tuned XLM-R": st.column_config.NumberColumn(
                format="%.4f"
            )
        }
    )

    # Include Qwen in the existing chart.
    accuracy_chart = None
    st.subheader("Accuracy Comparison")

    accuracy_chart = pd.DataFrame(
        {
            "Accuracy (%)": [
                baseline_overall["accuracy"] * 100,
                transformer_overall["accuracy"] * 100
            ]
        },
        index=[
            "TF-IDF + Logistic Regression",
            "Fine-tuned XLM-R"
        ]
    )

    accuracy_chart.loc[llm_name, "Accuracy (%)"] = llm_overall["accuracy"] * 100

    st.bar_chart(
        accuracy_chart,
        horizontal=True
    )

    st.subheader("Confusion Matrices")

    st.caption("Rows: actual sentiment | Columns: predicted sentiment")

    baseline_matrix = pd.DataFrame(
        [
            [
                baseline_overall["true_negative"],
                baseline_overall["false_positive"]
            ],
            [
                baseline_overall["false_negative"],
                baseline_overall["true_positive"]
            ]
        ],
        index=["Actual Negative", "Actual Positive"],
        columns=["Predicted Negative", "Predicted Positive"]
    )

    transformer_matrix = pd.DataFrame(
        transformer_overall["confusion_matrix"],
        index=["Actual Negative", "Actual Positive"],
        columns=["Predicted Negative", "Predicted Positive"]
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Baseline**")
        st.dataframe(baseline_matrix)

    with col2:
        st.markdown("**Fine-tuned XLM-R**")
        st.dataframe(transformer_matrix)

    import json as _json
    with col3:
        st.markdown("**Qwen (Zero-shot)**")
        st.dataframe(pd.DataFrame(
            _json.loads(llm_overall["confusion_matrix"]),
            index=["Actual Negative", "Actual Positive"],
            columns=["Predicted Negative", "Predicted Positive"]))

    st.caption(
        "Source: Original held-out evaluation results "
        "provided by Epan, Arif and Vino (zero-shot)."
    )
