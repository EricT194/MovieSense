# MovieSense: Bilingual Movie Review Sentiment Analysis

MovieSense is a Natural Language Processing (NLP) group project that investigates sentiment classification of English and Malay movie reviews using traditional machine learning, transformer-based learning, and large language model approaches.

The project integrates three sentiment analysis models into an interactive Streamlit application, allowing users to enter a movie review, select a model, and obtain a sentiment prediction.

## 1. Project Objectives

- Classify English and Malay movie reviews into Positive or Negative sentiment.
- Compare traditional machine learning, fine-tuned transformer, and large language model approaches.
- Evaluate predictive performance and computational efficiency.
- Integrate the models into a single interactive web application.
- Demonstrate the relationship between model performance and computational requirements.

## 2. Sentiment Analysis Models

| Model | Approach | Implementation |
|---|---|---|
| TF-IDF + Logistic Regression | Traditional Machine Learning | Scikit-learn |
| XLM-RoBERTa | Supervised Transformer Fine-tuning | Hugging Face and PyTorch |
| Qwen3-4B-Instruct | Large Language Model Prompting | Hugging Face and PyTorch |

Each model operates independently. The application does not combine their predictions.

## 3. Repository Structure

```text
MovieSense/
├── 01_Baseline_and_Integration/
│   ├── models/
│   ├── src/
│   ├── results/
│   └── requirements.txt
├── 02_Transformer/
│   ├── Dataset/
│   ├── src/
│   ├── app/
│   ├── results/
│   └── requirements.txt
├── 03_LLM/
│   ├── llm_predict.py
│   ├── llm_eval.py
│   ├── prompts.json
│   ├── model_config.json
│   ├── results/
│   └── requirements.txt
├── 04_Application/
│   ├── moviesense_app.py
│   └── moviesense_evaluation/
└── README.md

## Latest Qwen Integration Verification

Qwen3-4B-Instruct was successfully tested through the integrated
Streamlit application using a fresh GitHub clone.

- GPU: NVIDIA Tesla T4
- Prediction: Positive
- Prediction score: N/A
- Inference latency: 1484.30 ms
- Application exceptions: 0

All three sentiment analysis models passed integrated inference
testing in the reconstructed application.

