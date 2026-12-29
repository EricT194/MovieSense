# MovieSense: Bilingual Movie Review Sentiment Analysis

MovieSense is a Natural Language Processing (NLP) group project that investigates English and Malay movie review sentiment classification using three different approaches.

The project integrates the models into an interactive Streamlit application that allows users to enter a movie review and obtain a sentiment prediction.

## 1. Project Objectives

- Perform sentiment classification on English and Malay movie reviews.
- Compare traditional machine learning, transformer-based and large language model approaches.
- Evaluate predictive performance and computational efficiency.
- Integrate the models into an interactive web application.

## 2. Sentiment Analysis Models

| Model | Approach |
|-------|----------|
| TF-IDF + Logistic Regression | Traditional Machine Learning |
| XLM-RoBERTa | Fine-tuned Transformer |
| Qwen3-4B | Large Language Model and Prompting |

## 3. Application Features

- English and Malay movie review input.
- Individual model selection.
- Positive and Negative sentiment prediction.
- Confidence score where available.
- Inference latency display.
- Model evaluation and comparison dashboard.

## 4. Repository Structure

- `01_Baseline_and_Integration/` - Baseline model, preprocessing, results and visualisations.
- `02_Transformer/` - Transformer training, datasets, evaluation and benchmarks.
- `03_LLM/` - LLM prompting, prediction, evaluation and benchmarks.
- `04_Application/` - Integrated Streamlit application and evaluation data.

## 5. Technologies

- Python
- Scikit-learn
- Hugging Face Transformers
- PyTorch
- Streamlit
- Google Colab
- ngrok

## 6. Model Files

The large XLM-RoBERTa model checkpoint is not included in this repository due to its file size and must be obtained separately for transformer inference.

The trained baseline model pipeline is included.

## 7. Experimental Results

Individual model evaluation results and computational benchmarks are provided in their respective component directories.

## 8. Application Deployment

The application was designed for deployment using Google Colab, Streamlit and ngrok. The public URL is session-dependent.

## 9. Limitations

- Binary sentiment classification.
- Hardware requirements for large language model inference.
- Session-dependent deployment.
- External transformer model checkpoint requirements.

## 10. Documentation

Refer to the README files within each component directory for further implementation details.
