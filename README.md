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

## 3. Technologies

The project uses the following technologies and tools:

- **Python** – Main programming language.
- **Scikit-learn** – TF-IDF feature extraction and Logistic Regression.
- **Hugging Face Transformers** – Pre-trained transformer and language models.
- **PyTorch** – Transformer and LLM model execution.
- **Streamlit** – Interactive web application.
- **Pandas and NumPy** – Data processing and analysis.
- **Joblib** – Saving and loading the baseline model pipeline.
- **Google Colab** – Model execution, testing and deployment environment.
- **ngrok** – Public access to the Streamlit application during deployment.

## 4. Application Features

The MovieSense application provides:

- English and Malay movie review input.
- Individual model selection.
- Positive and Negative sentiment prediction.
- Prediction score where available.
- Inference latency display.
- Model evaluation and comparison dashboard.

The application displays predictions from one selected model at a time. Qwen returns a sentiment label without a prediction probability, so its prediction score is displayed as N/A.

## 5. Repository Structure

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
```

- `01_Baseline_and_Integration/` – Baseline model, preprocessing, trained pipeline and evaluation results.
- `02_Transformer/` – Transformer training code, datasets, model evaluation and results.
- `03_LLM/` – LLM prompting, prediction, evaluation and computational benchmarks.
- `04_Application/` – Integrated Streamlit application and evaluation data.

## 6. Experimental Results

The project evaluates the three approaches using a common test set of 200 reviews, consisting of 100 English and 100 Malay reviews.

### Overall and Language-Specific Accuracy

| Model | Overall Accuracy | English Accuracy | Malay Accuracy |
|---|---:|---:|---:|
| TF-IDF + Logistic Regression | 80.0% | 87.0% | 73.0% |
| XLM-RoBERTa | 89.0% | 88.0% | 90.0% |
| Qwen3-4B (Zero-shot) | 94.5% | 97.0% | 92.0% |

Qwen3-4B achieved the highest reported accuracy, followed by XLM-RoBERTa and TF-IDF + Logistic Regression.

The results demonstrate differences in predictive performance across the three approaches. Detailed evaluation metrics, confusion matrices and computational benchmarks are available in their respective component directories.

These results are specific to the project's test dataset and evaluation setup.

## 7. Installation and Dependencies

### 7.1 Clone the Repository

```bash
git clone https://github.com/EricT194/MovieSense.git
cd MovieSense
```

### 7.2 Install Dependencies

The project provides component-level requirements files.

For the integrated application, install the core dependencies:

```bash
python -m pip install streamlit==1.69.0
python -m pip install scikit-learn==1.7.2 joblib==1.6.0
```

The transformer and LLM implementations also require PyTorch and Hugging Face Transformers.

The LLM requirements are specified in:

```text
03_LLM/requirements.txt
```

Use a PyTorch installation compatible with the available hardware and CUDA environment when GPU acceleration is required.

**Environment note:** The baseline and transformer requirements files document a Windows 11 environment with CPython 3.14.6. The integrated application was also tested in Google Colab using Python 3.13.18. Package versions may need adjustment for different environments.

## 8. Model Setup

### 8.1 TF-IDF + Logistic Regression

The trained baseline pipeline is included in the repository:

```text
01_Baseline_and_Integration/models/baseline_pipeline.joblib
```

The baseline model can be loaded directly without downloading another checkpoint.

### 8.2 XLM-RoBERTa

The trained XLM-RoBERTa checkpoint is excluded from GitHub because of its large file size.

Obtain the original model archive:

```text
ARIF_Transformer_model.zip
```

Extract its checkpoint files into:

```text
02_Transformer/models/xlmr-headtail256/
```

The required files are:

```text
xlmr-headtail256/
├── config.json
├── model.safetensors
├── run.json
├── tokenizer.json
└── tokenizer_config.json
```

The model weights are approximately 1.05 GB.

The original checkpoint was successfully restored and tested from a fresh GitHub clone without retraining.

### 8.3 Qwen3-4B-Instruct

The LLM implementation uses the Hugging Face model:

```text
Qwen/Qwen3-4B-Instruct-2507
```

The prediction implementation is available in:

```text
03_LLM/llm_predict.py
```

The integrated application uses zero-shot prompting. The model is obtained through Hugging Face and requires sufficient computational resources.

A GPU is recommended for inference. The model was successfully tested using an NVIDIA Tesla T4 in Google Colab.

## 9. Running the Application

From the repository root, run:

```bash
python -m streamlit run 04_Application/moviesense_app.py
```

The default local application address is:

```text
http://localhost:8501
```

Once the application starts:

1. Enter an English or Malay movie review.
2. Select one of the three sentiment analysis models.
3. Click the prediction button.
4. View the predicted sentiment, prediction score where available, and inference latency.

## 10. Application Verification

The application was tested using a fresh clone of the GitHub repository, with the original XLM-RoBERTa checkpoint restored separately.

### Integrated Inference Tests

| Model | Test Prediction | Prediction Score | Inference Latency | Exceptions |
|---|---|---:|---:|---:|
| TF-IDF + Logistic Regression | Negative | 82.73% | 1.50 ms | 0 |
| XLM-RoBERTa | Positive | 97.64% | 326.83 ms | 0 |
| Qwen3-4B | Positive | N/A | 1484.30 ms | 0 |

### Verification Summary

| Verification | Result |
|---|---|
| Fresh GitHub clone | Passed |
| Baseline standalone inference | Passed |
| XLM-RoBERTa checkpoint restoration | Passed |
| XLM-RoBERTa standalone inference | Passed |
| Streamlit server startup | Passed |
| Application interface rendering | Passed |
| Integrated Baseline inference | Passed |
| Integrated XLM-RoBERTa inference | Passed |
| Integrated Qwen3-4B inference | Passed |

The integrated Qwen test was performed using an NVIDIA Tesla T4 GPU.

The prediction examples above are functional smoke tests, not formal accuracy or computational benchmark measurements. Inference latency may vary depending on hardware, initialization and execution conditions.

## 11. Application Deployment

The application was designed for deployment using:

- Google Colab
- Streamlit
- ngrok

When deployed through Google Colab and ngrok, the application can be accessed through a public URL.

The public URL is session-dependent. The application becomes unavailable when the Colab runtime disconnects or the ngrok tunnel stops.

## 12. Limitations

- The application supports binary sentiment classification only: Positive and Negative.
- The trained XLM-RoBERTa checkpoint is not included in GitHub and must be obtained separately.
- Qwen3-4B requires substantial computational resources and is more resource-intensive than the other models.
- Qwen does not provide a prediction probability in the current implementation.
- Model prediction performance may vary between English and Malay reviews.
- Inference latency depends on available hardware and execution conditions.
- Google Colab and ngrok deployment is session-dependent.
- A successful smoke test does not guarantee correct classification of every review.
- Dependency versions may require adjustment when setting up the project on a different operating system or Python environment.

## 13. Documentation and Project Files

Further implementation details, model configurations, evaluation results, training code and computational benchmarks are available in the respective component directories.

Refer to each component's documentation for more detailed information about its methodology and implementation.

## 14. Repository

GitHub: https://github.com/EricT194/MovieSense
