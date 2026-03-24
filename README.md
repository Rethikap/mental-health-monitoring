# 🧠 Mental Health Monitoring & Suicide Risk Detection

A deep learning web application that uses a fine-tuned **BERT model** to detect suicide risk in text. Built as a thesis project at **VIT Vellore**.

## Results

| Model | Accuracy | F1 Score |
|-------|----------|----------|
| **BERT (Fine-tuned)** | **98%** | **98%** |
| SVM | 92.54% | 92.50% |
| Logistic Regression | 92.19% | 92.11% |
| Naive Bayes | 89.98% | 90.33% |
| Gradient Boosting | 87.41% | 87.03% |
| Random Forest | 86.82% | 86.94% |
| Decision Tree | 81.48% | 81.62% |
| KNN | 51.41% | 11.01% |

## Features

- Fine-tuned BERT model trained on 259,394 samples
- Real-time suicide risk detection from text input
- Risk level classification: Critical / High / Moderate / Low
- Analysis history tracking
- Emergency helpline resources (India & International)
- SHAP explainability — shows which words influence the prediction

## Project Structure

```
├── data/                   # Datasets and generated charts
├── models/                 # Saved BERT model
├── notebooks/
│   ├── 01_data_preprocessing.ipynb
│   ├── 02_bert_model.ipynb
│   ├── 03_eda_visualizations.ipynb
│   ├── 04_ml_comparison.ipynb
│   └── 05_shap_explainability.ipynb
├── src/
│   └── app.py              # Streamlit web app
└── requirements.txt
```

## Tech Stack

- **Model:** BERT (bert-base-uncased) via HuggingFace Transformers
- **Framework:** PyTorch
- **Web App:** Streamlit
- **Explainability:** SHAP
- **Data Processing:** Pandas, Scikit-learn
- **Visualization:** Matplotlib, Seaborn, WordCloud

## Dataset

- Mental Health Corpus (Kaggle)
- Suicide and Depression Detection (Kaggle)
- Combined: 259,394 samples, balanced classes

## How to Run Locally

```bash
# 1. Clone the repo
git clone https://github.com/Rethikap/mental-health-monitoring.git
cd mental-health-monitoring

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
cd src
streamlit run app.py
```

## Author

**Rethika P** (23MDT0026)
Department of Mathematics, School of Advanced Sciences
VIT Vellore
Guide: Dr. Vallampati Ramachandra Prasad

## Disclaimer

This tool is for **research purposes only**. Always consult a qualified mental health professional for any mental health concerns.
