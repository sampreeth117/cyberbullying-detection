# Detection & Classification of Cyberbullying Words

A machine learning web application built with **Python**, **Scikit-Learn**, **Support Vector Classifier (SVC)**, and **Streamlit** that detects cyberbullying text and classifies it across **6 distinct categories**.

## Categories
1. `not_cyberbullying`
2. `gender`
3. `religion`
4. `age`
5. `ethnicity`
6. `other_cyberbullying`

## Features
- **NLP Preprocessing Pipeline:** Normalizes text, strips URLs/`@mentions`, removes punctuation, and filters stopwords while preserving negations.
- **Multi-Model Benchmarking:** Trains and compares **SVC (Linear)**, **Logistic Regression**, **Multinomial Naive Bayes**, **Random Forest**, and **Decision Tree** on accuracy, weighted F1-score, and false positive rate (FPR).
- **Streamlit Web App:**
  - **Single Text Classifier:** Real-time 6-class prediction, confidence scores, and top TF-IDF contributing terms.
  - **Batch CSV Analysis:** Upload a CSV and download annotated predictions.
  - **Model Benchmarks Dashboard:** Accuracy vs. FPR comparison and SVC confusion matrix.

## Quick Start

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train & benchmark models (uses data/cyberbullying_tweets.csv if present, else generates starter dataset)
python -m src.train

# 4. Run tests
pytest

# 5. Launch the Streamlit web app
streamlit run app.py
```

## Using Your Own / Kaggle Dataset
Place a CSV file at `data/cyberbullying_tweets.csv` with `text` and `label` columns (or Kaggle's `tweet_text` and `cyberbullying_type` columns), then run:

```powershell
python -m src.train --dataset data/cyberbullying_tweets.csv
```
