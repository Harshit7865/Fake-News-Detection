# 📰 Fake News Detection System

A web app that uses Machine Learning (**TF-IDF + Logistic Regression**) to predict whether a piece of news text is likely **Real** or **Fake**, built with Python, Pandas, Scikit-learn and Streamlit.

> ⚠️ The model estimates from writing patterns. It does **not** verify facts. Always check important news with trusted sources.

## Features
- Paste news text and click **Predict**
- Shows Real/Fake with a confidence score (a model estimate, not a guarantee)
- Prediction history saved in a CSV file
- Analytics: total predictions and Real/Fake distribution
- Button to clear history
- Model performance (accuracy, precision, recall, F1) shown in the sidebar

## Tech stack
Python, Pandas, Scikit-learn, TF-IDF, Logistic Regression, Streamlit, Joblib, Matplotlib

## Project structure
```
fake-news-detection/
├── app.py              # Streamlit web app
├── train_model.py      # Load data, clean, train, evaluate, save model
├── utils.py            # Text cleaning function (shared by training and app)
├── requirements.txt
├── data/               # Put Fake.csv and True.csv here (history.csv is auto-created)
└── model/              # Saved model, vectorizer, metrics, confusion matrix
```

## Dataset
**Fake and Real News Dataset** (ISOT, University of Victoria) from Kaggle: `Fake.csv` (~23k articles) and `True.csv` (~21k articles).
Download: https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset
Real articles are mostly from Reuters; fake articles are from sites flagged by fact-checkers (PolitiFact, Wikipedia).

## How to run (Windows, PowerShell)
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```
If PowerShell blocks activation: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then try again.

## Results
Evaluated on a held-out 20% test set:

| Metric | Score |
|--------|-------|
| Accuracy | 97.61% |
| Precision | 97.23% |
| Recall | 98.40% |
| F1-score | 97.81% |

![Confusion Matrix](model/confusion_matrix.png)

These scores are on the same dataset the model was trained on. Performance on news from other countries, topics or years is expected to be lower (see Limitations).

## Limitations
- **Dataset bias:** mostly US political news from 2016-2017; the model may do poorly on other topics, regions, languages or years.
- **Source/style shortcut:** real articles come from one agency (Reuters), so the model can learn writing style instead of truth. We remove the "(Reuters)" tag to reduce this, but some bias remains.
- **No fact checking:** it cannot know whether a claim is actually true.
- **False positives** (real news marked Fake) and **false negatives** (fake news marked Real) will happen.
- High accuracy on this dataset does not mean high accuracy on real-world news.

## Screenshots
Add screenshots of the Predict tab and History tab in a `screenshots/` folder and link them here.
