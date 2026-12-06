# train_model.py
# Ye script: dataset load -> clean -> train -> evaluate -> model save, sab karti hai.
# Run karne ka tarika:  python train_model.py

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # window kholne ki jagah image file me save karega
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from utils import clean_text

DATA_DIR = Path("data")
MODEL_DIR = Path("model")
MODEL_DIR.mkdir(exist_ok=True)

# ---------- Step 1: Dataset load ----------
fake_path = DATA_DIR / "Fake.csv"
true_path = DATA_DIR / "True.csv"
if not fake_path.exists() or not true_path.exists():
    raise SystemExit(
        "Dataset nahi mila! Fake.csv aur True.csv ko 'data' folder me rakho. "
        "README.md me download ka tarika likha hai."
    )

fake_df = pd.read_csv(fake_path)
true_df = pd.read_csv(true_path)

# Label: 0 = Fake, 1 = Real
fake_df["label"] = 0
true_df["label"] = 1

df = pd.concat([fake_df, true_df], ignore_index=True)
print("Total rows (raw):", len(df))

# ---------- Step 2: Cleaning ----------
df = df.dropna(subset=["title", "text"])
df["content"] = df["title"] + " " + df["text"]   # title + text dono use karenge
df = df.drop_duplicates(subset=["content"])      # duplicate news hatao
df["clean"] = df["content"].apply(clean_text)
df = df[df["clean"].str.split().str.len() > 5]   # bahut chhoti/khali news hatao
print("Total rows (after cleaning):", len(df))
print(df["label"].value_counts().rename({0: "Fake", 1: "Real"}))

# ---------- Step 3: Train / Test split ----------
X_train, X_test, y_train, y_test = train_test_split(
    df["clean"], df["label"],
    test_size=0.2, random_state=42, stratify=df["label"],
)

# ---------- Step 4: TF-IDF ----------
# Text ko numbers me badalta hai. fit sirf training data par (test data "dekha" nahi hona chahiye).
vectorizer = TfidfVectorizer(stop_words="english", max_df=0.7, min_df=5, max_features=30000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# ---------- Step 5: Logistic Regression ----------
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)

# ---------- Step 6: Evaluation ----------
y_pred = model.predict(X_test_vec)
metrics = {
    "accuracy": round(accuracy_score(y_test, y_pred), 4),
    "precision": round(precision_score(y_test, y_pred), 4),
    "recall": round(recall_score(y_test, y_pred), 4),
    "f1_score": round(f1_score(y_test, y_pred), 4),
}
print("\n--- Evaluation (test data) ---")
for name, value in metrics.items():
    print(f"{name}: {value}")

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion matrix [[TN FP] [FN TP]] (0=Fake, 1=Real):")
print(cm)

disp = ConfusionMatrixDisplay(cm, display_labels=["Fake", "Real"])
disp.plot(cmap="Blues")
plt.title("Confusion Matrix")
plt.savefig(MODEL_DIR / "confusion_matrix.png", dpi=120, bbox_inches="tight")

# ---------- Step 7: Save ----------
joblib.dump(model, MODEL_DIR / "model.joblib")
joblib.dump(vectorizer, MODEL_DIR / "vectorizer.joblib")
with open(MODEL_DIR / "metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
print("\nModel, vectorizer, metrics aur confusion matrix 'model' folder me save ho gaye.")
