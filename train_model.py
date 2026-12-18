
import os
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

# ------------------------------------------------
# CONFIGURATION
# ------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)

DATA_PATH = os.path.join(BASE_DIR, "spam.csv")
MODEL_PATH = os.path.join(MODEL_DIR, "spam_model.pkl")

# ------------------------------------------------
# LOAD DATASET
# ------------------------------------------------

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError("spam.csv not found!")

df = pd.read_csv(DATA_PATH, encoding="latin-1")

if not {"v1", "v2"}.issubset(df.columns):
    raise ValueError("Dataset must have v1 and v2 columns.")

df = df[["v1", "v2"]].copy()
df.columns = ["label", "message"]

df.dropna(inplace=True)
df.drop_duplicates(inplace=True)

df["label"] = df["label"].str.lower().str.strip()

df = df[df["label"].isin(["ham", "spam"])]

df["message"] = df["message"].astype(str).str.strip()
df = df[df["message"] != ""]

X = df["message"]
y = df["label"].map({"ham": 0, "spam": 1})

if y.nunique() != 2:
    raise ValueError("Dataset must contain both spam and ham.")

print("Dataset loaded:", len(df))
print(df["label"].value_counts())

# ------------------------------------------------
# TRAIN TEST SPLIT
# ------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ------------------------------------------------
# MACHINE LEARNING ALGORITHMS
# ------------------------------------------------

algorithms = {
    "Multinomial Naive Bayes": MultinomialNB(),

    "Complement Naive Bayes": ComplementNB(),

    "Logistic Regression": LogisticRegression(
        max_iter=1500,
        class_weight="balanced",
        random_state=42
    ),

    "Linear SVM": LinearSVC(
        class_weight="balanced",
        random_state=42
    )
}

trained_models = {}
results = {}

# ------------------------------------------------
# MODEL TRAINING
# ------------------------------------------------

for name, algorithm in algorithms.items():

    print("\nTraining:", name)

    pipeline = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                max_features=10000,
                ngram_range=(1, 2),
                stop_words="english",
                sublinear_tf=True
            )
        ),
        ("classifier", algorithm)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    if hasattr(pipeline, "predict_proba"):
        scores = pipeline.predict_proba(X_test)[:, 1]
    else:
        scores = pipeline.decision_function(X_test)

    auc_score = roc_auc_score(y_test, scores)

    trained_models[name] = pipeline

    results[name] = {
        "Accuracy": float(accuracy),
        "Precision": float(precision),
        "Recall": float(recall),
        "F1 Score": float(f1),
        "ROC AUC": float(auc_score)
    }

    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC AUC:", round(auc_score, 4))

# ------------------------------------------------
# MODEL COMPARISON
# ------------------------------------------------

results_df = pd.DataFrame(results).T

results_df.index.name = "Model"

results_df.to_csv(
    os.path.join(MODEL_DIR, "model_comparison.csv")
)

# Select best model using F1 score
best_name = results_df["F1 Score"].idxmax()

best_model = trained_models[best_name]

# ------------------------------------------------
# SAVE BEST MODEL
# ------------------------------------------------

joblib.dump(best_model, MODEL_PATH)

# ------------------------------------------------
# SAVE EVALUATION METRICS
# ------------------------------------------------

y_pred = best_model.predict(X_test)

metrics = {
    "best_model": best_name,
    "accuracy": float(accuracy_score(y_test, y_pred)),
    "precision": float(
        precision_score(y_test, y_pred, zero_division=0)
    ),
    "recall": float(
        recall_score(y_test, y_pred, zero_division=0)
    ),
    "f1_score": float(
        f1_score(y_test, y_pred, zero_division=0)
    ),
    "confusion_matrix": confusion_matrix(
        y_test, y_pred
    ).tolist(),
    "classification_report": classification_report(
        y_test,
        y_pred,
        target_names=["Ham", "Spam"],
        output_dict=True,
        zero_division=0
    ),
    "test_samples": int(len(y_test)),
    "dataset_samples": int(len(df)),
    "class_distribution": {
        "Ham": int((y == 0).sum()),
        "Spam": int((y == 1).sum())
    }
}

with open(
    os.path.join(MODEL_DIR, "model_metrics.json"),
    "w"
) as file:
    json.dump(metrics, file, indent=4)

print("\n================================")
print("MODEL TRAINING COMPLETED")
print("================================")

print("Best model:", best_name)
print("Accuracy:", round(metrics["accuracy"] * 100, 2), "%")
print("Saved model:", MODEL_PATH)
print("Comparison and metrics saved!")
