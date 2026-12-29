"""Training and evaluation script for the AI Doubt Router classifier.

Loads dataset/student_questions.csv, validates data quality, splits into
stratified 80:20 train/test sets, trains a TF-IDF + Logistic Regression
pipeline, evaluates strictly on the held-out test set, saves the model,
metrics JSON, and confusion_matrix.png heatmap.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "student_questions.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "doubt_router_model.pkl"
METRICS_PATH = MODEL_DIR / "metrics.json"
CM_PATH = BASE_DIR / "confusion_matrix.png"

CATEGORIES = ["Python Basics", "DSA", "Aptitude"]
RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_and_validate_dataset(path: Path) -> pd.DataFrame:
    """Load the CSV dataset and verify required columns, nulls, duplicates, and balance."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")

    df = pd.read_csv(path)
    required_cols = {"question", "topic"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Dataset must contain columns {required_cols}, found {set(df.columns)}")

    print("=== Dataset Validation ===")
    print(f"Total rows: {len(df)}")
    missing = df[["question", "topic"]].isna().sum().to_dict()
    print(f"Missing values: {missing}")

    df["question"] = df["question"].astype(str).str.strip()
    df["topic"] = df["topic"].astype(str).str.strip()

    empty_questions = int((df["question"] == "").sum())
    dup_questions = int(df.duplicated(subset=["question"]).sum())
    dup_lower = int(df["question"].str.lower().duplicated().sum())
    print(f"Empty questions: {empty_questions}")
    print(f"Exact duplicate questions: {dup_questions}")
    print(f"Case-insensitive duplicate questions: {dup_lower}")

    counts = df["topic"].value_counts().to_dict()
    print("Category distribution:")
    for cat in CATEGORIES:
        print(f"  - {cat}: {counts.get(cat, 0)}")

    unexpected = set(counts.keys()) - set(CATEGORIES)
    if unexpected:
        raise ValueError(f"Unexpected categories found: {unexpected}")
    if len(df) < 60:
        raise ValueError(f"Dataset must have at least 60 questions, found {len(df)}")
    for cat in CATEGORIES:
        if counts.get(cat, 0) < 20:
            raise ValueError(f"Category '{cat}' must have at least 20 questions, found {counts.get(cat, 0)}")
    if any(v > 0 for v in missing.values()) or empty_questions > 0:
        raise ValueError("Dataset contains missing or empty values.")
    if dup_lower > 0:
        raise ValueError("Dataset contains duplicate questions.")

    return df


def build_pipeline() -> Pipeline:
    """Create the TF-IDF + Logistic Regression sklearn pipeline."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    stop_words="english",
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def save_confusion_matrix(cm: np.ndarray, labels: list[str], output_path: Path) -> None:
    """Generate and save a clean confusion matrix heatmap."""
    sns.set_theme(style="white")
    fig, ax = plt.subplots(figsize=(7.2, 5.6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="BuPu",
        xticklabels=labels,
        yticklabels=labels,
        linewidths=1.0,
        linecolor="#E2E8F0",
        cbar_kws={"label": "Number of Test Questions"},
        annot_kws={"size": 14, "weight": "bold"},
        ax=ax,
    )

    ax.set_title("AI Doubt Router — Confusion Matrix (Held-Out Test Set)", fontsize=13, fontweight="bold", pad=14)
    ax.set_xlabel("Predicted Category", fontsize=11, fontweight="bold", labelpad=10)
    ax.set_ylabel("Actual Category", fontsize=11, fontweight="bold", labelpad=10)
    ax.tick_params(axis="x", rotation=0)
    ax.tick_params(axis="y", rotation=0)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def explain_misclassification(
    pipeline: Pipeline,
    question: str,
    actual: str,
    predicted: str,
    X_train: pd.Series,
    y_train: pd.Series,
) -> str:
    """Generate an honest, data-driven explanation for a single misclassification."""
    vectorizer: TfidfVectorizer = pipeline.named_steps["tfidf"]
    analyzer = vectorizer.build_analyzer()
    q_tokens = set(analyzer(question))

    if not q_tokens:
        return "After stop-word removal, no informative vocabulary tokens remained for the classifier."

    vocab = vectorizer.vocabulary_
    known_tokens = sorted(t for t in q_tokens if t in vocab)
    unknown_tokens = sorted(t for t in q_tokens if t not in vocab)

    train_by_class: dict[str, set[str]] = {}
    for cls in CATEGORIES:
        cls_texts = X_train[y_train == cls]
        tokens: set[str] = set()
        for text in cls_texts:
            tokens.update(analyzer(text))
        train_by_class[cls] = tokens

    actual_hits = sorted(q_tokens & train_by_class[actual])
    pred_hits = sorted(q_tokens & train_by_class[predicted])
    overlap = sorted(set(actual_hits) & set(pred_hits))

    parts: list[str] = []
    if len(known_tokens) <= 2:
        parts.append(f"Only {len(known_tokens)} token(s) matched the training vocabulary ({', '.join(known_tokens) or 'none'}).")
    if pred_hits:
        parts.append(f"Tokens appearing in '{predicted}' training data: {', '.join(pred_hits[:5])}.")
    if actual_hits:
        parts.append(f"Tokens appearing in '{actual}' training data: {', '.join(actual_hits[:5])}.")
    else:
        parts.append(f"No strong overlapping tokens were shared with '{actual}' training examples.")
    if overlap:
        parts.append(f"Shared vocabulary across both classes ({', '.join(overlap[:4])}) likely blurred the decision boundary.")
    if unknown_tokens:
        parts.append(f"{len(unknown_tokens)} term(s) were unseen during training (e.g., {', '.join(unknown_tokens[:4])}).")

    return " ".join(parts)


def get_misclassified_examples(
    pipeline: Pipeline,
    X_test: pd.Series,
    y_test: pd.Series,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    classes: list[str],
    X_train: pd.Series,
    y_train: pd.Series,
    max_examples: int = 3,
) -> tuple[int, list[dict[str, Any]]]:
    """Compare actual vs predicted labels on the test set and return up to max_examples errors."""
    misclassified: list[dict[str, Any]] = []
    total_errors = 0

    for idx, (question, actual, predicted, probs) in enumerate(zip(X_test, y_test, y_pred, y_proba)):
        if actual != predicted:
            total_errors += 1
            if len(misclassified) < max_examples:
                prob_map = {cls: round(float(p), 4) for cls, p in zip(classes, probs)}
                explanation = explain_misclassification(pipeline, question, actual, predicted, X_train, y_train)
                misclassified.append(
                    {
                        "question": question,
                        "actual": actual,
                        "predicted": predicted,
                        "confidence": round(float(max(probs)), 4),
                        "probabilities": prob_map,
                        "explanation": explanation,
                    }
                )

    return total_errors, misclassified


def main() -> None:
    df = load_and_validate_dataset(DATA_PATH)

    X = df["question"]
    y = df["topic"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    print("\n=== Split Summary ===")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples:  {len(X_test)}")
    print("Train distribution:", y_train.value_counts().to_dict())
    print("Test distribution: ", y_test.value_counts().to_dict())

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)
    model_classes = list(pipeline.classes_)

    acc = float(accuracy_score(y_test, y_pred))
    prec_macro = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    prec_weighted = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
    rec_weighted = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
    f1_weighted = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

    report_text = classification_report(y_test, y_pred, labels=CATEGORIES, zero_division=0)
    report_dict = classification_report(y_test, y_pred, labels=CATEGORIES, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=CATEGORIES)

    print("\n=== Model Evaluation (Held-Out Test Set) ===")
    print(f"Accuracy:           {acc:.4f} ({acc * 100:.2f}%)")
    print(f"Precision (macro):  {prec_macro:.4f}")
    print(f"Recall (macro):     {rec_macro:.4f}")
    print(f"F1-score (macro):   {f1_macro:.4f}")
    print(f"Precision (weight): {prec_weighted:.4f}")
    print(f"Recall (weight):    {rec_weighted:.4f}")
    print(f"F1-score (weight):  {f1_weighted:.4f}")
    print("\nClassification Report:")
    print(report_text)
    print("Confusion Matrix (rows=Actual, cols=Predicted):")
    print(pd.DataFrame(cm, index=CATEGORIES, columns=CATEGORIES))

    total_errors, examples = get_misclassified_examples(
        pipeline=pipeline,
        X_test=X_test,
        y_test=y_test,
        y_pred=y_pred,
        y_proba=y_proba,
        classes=model_classes,
        X_train=X_train,
        y_train=y_train,
        max_examples=3,
    )

    print(f"\n=== Misclassified Test Examples (Total Errors: {total_errors} of {len(y_test)}) ===")
    if not examples:
        print("0 misclassified examples on this held-out test split.")
    else:
        for i, ex in enumerate(examples, start=1):
            print(f"\nError {i}:")
            print(f"  Question:   {ex['question']}")
            print(f"  Actual:     {ex['actual']}")
            print(f"  Predicted:  {ex['predicted']} (confidence: {ex['confidence'] * 100:.1f}%)")
            print(f"  Reason:     {ex['explanation']}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    save_confusion_matrix(cm, CATEGORIES, CM_PATH)

    vocab_size = len(pipeline.named_steps["tfidf"].vocabulary_)
    metrics_payload = {
        "model": "TF-IDF Vectorizer + Logistic Regression",
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "total_samples": int(len(df)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "vocabulary_size": int(vocab_size),
        "categories": CATEGORIES,
        "category_counts": {cat: int((df["topic"] == cat).sum()) for cat in CATEGORIES},
        "accuracy": round(acc, 4),
        "precision_macro": round(prec_macro, 4),
        "recall_macro": round(rec_macro, 4),
        "f1_macro": round(f1_macro, 4),
        "precision_weighted": round(prec_weighted, 4),
        "recall_weighted": round(rec_weighted, 4),
        "f1_weighted": round(f1_weighted, 4),
        "classification_report": report_dict,
        "confusion_matrix": cm.tolist(),
        "total_errors": int(total_errors),
        "misclassified_examples": examples,
    }
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print("\n=== Saved Artifacts ===")
    print(f"Model saved to:            {MODEL_PATH}")
    print(f"Metrics saved to:          {METRICS_PATH}")
    print(f"Confusion matrix saved to: {CM_PATH}")


if __name__ == "__main__":
    main()
