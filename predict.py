"""Prediction module for AI Doubt Router.

Provides route(question) -> topic using the trained scikit-learn pipeline
saved at models/doubt_router_model.pkl.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "doubt_router_model.pkl"

VALID_TOPICS = ("Python Basics", "DSA", "Aptitude")

_cached_model: Any = None


def load_model(model_path: Path = MODEL_PATH) -> Any:
    """Load the saved classification pipeline from disk."""
    global _cached_model
    resolved = Path(model_path)
    if not resolved.exists():
        raise FileNotFoundError(
            f"Trained model file not found at '{resolved}'. "
            "Please run 'python train.py' first to train and save the model."
        )
    if _cached_model is None or resolved != MODEL_PATH:
        model = joblib.load(resolved)
        if resolved == MODEL_PATH:
            _cached_model = model
        return model
    return _cached_model


def _validate_question(question: Any) -> str:
    """Validate that the incoming question is a non-empty string."""
    if not isinstance(question, str):
        raise TypeError(
            f"Expected question to be a string, got {type(question).__name__}."
        )
    cleaned = question.strip()
    if not cleaned:
        raise ValueError("Question cannot be empty or whitespace only.")
    return cleaned


def route(question: str, model_path: Path = MODEL_PATH) -> str:
    """Classify a student's question into Python Basics, DSA, or Aptitude.

    Args:
        question: The student's question text.
        model_path: Optional override path to a saved joblib model file.

    Returns:
        Predicted topic string: 'Python Basics', 'DSA', or 'Aptitude'.

    Raises:
        TypeError: If question is not a string.
        ValueError: If question is empty or contains only whitespace.
        FileNotFoundError: If the trained model file does not exist.
    """
    cleaned = _validate_question(question)
    model = load_model(model_path)
    prediction = str(model.predict([cleaned])[0])
    return prediction


def route_with_details(question: str, model_path: Path = MODEL_PATH) -> dict[str, Any]:
    """Return the predicted topic along with per-class probabilities."""
    cleaned = _validate_question(question)
    model = load_model(model_path)
    probabilities = model.predict_proba([cleaned])[0]
    classes = [str(c) for c in model.classes_]
    prob_map = {cls: float(prob) for cls, prob in zip(classes, probabilities)}
    predicted_topic = max(prob_map, key=prob_map.get)
    return {
        "question": cleaned,
        "topic": predicted_topic,
        "confidence": prob_map[predicted_topic],
        "probabilities": prob_map,
    }


if __name__ == "__main__":
    sample_questions = [
        "What is a Python dictionary?",
        "Explain binary search.",
        "Calculate the simple interest.",
    ]
    for q in sample_questions:
        topic = route(q)
        print(f"Question: {q}\nOutput:   {topic}\n")
