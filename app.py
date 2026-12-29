"""Streamlit web application for AI Doubt Router.

Classifies student questions into Python Basics, DSA, or Aptitude using
the trained TF-IDF + Logistic Regression pipeline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from predict import MODEL_PATH, load_model, route_with_details

BASE_DIR = Path(__file__).resolve().parent
METRICS_PATH = BASE_DIR / "models" / "metrics.json"
CM_PATH = BASE_DIR / "confusion_matrix.png"
GITHUB_URL = "https://github.com/aravindasurampally-123/AI-Doubt-Router"
PROFILE_URL = "https://github.com/aravindasurampally-123"

CATEGORY_INFO: dict[str, dict[str, str]] = {
    "Python Basics": {
        "icon": ":material/code:",
        "color": "blue",
        "description": (
            "Questions about Python syntax, variables, loops, functions, "
            "data types, and programming fundamentals."
        ),
    },
    "DSA": {
        "icon": ":material/account_tree:",
        "color": "violet",
        "description": (
            "Questions about arrays, strings, linked lists, stacks, queues, "
            "trees, graphs, searching, sorting, and algorithm complexity."
        ),
    },
    "Aptitude": {
        "icon": ":material/calculate:",
        "color": "green",
        "description": (
            "Questions involving numerical ability, percentages, probability, "
            "time and work, speed and distance, reasoning, and number series."
        ),
    },
}

SAMPLE_QUESTIONS: list[tuple[str, str]] = [
    ("Python Basics", "What is the difference between a list and a tuple in Python?"),
    ("Python Basics", "How does exception handling work with try and except?"),
    ("DSA", "Explain how binary search works on a sorted array."),
    ("DSA", "What is the time complexity of merge sort?"),
    ("Aptitude", "A train travels 120 km in 2 hours. Find its speed."),
    ("Aptitude", "What is the probability of rolling a sum of 7 with two dice?"),
]

st.set_page_config(
    page_title="AI Doubt Router",
    page_icon=":material/route:",
    layout="centered",
)


@st.cache_resource(max_entries=2)
def get_cached_model() -> Any:
    """Cache the trained scikit-learn pipeline across reruns."""
    return load_model(MODEL_PATH)


@st.cache_data(ttl=60, max_entries=4)
def load_metrics() -> dict[str, Any] | None:
    """Load saved evaluation metrics JSON produced by train.py."""
    if not METRICS_PATH.exists():
        return None
    try:
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def set_sample_question(text: str) -> None:
    """Populate the input box and trigger immediate classification."""
    st.session_state["question_input"] = text
    st.session_state["pending_classify"] = True


def clear_input() -> None:
    """Reset the question text area and last prediction result."""
    st.session_state["question_input"] = ""
    st.session_state["last_result"] = None
    st.session_state["validation_message"] = None


# Initialize session state in one place
if "question_input" not in st.session_state:
    st.session_state["question_input"] = ""
if "last_result" not in st.session_state:
    st.session_state["last_result"] = None
if "validation_message" not in st.session_state:
    st.session_state["validation_message"] = None
if "pending_classify" not in st.session_state:
    st.session_state["pending_classify"] = False

metrics = load_metrics()

# Sidebar: project information and quick reference
with st.sidebar:
    st.header("AI Doubt Router", icon=":material/route:")
    st.caption("Student question classification powered by scikit-learn.")

    st.subheader("Project info", icon=":material/info:")
    st.markdown(
        "**Pipeline:** TF-IDF + Logistic Regression  \n"
        "**Classes:** Python Basics, DSA, Aptitude  \n"
        "**Split:** 80% train / 20% test (stratified)"
    )

    if metrics:
        col_a, col_b = st.columns(2)
        col_a.metric("Accuracy", f"{metrics['accuracy'] * 100:.1f}%")
        col_b.metric("Questions", str(metrics["total_samples"]))

    st.subheader("Categories", icon=":material/category:")
    for topic, meta in CATEGORY_INFO.items():
        st.markdown(f":{meta['color']}-badge[{meta['icon']} {topic}]")

    st.subheader("Author", icon=":material/person:")
    st.markdown(
        f"**Aravinda Surampally**  \n"
        f"[GitHub Profile]({PROFILE_URL})  \n"
        f"[Repository: AI-Doubt-Router]({GITHUB_URL})"
    )

# Main header
st.title("AI Doubt Router", icon=":material/route:")
st.caption("Smart Student Question Classification Using Machine Learning")
st.markdown(
    "Enter any student doubt below to automatically route it to "
    ":blue-badge[Python Basics] :violet-badge[DSA] or :green-badge[Aptitude]."
)

# Verify model availability before classification
model_ready = True
try:
    get_cached_model()
except FileNotFoundError as exc:
    model_ready = False
    st.error(
        f"{exc}",
        title="Trained model not found",
        icon=":material/error:",
    )

# Question input card
with st.container(border=True):
    st.subheader("Ask your doubt", icon=":material/help:")
    question = st.text_area(
        "Student question",
        key="question_input",
        height=115,
        placeholder="e.g., How does binary search achieve O(log n) time complexity?",
        label_visibility="collapsed",
    )

    btn_cols = st.columns([3, 1], vertical_alignment="center")
    with btn_cols[0]:
        classify_clicked = st.button(
            "Classify My Doubt",
            key="classify_btn",
            type="primary",
            icon=":material/auto_awesome:",
            width="stretch",
            disabled=not model_ready,
        )
    with btn_cols[1]:
        st.button(
            "Clear",
            key="clear_btn",
            icon=":material/refresh:",
            width="stretch",
            on_click=clear_input,
        )

# Run classification when requested via button or sample selection
should_classify = (classify_clicked or st.session_state["pending_classify"]) and model_ready
if should_classify:
    st.session_state["pending_classify"] = False
    try:
        st.session_state["last_result"] = route_with_details(question)
        st.session_state["validation_message"] = None
    except ValueError:
        st.session_state["last_result"] = None
        st.session_state["validation_message"] = (
            "warning",
            "Please enter a student question before clicking Classify My Doubt.",
        )
    except (TypeError, FileNotFoundError) as exc:
        st.session_state["last_result"] = None
        st.session_state["validation_message"] = ("error", str(exc))

# Validation feedback
if st.session_state["validation_message"]:
    level, message = st.session_state["validation_message"]
    if level == "warning":
        st.warning(message, title="Input required", icon=":material/warning:")
    else:
        st.error(message, title="Classification error", icon=":material/error:")

# Prediction result display
result = st.session_state["last_result"]
if result:
    topic = result["topic"]
    info = CATEGORY_INFO.get(
        topic,
        {"icon": ":material/label:", "color": "blue", "description": "Predicted educational category."},
    )
    confidence_pct = result["confidence"] * 100

    with st.container(border=True):
        st.caption("Predicted category")
        header_col, conf_col = st.columns([3, 1], vertical_alignment="center")
        with header_col:
            st.header(f"{topic}", icon=info["icon"])
            st.badge(topic, icon=info["icon"], color=info["color"])
        with conf_col:
            st.metric("Confidence", f"{confidence_pct:.1f}%")

        st.markdown(info["description"])

        prob_df = pd.DataFrame(
            {
                "Category": list(result["probabilities"].keys()),
                "Probability (%)": [round(p * 100, 1) for p in result["probabilities"].values()],
            }
        ).sort_values("Probability (%)", ascending=False)

        st.caption("Class probability distribution")
        st.bar_chart(
            prob_df,
            x="Category",
            y="Probability (%)",
            color="Category",
            height=220,
            alt="Bar chart showing predicted probability percentage for each category",
        )

# Sample questions students can try
with st.container(border=True):
    st.subheader("Try a sample question", icon=":material/lightbulb:")
    st.caption("Click any example below to load it and see the classification.")
    grid = st.grid(2, gap="small")
    for idx, (label, sample_text) in enumerate(SAMPLE_QUESTIONS):
        meta = CATEGORY_INFO[label]
        grid.button(
            sample_text,
            key=f"sample_{idx}",
            icon=meta["icon"],
            width="stretch",
            wrap=True,
            on_click=set_sample_question,
            args=(sample_text,),
            disabled=not model_ready,
        )

# Detailed project sections
tab_how, tab_metrics, tab_cm, tab_tech = st.tabs(
    [
        "How it works",
        "Evaluation metrics",
        "Confusion matrix",
        "Technologies",
    ]
)

with tab_how:
    st.subheader("Classification pipeline", icon=":material/schema:")
    st.markdown(
        """
1. **Input validation:** Checks that the question is a non-empty text string.
2. **TF-IDF vectorization:** Converts text into numerical unigram and bigram features with sublinear term-frequency scaling and English stop-word removal.
3. **Logistic Regression:** Predicts the most likely category and outputs calibrated class probabilities across `Python Basics`, `DSA`, and `Aptitude`.
4. **Routing output:** Displays the predicted topic, its description, and confidence breakdown.
        """
    )
    st.subheader("Category descriptions", icon=":material/menu_book:")
    for topic, meta in CATEGORY_INFO.items():
        with st.container(border=True):
            st.markdown(f"**{meta['icon']} {topic}**")
            st.caption(meta["description"])

with tab_metrics:
    st.subheader("Held-out test set performance", icon=":material/analytics:")
    if metrics:
        m_cols = st.columns(4)
        m_cols[0].metric("Accuracy", f"{metrics['accuracy'] * 100:.1f}%", border=True, height="stretch")
        m_cols[1].metric("Macro precision", f"{metrics['precision_macro'] * 100:.1f}%", border=True, height="stretch")
        m_cols[2].metric("Macro recall", f"{metrics['recall_macro'] * 100:.1f}%", border=True, height="stretch")
        m_cols[3].metric("Macro F1-score", f"{metrics['f1_macro'] * 100:.1f}%", border=True, height="stretch")

        st.caption(
            f"Evaluated on {metrics['test_samples']} held-out questions "
            f"(trained on {metrics['train_samples']} questions; vocabulary size: {metrics['vocabulary_size']} terms; "
            f"random_state={metrics['random_state']})."
        )

        report = metrics.get("classification_report", {})
        rows = []
        for cat in metrics.get("categories", list(CATEGORY_INFO.keys())):
            if cat in report:
                rows.append(
                    {
                        "Category": cat,
                        "Precision": round(report[cat]["precision"], 3),
                        "Recall": round(report[cat]["recall"], 3),
                        "F1-score": round(report[cat]["f1-score"], 3),
                        "Support": int(report[cat]["support"]),
                    }
                )
        if rows:
            st.dataframe(
                pd.DataFrame(rows),
                hide_index=True,
                width="stretch",
                alt="Per-category precision, recall, F1-score, and test support",
            )

        errors = metrics.get("misclassified_examples", [])
        total_err = metrics.get("total_errors", len(errors))
        if total_err == 0:
            st.success(
                "No misclassifications occurred on this held-out test split.",
                icon=":material/check_circle:",
            )
        else:
            st.caption(f"Misclassified examples on the held-out test set ({total_err} total error(s)):")
            for idx, ex in enumerate(errors, start=1):
                with st.container(border=True):
                    st.markdown(f"**Error {idx}:** {ex['question']}")
                    st.markdown(
                        f"Actual: :{CATEGORY_INFO[ex['actual']]['color']}-badge[{ex['actual']}]  "
                        f"Predicted: :{CATEGORY_INFO[ex['predicted']]['color']}-badge[{ex['predicted']}]"
                    )
                    st.caption(ex["explanation"])
    else:
        st.info(
            "Run `python train.py` to generate `models/metrics.json` and view evaluation metrics here.",
            title="Metrics unavailable",
            icon=":material/info:",
        )

with tab_cm:
    st.subheader("Confusion matrix heatmap", icon=":material/grid_on:")
    if CM_PATH.exists():
        st.image(
            str(CM_PATH),
            caption="Held-out test set confusion matrix (rows = actual category, columns = predicted category).",
            width="stretch",
            alt="Confusion matrix heatmap comparing actual and predicted student question categories",
        )
    else:
        st.info(
            "Run `python train.py` to generate `confusion_matrix.png`.",
            title="Confusion matrix not found",
            icon=":material/info:",
        )

with tab_tech:
    st.subheader("Machine learning technologies used", icon=":material/build:")
    tech_df = pd.DataFrame(
        [
            {"Technology": "Python", "Role": "Core programming language and project workflow"},
            {"Technology": "Pandas & NumPy", "Role": "Dataset loading, validation, and numerical operations"},
            {"Technology": "scikit-learn", "Role": "Stratified split, TF-IDF vectorization, Logistic Regression, and metrics"},
            {"Technology": "Joblib", "Role": "Model serialization and loading"},
            {"Technology": "Matplotlib & Seaborn", "Role": "Confusion matrix heatmap generation"},
            {"Technology": "Streamlit", "Role": "Interactive web application UI"},
            {"Technology": "Jupyter Notebook", "Role": "Step-by-step training and exploration workflow"},
        ]
    )
    st.dataframe(
        tech_df,
        hide_index=True,
        width="stretch",
        alt="Table of machine learning technologies and their roles in AI Doubt Router",
    )
