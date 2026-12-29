# AI Doubt Router

**Smart Student Question Classification Using Machine Learning**

An end-to-end, beginner-friendly Natural Language Processing (NLP) project that automatically classifies a student's question into one of three educational categories:

- **Python Basics**
- **DSA** (Data Structures and Algorithms)
- **Aptitude**

Built with Python, scikit-learn, TF-IDF, Logistic Regression, Matplotlib, Seaborn, and Streamlit.

---

## 1. Project Overview

Students learning programming and preparing for technical interviews ask questions across multiple subjects every day. **AI Doubt Router** acts as an intelligent triage layer: a student enters a question in plain English, and a trained machine learning pipeline predicts the most relevant topic along with class probability scores and a topic description.

## 2. Problem Statement

Manually sorting student doubts across Python programming, Data Structures & Algorithms, and quantitative Aptitude becomes repetitive and slow as question volume grows. The goal of this project is to build a reproducible, lightweight, and honest text classification pipeline that routes student questions accurately using machine learning rather than hardcoded keyword rules.

## 3. Project Objectives

1. Curate a clean, balanced, duplicate-free dataset of at least 60 labelled student questions (90 created: 30 per category).
2. Train a scikit-learn `Pipeline` combining **TF-IDF Vectorization** and **Logistic Regression** on an 80:20 stratified split.
3. Evaluate the classifier strictly on held-out test data using accuracy, precision, recall, F1-score, classification report, and a confusion matrix heatmap.
4. Perform honest error analysis without fabricating or manipulating evaluation results.
5. Expose predictions through a validated `route(question)` Python function.
6. Provide an interactive **Streamlit** web application ready for deployment on Streamlit Community Cloud.
7. Document the complete training workflow in a runnable **Jupyter Notebook** and a beginner-friendly README.

## 4. Features

- **Automated NLP classification** using a serialized scikit-learn `Pipeline` (`TF-IDF` + `Logistic Regression`).
- **Balanced 90-question dataset** (30 Python Basics, 30 DSA, 30 Aptitude) with programmatic validation.
- **Reproducible training script (`train.py`)** saving the model, JSON metrics, and confusion matrix heatmap.
- **Clean prediction API (`predict.py`)** with `route(question)` and `route_with_details(question)` plus full input/file validation.
- **Interactive Streamlit web app (`app.py`)** with light theme, blue/purple accents, sample question buttons, probability bar chart, metrics dashboard, confusion matrix viewer, and sidebar project details.
- **Jupyter Notebook (`notebooks/doubt_router_training.ipynb`)** containing 17 documented sections compatible with Jupyter and Google Colab.
- **Deployment-ready setup** with root `app.py`, `requirements.txt`, `.streamlit/config.toml`, `.gitignore`, and committed model artifact.

## 5. Technologies Used

| Technology | Purpose |
| --- | --- |
| **Python 3.11** | Core programming language |
| **Pandas & NumPy** | Dataset loading, validation, and numerical operations |
| **scikit-learn** | Stratified split, TF-IDF vectorization, Logistic Regression, evaluation metrics |
| **Joblib** | Saving and loading the trained model pipeline |
| **Matplotlib & Seaborn** | Generating the confusion matrix heatmap |
| **Streamlit** | Building the interactive web application |
| **Jupyter Notebook** | Interactive, step-by-step training and exploration workflow |

## 6. Project Folder Structure

```text
AI-Doubt-Router/
├── .streamlit/
│   └── config.toml                 # Light theme with blue & purple accents
├── dataset/
│   └── student_questions.csv       # 90 labelled questions (30 per category)
├── models/
│   ├── doubt_router_model.pkl      # Saved TF-IDF + Logistic Regression pipeline
│   └── metrics.json                # Saved held-out evaluation metrics
├── notebooks/
│   └── doubt_router_training.ipynb # Full 17-section training notebook
├── .gitignore
├── app.py                          # Streamlit web application
├── confusion_matrix.png            # Confusion matrix heatmap
├── predict.py                      # route(question) prediction module
├── README.md                       # Project documentation
├── requirements.txt                # Python dependencies
└── train.py                        # Training, evaluation, and artifact script
```

## 7. Dataset Description

- **File:** `dataset/student_questions.csv`
- **Columns:** `question`, `topic`
- **Total records:** **90**
- **Missing values:** **0**
- **Empty questions:** **0**
- **Duplicate questions:** **0** (exact and case-insensitive)

| Category | Count | Topics Covered |
| --- | :---: | --- |
| **Python Basics** | 30 | Lists vs tuples, dictionaries, sets, strings, slicing, indentation, functions, `*args`/`**kwargs`, lambda, generators, loops, exception handling, file I/O, OOP basics, scope, `pip`, modules |
| **DSA** | 30 | Binary/linear search, merge/quick/bubble/insertion/selection sort, linked lists, stacks, queues, deques, circular queues, trees, BST, DFS/BFS, Dijkstra, MST, topological sort, hash tables, heaps, tries, DP, greedy, two-pointer, sliding window, backtracking, Big-O complexity |
| **Aptitude** | 30 | Speed/distance/time, trains, boats & streams, simple & compound interest, percentages, profit/loss, discount, ratio & proportion, mixtures, ages, time & work, pipes & cisterns, probability, permutations/combinations, averages, number series, clocks, calendars, coding-decoding, blood relations, LCM/HCF |

## 8. Machine Learning Methodology

```text
dataset/student_questions.csv (90 rows)
        │
        ▼
Programmatic Validation (columns, nulls, duplicates, class balance)
        │
        ▼
Stratified 80:20 Split (random_state=42)
   ├── Train set: 72 questions (24 per class)
   └── Test set:  18 questions (6 per class)
        │
        ▼
scikit-learn Pipeline (fitted ONLY on training set)
   1. TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
   2. LogisticRegression(max_iter=1000, random_state=42)
        │
        ▼
Held-Out Evaluation on 18 Unseen Test Questions
   ├── Metrics & Classification Report → models/metrics.json
   ├── Confusion Matrix Heatmap       → confusion_matrix.png
   └── Trained Model Pipeline         → models/doubt_router_model.pkl
```

Splitting the data **before** fitting `TfidfVectorizer` prevents data leakage from the test vocabulary into training.

## 9. TF-IDF Explanation

**TF-IDF (Term Frequency – Inverse Document Frequency)** converts raw text into numerical feature vectors:

- **Term Frequency (TF):** Measures how often a word or 2-word phrase (bigram) appears in a single question. Using `sublinear_tf=True` applies logarithmic scaling so repeated words don't dominate.
- **Inverse Document Frequency (IDF):** Down-weights words that appear in many questions (less discriminative) and up-weights words specific to a topic (e.g., `"binary search"`, `"try except"`, `"simple interest"`).

On the 72 training questions, this produces a vocabulary of **706 unigram and bigram features** (with English stop-words removed).

## 10. Logistic Regression Explanation

**Logistic Regression** is a linear probabilistic classifier that learns a weight for each TF-IDF feature per class. For a new student question, it computes a weighted sum for each category and applies the softmax function (multinomial Logistic Regression) to produce class probabilities across `Python Basics`, `DSA`, and `Aptitude`.

It is an ideal baseline for small-to-medium text classification because it:
- Trains quickly and reliably on sparse TF-IDF matrices.
- Outputs interpretable feature weights and probability scores.
- Generalizes well without overfitting easily on modest datasets.

## 11. Model Training Procedure

Run the script from the project root:

```bash
python train.py
```

The script automatically:
1. Validates the dataset (columns, nulls, duplicates, class counts).
2. Performs an 80:20 stratified split (`random_state=42`).
3. Fits the `TF-IDF` + `Logistic Regression` pipeline on the 72 training questions.
4. Evaluates strictly on the 18 held-out test questions.
5. Prints metrics, classification report, confusion matrix, and any misclassifications.
6. Saves `models/doubt_router_model.pkl`, `models/metrics.json`, and `confusion_matrix.png`.

## 12. Evaluation Metrics

- **Accuracy:** Fraction of test questions predicted correctly overall.
- **Precision:** Among questions predicted as a category, how many actually belong to it.
- **Recall:** Among all actual questions of a category, how many the model correctly found.
- **F1-score:** Harmonic mean of precision and recall, balancing both errors.
- **Macro average:** Unweighted mean across all three classes (ideal for balanced datasets).
- **Weighted average:** Mean weighted by each class's test support.

## 13. Actual Accuracy and Classification Results

### Held-Out Test Set (80:20 Stratified Split, `random_state=42`)

- **Training samples:** 72 (24 per class)
- **Testing samples:** 18 (6 per class)
- **Vocabulary size:** 706 terms
- **Accuracy:** **100.00% (18 / 18)**
- **Macro Precision:** **1.0000**
- **Macro Recall:** **1.0000**
- **Macro F1-score:** **1.0000**
- **Weighted Precision / Recall / F1-score:** **1.0000 / 1.0000 / 1.0000**

```text
               precision    recall  f1-score   support

Python Basics       1.00      1.00      1.00         6
          DSA       1.00      1.00      1.00         6
     Aptitude       1.00      1.00      1.00         6

     accuracy                           1.00        18
    macro avg       1.00      1.00      1.00        18
 weighted avg       1.00      1.00      1.00        18
```

### Important Generalization Check: 5-Fold Stratified Cross-Validation

Because a single 18-sample test split is small (one mistake changes accuracy by 5.6%), we also ran **5-fold stratified cross-validation** on the full 90-question dataset as a more realistic estimate of generalization:

- **Fold accuracies:** `[0.8333, 0.7222, 0.9444, 0.7778, 1.0000]`
- **Mean CV accuracy:** **85.56% (± 10.30%)**

This honest check highlights why relying on a single small split can look overly optimistic.

## 14. Confusion Matrix

![Confusion Matrix](confusion_matrix.png)

### What the Confusion Matrix Represents

- Each **row** shows the **actual** (true) category of the held-out test questions.
- Each **column** shows the category **predicted** by the model.
- Values on the **main diagonal** (6, 6, 6) are **correct predictions**.
- Values **off the diagonal** (all 0) are **misclassifications**.

On this held-out 18-question split, all 6 questions from each category were classified correctly.

## 15. Misclassification Examples and Error Analysis

### Held-Out Test Split Results

On the `random_state=42` 80:20 held-out test split, the model produced **0 misclassified examples out of 18 test questions**. In accordance with honest evaluation practices, no predictions were altered or fabricated to force errors.

### Real Unseen-Question Failure Cases (Out-of-Split Stress Probes)

To still understand where the trained model genuinely fails in practice, we tested several natural, unseen student questions outside the dataset. Here are **three real incorrect predictions** produced by the saved model:

| # | Question | Actual Category | Predicted Category (Confidence) | Why the Model Made This Mistake |
| --- | --- | --- | --- | --- |
| 1 | `"How do I reverse a list using slicing?"` | Python Basics | **DSA** (37.7%) | **Overlapping vocabulary:** Words like `"reverse"` and `"list"` also appear in DSA training examples (e.g., *"reverse a singly linked list"*), outweighing `"slicing"`. |
| 2 | `"What is the difference between DFS and BFS?"` | DSA | **Python Basics** (44.7%) | **Unseen acronyms / vocabulary mismatch:** Training data spelled out *"depth-first search"* and *"breadth-first search"* rather than `"DFS"`/`"BFS"`, while `"difference"` appears frequently in Python Basics questions. |
| 3 | `"How do you count the frequency of numbers in an array?"` | DSA | **Aptitude** (35.3%) | **Limited training data & shared words:** `"numbers"` appears strongly in Aptitude training questions, while `"count"` and `"frequency"` were unseen during training, leaving low confidence across all three classes. |

### Discussion of Common Error Sources

- **Overlapping vocabulary:** Terms like *list*, *array*, *sort*, *recursion*, *time*, *sequence*, *average*, and *number* legitimately appear across multiple categories.
- **Ambiguous questions:** Short queries such as *"What is a map?"* or *"How do I sort a sequence?"* lack enough context even for a human to assign a single topic cleanly.
- **Synonym & acronym gaps:** Bag-of-words TF-IDF treats `"DFS"` and `"depth-first search"` as completely unrelated tokens.
- **Limited training data:** With only 24 training examples per class, rare phrasing or unseen terminology drops confidence sharply and increases variance across splits.

## 16. Installation Instructions

```bash
git clone https://github.com/aravindasurampally-123/AI-Doubt-Router.git
cd AI-Doubt-Router
python -m venv .venv
```

Activate the virtual environment:

- **Windows (PowerShell):**
  ```powershell
  .venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 17. How to Run the Training Script

```bash
python train.py
```

This regenerates:
- `models/doubt_router_model.pkl`
- `models/metrics.json`
- `confusion_matrix.png`

## 18. How to Use the Prediction Function

Run the demo script:

```bash
python predict.py
```

Or import `route` in your own Python code:

```python
from predict import route

print(route("What is a Python dictionary?"))      # Python Basics
print(route("Explain binary search."))            # DSA
print(route("Calculate the simple interest."))    # Aptitude
```

`route(question)` validates input and raises helpful errors for:
- Empty or whitespace-only strings (`ValueError`)
- Non-string inputs such as `None`, `int`, or `list` (`TypeError`)
- Missing model file (`FileNotFoundError`)

## 19. How to Launch the Streamlit Application

```bash
streamlit run app.py
```

The app opens in your browser (typically at `http://localhost:8501`).

## 20. Sample Inputs and Outputs

Observed outputs from the trained model (`predict.py`):

| Input Question | Predicted Topic | Confidence |
| --- | --- | :---: |
| `"What is a Python dictionary?"` | `Python Basics` | 61.1% |
| `"Explain binary search."` | `DSA` | 56.9% |
| `"Calculate the simple interest."` | `Aptitude` | 45.6% |
| `"A pipe fills a tank in 8 hours. Find the rate."` | `Aptitude` | 49.4% |

## 21. Limitations

- Small dataset (90 questions total, 18 in the test split), causing high evaluation variance as shown by 5-fold CV (`85.56% ± 10.30%`).
- Lexical matching (TF-IDF) cannot capture deep semantic meaning, synonyms, or unseen acronyms (`DFS` vs `depth-first search`).
- Single-label classification forces ambiguous multi-topic questions (e.g., *"time complexity of Python dict lookup"*) into just one category.
- English-only questions.

## 22. Future Improvements

- **Increase dataset size:** Collect hundreds or thousands of real student questions per subject.
- **Add more diverse student questions:** Include informal wording, typos, acronyms, and multi-sentence doubts.
- **Use sentence-transformer embeddings:** Replace or augment TF-IDF with dense semantic embeddings (e.g., `all-MiniLM-L6-v2`) to handle synonyms and acronyms.
- **Experiment with other classification algorithms:** Benchmark Linear SVM, Multinomial Naive Bayes, Random Forest, and fine-tuned transformers.
- **Add more educational categories:** Expand to SQL, DBMS, Operating Systems, Computer Networks, and Machine Learning.
- **Improve handling of ambiguous questions:** Add confidence thresholds, `"Needs Review"` fallback routing, or multi-label predictions.

## 23. Streamlit Community Cloud Deployment

This repository is ready for Streamlit Community Cloud:
- `app.py` is at the repository root.
- `requirements.txt` is at the repository root.
- `models/doubt_router_model.pkl`, `models/metrics.json`, and `confusion_matrix.png` are stored using relative paths (no local machine-specific paths).

To deploy:
1. Push this repository to GitHub (`aravindasurampally-123/AI-Doubt-Router`).
2. Visit [https://share.streamlit.io/](https://share.streamlit.io/) and sign in with GitHub.
3. Click **New app** → choose repository `aravindasurampally-123/AI-Doubt-Router`, branch `main` (or your pushed branch), and main file path `app.py`.
4. Click **Deploy!** Your public URL will follow the format `https://your-app-name.streamlit.app/`.

## 24. Author Information

- **Author:** Aravinda Surampally
- **GitHub Profile:** [https://github.com/aravindasurampally-123](https://github.com/aravindasurampally-123)

## 25. GitHub Repository Information

- **Repository Name:** `AI-Doubt-Router`
- **Expected Repository URL:** [https://github.com/aravindasurampally-123/AI-Doubt-Router](https://github.com/aravindasurampally-123/AI-Doubt-Router)
