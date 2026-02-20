# 🛡️ Abusive Language Detection using NLP

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0%2B-orange?logo=scikit-learn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

A structured NLP pipeline for detecting abusive language in text using classical machine learning techniques — **Bag of Words**, **TF-IDF**, **Naive Bayes**, and **Logistic Regression**.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Pipeline](#pipeline)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [Technologies](#technologies)
- [License](#license)

---

## Overview

This project implements a complete text classification pipeline to distinguish **abusive** from **non-abusive** text. It covers every stage of a classical NLP workflow:

1. Data loading and exploratory analysis  
2. Text preprocessing (cleaning, tokenisation, lemmatisation)  
3. Feature extraction using **Bag of Words (BoW)** and **TF-IDF**  
4. Training **Multinomial Naive Bayes** and **Logistic Regression** classifiers  
5. Evaluation with accuracy, precision, recall, F1-score, and confusion matrices  

---

## 📁 Project Structure

```
abusive-language-detection/
│
├── Abusive_Language_Detection.ipynb   # Main Jupyter notebook (all 6 exercises)
├── abusive_language_dataset.csv       # Custom balanced dataset (200 samples)
├── requirements.txt                   # Python dependencies
├── .gitignore                         # Files to exclude from version control
└── README.md                          # This file
```

---

## 📊 Dataset

A custom dataset of **200 labelled text samples** (perfectly balanced):

| Label | Class | Count |
|-------|-------|-------|
| `1`   | Abusive | 100 |
| `0`   | Non-Abusive | 100 |

**Sample rows:**

| text | label |
|------|-------|
| You are useless | 1 |
| Have a nice day | 0 |
| Shut up idiot | 1 |
| Thank you very much | 0 |

---

## ⚙️ Pipeline

```
Raw Text
   │
   ▼
┌─────────────────────────────┐
│     Text Preprocessing      │
│  • Lowercase                │
│  • Remove URLs              │
│  • Remove punctuation       │
│  • Remove stopwords         │
│  • Tokenisation             │
│  • Lemmatisation            │
└────────────┬────────────────┘
             │
     ┌───────┴───────┐
     ▼               ▼
┌─────────┐     ┌─────────┐
│   BoW   │     │ TF-IDF  │
│CountVec │     │TfidfVec │
└────┬────┘     └────┬────┘
     │               │
  ┌──┴──┐         ┌──┴──────────────┐
  │  NB │         │  NB   │  Log.Reg│
  └──┬──┘         └──┬────┴────┬────┘
     │               │         │
     └───────┬────────┘         │
             ▼                  ▼
       Model Evaluation & Comparison
```

---

## 📈 Results

### Model Comparison Table

| Feature Method | Classifier | Accuracy | Precision | Recall | F1-Score |
|----------------|------------|----------|-----------|--------|----------|
| BoW | Naive Bayes | 0.8500 | 0.8889 | 0.8000 | 0.8421 |
| TF-IDF | Naive Bayes | 0.8250 | 0.8824 | 0.7500 | 0.8108 |
| TF-IDF | Logistic Regression | 0.8000 | 0.7500 | 0.9000 | 0.8182 |
| BoW | Logistic Regression | 0.8000 | 0.7500 | 0.9000 | 0.8182 |

### Key Takeaways

- **Naive Bayes + BoW** achieved the highest accuracy (85%) and best precision (88.9%), making it ideal when false positives are costly.
- **Logistic Regression** achieved the highest recall (90%), making it preferable when catching all abusive content matters more than avoiding false alarms.
- **TF-IDF** generally performed comparably to BoW on this dataset, with its main advantage being better handling of common words through IDF weighting.

---

## 🚀 Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/abusive-language-detection.git
cd abusive-language-detection
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch the notebook

```bash
jupyter notebook Abusive_Language_Detection.ipynb
```

---

## 💻 Usage

Open `Abusive_Language_Detection.ipynb` and run all cells in order. Each exercise is clearly labelled:

| Cell Section | Description |
|---|---|
| Exercise 1 | Load dataset, inspect shape, nulls, class distribution |
| Exercise 2 | Preprocess text, view before/after comparison |
| Exercise 3 | Build BoW feature matrix, visualise top terms |
| Exercise 4 | Build TF-IDF matrix, compare with BoW |
| Exercise 5 | Train Naive Bayes and Logistic Regression models |
| Exercise 6 | Evaluate models, plot confusion matrices, compare all results |

To use your own dataset, replace `abusive_language_dataset.csv` with a CSV containing two columns: `text` and `label` (0 = non-abusive, 1 = abusive).

---

## 🛠️ Technologies

| Library | Version | Purpose |
|---------|---------|---------|
| `pandas` | ≥ 1.3 | Data loading and manipulation |
| `numpy` | ≥ 1.21 | Numerical operations |
| `scikit-learn` | ≥ 1.0 | Vectorisation, models, evaluation |
| `matplotlib` | ≥ 3.4 | Plotting charts |
| `seaborn` | ≥ 0.11 | Statistical visualisations |
| `jupyter` | ≥ 1.0 | Interactive notebook environment |

> No NLTK or spaCy required — stopwords are sourced from `sklearn`'s built-in list.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

## 🙏 Acknowledgements

- Dataset manually curated for educational purposes  
- Built as part of a Natural Language Processing lab assignment  
- Classification pipeline inspired by standard NLP text classification workflows

---

## 🏠 Home Assignment

The file `Text_Classification_NLP_HomeAssignment.ipynb` is the **home assignment submission** notebook. It covers all three required parts:

- **Part A** — Dataset loading, preprocessing pipeline (lowercase, URL removal, punctuation, stopwords, tokenisation, lemmatisation), BoW and TF-IDF feature matrices with vocabulary stats and class-wise top-term plots
- **Part B** — 80/20 stratified split, training Naive Bayes and Logistic Regression on both BoW and TF-IDF features, prediction generation
- **Part C** — Accuracy / Precision / Recall / F1 for all 4 configurations, annotated confusion matrices (TN/FP/FN/TP), grouped performance bar chart, most discriminative feature plot (LR coefficients), completed comparison table, and 1-page written performance analysis

### Completed Comparison Table

| Feature Method | Classifier | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|---|
| BoW | Naive Bayes | 0.8500 | 0.8889 | 0.8000 | 0.8421 |
| TF-IDF | Naive Bayes | 0.8250 | 0.8824 | 0.7500 | 0.8108 |
| BoW | Logistic Regression | 0.8000 | 0.7500 | 0.9000 | 0.8182 |
| TF-IDF | Logistic Regression | 0.8000 | 0.7500 | 0.9000 | 0.8182 |
