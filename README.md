# TP-ANAD: Multivariate Statistical Analysis of the ISOLET Dataset

A comparative study of descriptive and predictive discriminant methods applied to spoken letter recognition.

## Overview

The goal is to analyze the acoustic features of spoken English letters (A to Z), identify what separates the classes, and compare several multivariate methods:

- **AFD** (Analyse Factorielle Discriminante): supervised axes that best separate the classes
- **ACP** (Analyse en Composantes Principales): unsupervised axes that capture the most variance
- **LDA** and **QDA** (Linear and Quadratic Discriminant Analysis): classification of the spoken letter

## Dataset

[ISOLET](https://archive.ics.uci.edu/dataset/54/isolet), from the UCI Machine Learning Repository.

| Property | Value |
|---|---|
| Observations | 7,797 |
| Features | 617 numerical |
| Classes | 26 (letters A to Z) |
| Training set | 6,238 (`isolet1+2+3+4.data`) |
| Test set | 1,559 (`isolet5.data`) |
| Missing values / duplicates | None |

## Project Structure

```text
tp-anad/
├── data/
│   ├── raw/                     # Original ISOLET files
│   └── processed/               # Merged dataset (isolet_clean.csv)
├── notebooks/
│   └── 01_AFD_ACP.ipynb         # Exploration, AFD and ACP
├── src/
│   ├── complement_afd_acp.py    # Additional AFD/ACP results
│   └── lda_qda.py               # LDA and QDA classification
├── results/
│   ├── afd/
│   ├── acp/
│   └── lda_qda/
├── requirements.txt
└── README.md
```

## Installation

Requires Python 3.11 or later.

```bash
git clone https://github.com/AbidAridj/tp-anad.git
cd tp-anad
python -m venv .venv
```

Activate the environment:

```bash
# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Usage

1. Run the AFD and ACP analysis by opening the notebook and executing all cells:

   ```bash
   jupyter notebook notebooks/01_AFD_ACP.ipynb
   ```

2. Generate the additional AFD and ACP results:

   ```bash
   python src/complement_afd_acp.py
   ```

3. Train and evaluate the LDA and QDA classifiers:

   ```bash
   python src/lda_qda.py
   ```

All outputs are saved in `results/`.

## Methodology

For classification, features are standardized and reduced with PCA before applying LDA or QDA. The number of components is selected by 5-fold cross-validation on the training set only, without shuffling. Standardization and PCA are fitted on training data only, which prevents data leakage. The final evaluation uses the official UCI test set.

## Results

### AFD vs. ACP

| Method | Axis 1 | Axis 2 | Total |
|---|---|---|---|
| AFD (share of discriminant power) | 27.9% | 17.6% | 45.5% |
| ACP (share of total variance) | 19.4% | 8.8% | 28.2% |

The two percentages measure different quantities, so they are not directly comparable. ACP needs 49 components to explain 80% of the variance and 114 to explain 90%.

### Classification (test set)

| Model | PCA components | Train accuracy | Test accuracy | Macro F1 |
|---|---|---|---|---|
| **LDA** | 150 | 94.9% | **93.6%** | **93.6%** |
| QDA | 50 | 99.4% | 93.2% | 93.2% |

LDA performs slightly better on the test set. QDA has a larger gap between training and test accuracy, which suggests more overfitting.

The most frequent confusions are between acoustically similar letters, such as **M/N** and **B/V** for both models.

## Technologies

Python, NumPy, pandas, scikit-learn, Matplotlib, Seaborn, Jupyter.