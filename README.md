# Naive Bayes Classifier (From Scratch in Python)

[![Python](https://img.shields.io/badge/Python-3.10%2B-2563EB)](https://www.python.org/)
[![Dependencies](https://img.shields.io/badge/Core%20Dependencies-Zero%20(Stdlib%20Only)-0F766E)](#installation--quick-start)
[![Accuracy](https://img.shields.io/badge/Heart%20Disease%20Test%20Acc-90.74%25%20%7C%20AUC%200.954-0F766E)](#benchmark-results-statlog-heart-disease)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A lightweight, **zero-dependency Python implementation of a mixed-feature Naive Bayes classifier** built purely with Python's standard library (`math`, `statistics`). Supports **both nominal (categorical) and continuous (numerical) features** using Laplace-smoothed categorical likelihoods paired with either **Gaussian density estimation** or **equal-width histogram discretization**.

---

## Table of Contents

1. [Mathematical Formulation](#mathematical-formulation)
2. [Benchmark Results: Statlog Heart Disease](#benchmark-results-statlog-heart-disease)
3. [Installation & Quick Start](#installation--quick-start)
4. [Repository Structure](#repository-structure)
5. [License](#license)

---

## Mathematical Formulation

Given a feature vector $\mathbf{x} = (x_1, \dots, x_d)$ and class label $y \in \mathcal{C}$, the Naive Bayes posterior probability is:

$$P(Y = c \mid \mathbf{x}) = \frac{P(Y = c)\prod_{j=1}^{d} P(X_j = x_j \mid Y = c)}{\sum_{c' \in \mathcal{C}} P(Y = c')\prod_{j=1}^{d} P(X_j = x_j \mid Y = c')}$$

- **Nominal features** (Laplace / add-one smoothing over $K_j$ distinct categories):
  $$P(X_j = v \mid Y = c) = \frac{N_{c,\, x_j = v} + 1}{N_c + K_j}$$
- **Continuous features — Mode 1 (`gaussian`, default)**:
  $$p(x_j \mid Y = c) = \frac{1}{\sqrt{2\pi\,\sigma_{c,j}^2}}\exp\!\left(-\frac{(x_j - \mu_{c,j})^2}{2\sigma_{c,j}^2}\right)$$
- **Continuous features — Mode 2 (`discretize`)**:
  Partitions each continuous feature range into `numBins` equal-width bins with Laplace smoothing $(N_{c,\, b} + 1) / (N_c + B)$.

---

## Benchmark Results: Statlog Heart Disease

Evaluated on the **Statlog Heart Disease** benchmark (`216` training cases, `54` held-out test cases, `13` mixed nominal + continuous clinical features defined in `heart_name.txt`):

| Continuous Feature Mode | Test Accuracy | Precision | Recall | F1 Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Gaussian PDF** (`continuousProcessing='gaussian'`) | **`90.74%`** | **`90.91%`** | **`86.96%`** | **`88.89%`** | **`0.9537`** |
| **Equal-Width Discretization** (`numBins=10`) | `87.04%` | `86.36%` | `82.61%` | `84.44%` | `0.9425` |
| **Equal-Width Discretization** (`numBins=500`) | `81.48%` | `88.24%` | `65.22%` | `75.00%` | `0.9411` |

![Naive Bayes Statlog Heart Disease Evaluation](docs/naive_bayes_evaluation.png)

### Sample Predictions (First 5 Held-Out Test Cases, Gaussian Mode)

| Test Case | $P(\text{Heart Disease} \mid \mathbf{x})$ | Prediction | Ground Truth |
| :---: | :---: | :---: | :---: |
| `1` | `0.001984` | No heart disease | No heart disease |
| `2` | `0.999579` | Heart disease | Heart disease |
| `3` | `0.000990` | No heart disease | No heart disease |
| `4` | `0.993271` | Heart disease | Heart disease |
| `5` | `0.772412` | Heart disease | Heart disease |

---

## Installation & Quick Start

The classifier uses **only Python's standard library** — no `pip install` needed to run the benchmark:

```bash
git clone https://github.com/nfeng2022/Naive-Bayes-Classifier.git
cd Naive-Bayes-Classifier

python main_script.py
```

### Python API Quick Start

```python
from naive_bayes import naive_bayes

clf = naive_bayes()
clf.continuousProcessing = "gaussian"  # or "discretize"
clf.load_dataset("heart_name.txt", "heart_training_data.txt", "heart_testing_data.txt", delimiter=" ")

metrics = clf.evaluate()
print(f"Test Accuracy: {100 * metrics['accuracy']:.2f}% | ROC-AUC: {metrics['auc']:.4f}")
```

### Run Unit Tests

```bash
pip install -r requirements.txt
pytest -v tests/
```

---

## Repository Structure

```text
Naive-Bayes-Classifier/
├── naive_bayes.py              # Zero-dependency Naive Bayes classifier (Gaussian & discretized)
├── main_script.py              # Benchmark script comparing Gaussian vs. discretized modes
├── heart_name.txt              # Feature schema for Statlog Heart Disease (13 features)
├── heart_training_data.txt     # Training split (216 clinical records)
├── heart_testing_data.txt      # Held-out test split (54 clinical records)
├── docs/
│   ├── naive_bayes_evaluation.png   # ROC curves, confusion matrix & posterior separation plot
│   └── generate_evaluation_plot.py  # Reproducible evaluation figure generator
├── tests/
│   └── test_naive_bayes.py     # Pytest verification suite
├── requirements.txt
├── LICENSE
└── README.md
```

---

## License

This project is released under the [MIT License](LICENSE).
