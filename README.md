# 🍷 Wine Quality Classification (SVM + Model Comparison)

A supervised learning project that classifies wine samples into **low / medium / high**
quality categories from four physicochemical measurements, using a Support Vector
Machine as the primary model, benchmarked against Logistic Regression, KNN,
Random Forest, and Gradient Boosting.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit--learn](https://img.shields.io/badge/scikit--learn-1.4%2B-orange)
![License](https://img.shields.io/badge/license-MIT-green)

---

## 📌 Project Overview

| | |
|---|---|
| **Task** | Multi-class classification (3 classes: low / medium / high) |
| **Data** | 1,000 samples, 4 numeric features |
| **Primary model** | Support Vector Machine (RBF kernel), tuned with `GridSearchCV` |
| **Also compared** | Logistic Regression, KNN, Random Forest, Gradient Boosting |
| **Validation** | 5-fold stratified cross-validation + held-out test set |
| **Metrics** | Accuracy, Precision, Recall, F1 (macro-averaged) |

## 📂 Repository Structure

```
.
├── svm_wine_quality_improved.ipynb   # Main analysis notebook (EDA → modeling → evaluation)
├── wine_quality_classification.csv   # Dataset
├── wine_quality_model.joblib         # Saved, trained pipeline (scaler + best model)
├── requirements.txt                  # Python dependencies
├── images/                           # Exported charts (used in this README)
└── README.md
```

## 🚀 Getting Started

```bash
git clone <your-repo-url>
cd <your-repo-folder>
pip install -r requirements.txt
jupyter notebook svm_wine_quality_improved.ipynb
```

Or load the trained model directly for inference:

```python
import joblib
import pandas as pd

model = joblib.load("wine_quality_model.joblib")
sample = pd.DataFrame([{
    "fixed_acidity": 9.3,
    "residual_sugar": 6.4,
    "alcohol": 13.6,
    "density": 1.0005,
}])
print(model.predict(sample))  # -> 'high' / 'medium' / 'low'
```

## 🔍 What's in the notebook

1. **EDA** — class balance, feature distributions, correlation heatmap, pairplots.
2. **Signal check** — mutual information between each feature and the label
   (see [Key Finding](#-key-finding-please-read) below).
3. **Preprocessing** — stratified train/test split, `StandardScaler`.
4. **Baseline model** — the original RBF-SVM (`C=10`) reproduced for comparison.
5. **Model comparison** — 5 classifiers scored with 5-fold cross-validation
   (accuracy, precision, recall, F1).
6. **Hyperparameter tuning** — `GridSearchCV` over SVM and Random Forest.
7. **Final evaluation** — classification report, confusion matrix, one-vs-rest
   ROC curves for the tuned model.
8. **Feature importance** — model-based or permutation importance.
9. **Model persistence** — trained pipeline saved with `joblib`.

## 📊 Sample Visuals

<table>
<tr>
<td><img src="images/class_distribution.png" width="380"></td>
<td><img src="images/correlation_heatmap.png" width="380"></td>
</tr>
<tr>
<td><img src="images/model_comparison.png" width="380"></td>
<td><img src="images/confusion_matrix.png" width="380"></td>
</tr>
</table>

## ⚠️ Key Finding (please read)

A mutual-information analysis (Section 4 of the notebook) shows that the four
available features (`fixed_acidity`, `residual_sugar`, `alcohol`, `density`)
carry **very little statistical signal** about `quality_label` in this
dataset — per-class feature means are nearly identical, and every model
tested (including a fully tuned SVM) lands close to the random-guess baseline
of ~33% accuracy for this balanced 3-class problem. ROC AUC values near 0.5
confirm the same conclusion from a different angle.

**This is treated as a finding, not a bug.** Rather than over-tuning to chase
a misleadingly high number, the notebook documents this limitation explicitly
and lists concrete next steps (e.g. using a richer feature set such as the
11-feature UCI Wine Quality dataset) to genuinely improve performance. See
Section 12 (Conclusions) in the notebook for details.

## 🛠️ Possible Extensions

- Swap in the full UCI Wine Quality dataset (11 physicochemical features) for
  a stronger signal-to-noise ratio.
- Add SHAP-based explainability for the final model.
- Wrap the trained pipeline in a small Flask/FastAPI or Streamlit demo app.
- Add unit tests (`pytest`) for the preprocessing/prediction functions.

## 📄 License

This project is released under the MIT License — feel free to use and adapt it.
