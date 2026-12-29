# 🚗 Predicting Insurance Claim Risk Using Machine Learning

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white) ![XGBoost](https://img.shields.io/badge/XGBoost-337AB7) ![SHAP](https://img.shields.io/badge/SHAP-explainability-8A2BE2) ![imbalanced-learn](https://img.shields.io/badge/imbalanced--learn-SMOTE-2E8B57)

A full machine learning pipeline that predicts whether a driver will file an insurance claim, built on the **Porto Seguro Safe Driver** dataset from Kaggle.

Team project for **DAT405 Machine Learning** (Ajman University, Spring 2026).

## 🔍 Pipeline

1. **Exploratory data analysis** — class imbalance, missing values, feature types, correlations
2. **Preprocessing** — sentinel missing values (`-1`) replaced and imputed, low-quality features dropped, categorical encoding, train/validation/test split
3. **Class imbalance** — handled with SMOTE; evaluation focused on ROC-AUC rather than accuracy
4. **Feature engineering** — new features tested one by one in an ablation study
5. **Models** — Logistic Regression, Random Forest and XGBoost, tuned with cross-validated search
6. **Interpretability** — feature importance, logistic regression coefficients and SHAP

A 100,000-row sample of the dataset (57 features, binary target) is used.

## 📊 Results (test set)

| Model | Accuracy | ROC-AUC | Recall (claims) |
|-------|----------|---------|-----------------|
| Logistic Regression | 0.920 | 0.561 | 7.7% |
| Random Forest | **0.956** | 0.566 | 0.7% |
| **XGBoost** 🏆 | 0.786 | **0.573** | **28.5%** |

![ROC curves for the three models on the test set](images/roc-curves.png)

**What we learned**

- XGBoost is the recommended model: it has the best ROC-AUC and catches far more real claimants, which matters more here than raw accuracy.
- High accuracy is misleading on this dataset — Random Forest scores 95.6% while almost always predicting "no claim".
- Cross-validation AUC (about 0.87–0.94) was much higher than test AUC (about 0.56–0.58), a sign of overfitting to the SMOTE-augmented training data.
- Engineered features helped every model; the best one added +0.04 AUC for XGBoost.

## 📁 Contents

- [`insurance_claim_risk_prediction.ipynb`](insurance_claim_risk_prediction.ipynb) — the notebook, including the experiment log

## ▶️ Running it

Open the notebook in Google Colab or Jupyter, download the dataset from the [Kaggle competition page](https://www.kaggle.com/c/porto-seguro-safe-driver-prediction), and install the extra libraries:

```bash
pip install xgboost imbalanced-learn shap
```

## 🔗 Related

- [Machine Learning labs](https://github.com/okhkula/Machine-Learning---labs-)

## 📄 License

See [LICENSE](LICENSE).
