# 🫀 Heart Disease Prediction: End-to-End Machine Learning

![Python](https://img.shields.io/badge/Python-3.12-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E)
![XGBoost](https://img.shields.io/badge/XGBoost-Boosting-337AB7)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-FF0D57)
![Streamlit](https://img.shields.io/badge/Streamlit-Live%20App-FF4B4B)
![License](https://img.shields.io/badge/License-MIT-green)

### 🌐 [Try the Live App →](https://rishika-heart-predictor.streamlit.app/)

A complete machine learning pipeline that predicts the presence of heart disease from 13 clinical features, using the Cleveland Heart Disease Dataset. The project covers exploratory analysis, preprocessing, a comparison of traditional ML models and a neural network, hyperparameter tuning, class-imbalance handling with SMOTE, SHAP explainability, and a deployed Streamlit web app.

> ⚠️ **Educational project only.** This is not a medical tool and must not be used for diagnosis.

---

## 🎯 Highlights

- **5 model families compared:** Logistic Regression, Random Forest, XGBoost, SVM and a Multi-Layer Perceptron (MLP)
- **Hyperparameter tuning:** GridSearchCV with 5-fold cross-validation, optimised on ROC-AUC
- **Class imbalance handled with SMOTE:** Random Forest recall rose from **41.18% to 64.71%** (+23.5 percentage points)
- **Best balanced model:** Random Forest + SMOTE, with **86.89% accuracy** and **94.12% ROC-AUC**
- **Explainable:** SHAP analysis for both global feature importance and individual patient predictions
- **Deployed:** an interactive Streamlit app where anyone can enter patient values and get a risk prediction

---

## 📊 Results

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 85.25% | 90.00% | 52.94% | 66.67% | 92.51% |
| Random Forest | 81.97% | 87.50% | 41.18% | 56.00% | 94.39% |
| XGBoost | 81.97% | 80.00% | 47.06% | 59.26% | 91.18% |
| SVM | 85.25% | 90.00% | 52.94% | 66.67% | 90.24% |
| MLP (baseline) | 83.61% | 88.89% | 47.06% | 61.54% | 91.84% |
| XGBoost + SMOTE | 85.25% | 78.57% | 64.71% | 70.97% | 92.45% |
| **Random Forest + SMOTE ⭐** | **86.89%** | **84.62%** | **64.71%** | **73.33%** | **94.12%** |
| MLP + SMOTE | 83.61% | 65.22% | **88.24%** | **75.00%** | 90.91% |

**Choosing a model:** Random Forest + SMOTE gives the best overall balance of accuracy and ROC-AUC. MLP + SMOTE catches the most true cases (88.24% recall) but raises more false alarms. In a medical screening context, missing a real case is usually costlier than a false alarm, so this trade-off matters.

<p align="center">
  <img src="outputs/figures/all_models_roc.png" width="48%" alt="ROC curves for all models">
  <img src="outputs/figures/full_comparison_heatmap.png" width="48%" alt="Model comparison heatmap">
</p>

---

## 🔍 Explainability (SHAP)

SHAP shows *why* the model makes each prediction, not just *what* it predicts.

<p align="center">
  <img src="outputs/figures/shap_summary.png" width="48%" alt="SHAP summary plot">
  <img src="outputs/figures/shap_waterfall_high.png" width="48%" alt="SHAP waterfall for a high-risk patient">
</p>

**Top predictors (confirmed by SHAP):** `oldpeak` (ST depression), `ca` (number of major vessels) and `thal` (thalassemia).

---

## 🔬 Methodology

1. **Data:** Cleveland Heart Disease Dataset, 303 patients, 13 clinical features and a binary target
2. **Quality checks:** data types, missing values, duplicates and class balance
3. **EDA:** distributions, correlations and key clinical features
4. **Preprocessing:** encoded categorical features, stratified 80/20 train/test split, StandardScaler fitted on training data only to avoid leakage
5. **Modelling:** 4 traditional ML models plus an MLP neural network, each evaluated with 5-fold cross-validation
6. **Tuning:** GridSearchCV on Random Forest, XGBoost and the MLP
7. **Balancing:** SMOTE applied to the training set only
8. **Explainability:** SHAP global and per-patient explanations
9. **Deployment:** Streamlit web app

---

## 📈 Key Insights

- **Handling class imbalance mattered most.** SMOTE produced the biggest recall gains of any technique.
- **Simple models compete well.** Logistic Regression matched or beat more complex models on accuracy.
- **Accuracy alone is misleading in healthcare.** Recall and ROC-AUC tell you far more about how well a model catches real cases.

---

## 📁 Project Structure

```
heart-disease-prediction-ml/
├── app/
│   └── streamlit_app.py          # Interactive web app
├── models/                       # Saved trained models and scaler
├── notebooks/
│   └── heart_disease_full_pipeline.ipynb
├── outputs/
│   ├── figures/                  # ROC curves, SHAP plots, heatmaps
│   └── *.csv                     # Model comparison results
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

```bash
git clone https://github.com/rishikaevenjalin-bit/heart-disease-prediction-ml.git
cd heart-disease-prediction-ml
pip install -r requirements.txt

# Explore the full pipeline
jupyter notebook notebooks/heart_disease_full_pipeline.ipynb

# Run the web app locally
streamlit run app/streamlit_app.py
```

---

## ⚠️ Limitations

- **Small dataset** (303 patients) limits how well results generalise
- **Single source:** data from one clinical population
- **Educational only:** not validated for clinical use

---

## 🛠️ Tech Stack

Python 3.12 · pandas · NumPy · scikit-learn · XGBoost · imbalanced-learn (SMOTE) · SHAP · Matplotlib · Seaborn · Streamlit

---

## 👩‍💻 Author

**Rishika Evenjalin Silva**, final-year BSc (Hons) Data Science, London Metropolitan University

🌐 [Portfolio](https://rishikasilva.vercel.app) · 💼 [LinkedIn](https://www.linkedin.com/in/rishika-evenjalin-silva-9352ab320/) · 💻 [GitHub](https://github.com/rishikaevenjalin-bit)

## 📄 License

MIT

## 📄 License

MIT
