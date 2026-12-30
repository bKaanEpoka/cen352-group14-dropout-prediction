# 🎓 Student Dropout Risk Predictor

**CEN 352 – Group 14** · Epoka University

A machine learning web app that predicts whether a student is **Safe**, at **Risk**, or likely to **Drop** out, based on academic, personal and financial information.

🔗 **Live app:** https://cen352-group14-dropout-prediction-6i97v2zjosnxnwdudvkjey.streamlit.app

---

## Project overview

This project was built for the Kaggle competition **CEN 352 – [SWE] Student Performance and Dropout Challenge** (classification task).

| | |
|---|---|
| **Task** | Multi-class classification: 0 = Drop, 1 = Risk, 2 = Safe |
| **Metric** | Macro F1 score |
| **Validation** | 5-fold Stratified K-Fold |
| **Final model** | 50/50 average of LightGBM and XGBoost probabilities |
| **Baseline** | Logistic Regression, macro F1 = 0.8309 |
| **Kaggle score (public leaderboard)** | 0.87433 macro F1 (rank 7, as of 30 Dec 2026) |

## Pipeline

1. **Data cleaning:** removed duplicate rows (train only), dropped `student_id` and `student_name`, fixed inconsistent text (e.g. gender casing), handled outliers.
2. **Feature engineering:** added combined features:
   - `cgpa_x_attendance`
   - `quiz_per_study_hour`
   - `academic_score`
   - `job_low_study` (part-time job + low study hours)
3. **Encoding:** two-value text columns mapped to 0/1, `department` one-hot encoded (33 features in total).
4. **Modeling:** compared several classifiers with the same 5 folds; the best were LightGBM and XGBoost.
5. **Deployment:** the saved models are loaded by a Streamlit app.

## Repository structure

```
├── app.py                  # Streamlit web app
├── requirements.txt        # Python packages (versions match the Kaggle training environment)
├── models/
│   ├── lgbm_final.pkl      # trained LightGBM model
│   ├── xgb_final.pkl       # trained XGBoost model
│   └── feature_columns.pkl # feature order the models expect
└── src/
    └── preprocessing.py    # prepare_features(), same feature engineering as the notebook
```

## Run locally

Requires **Python 3.13**.

```bash
git clone https://github.com/bKaanEpoka/cen352-group14-dropout-prediction.git
cd cen352-group14-dropout-prediction
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`.

## Team

| Member | Role |
|---|---|
| Levisa Hajdari | Data & preprocessing: EDA, cleaning, feature engineering, cross-validation setup |
| Ajla Alcani | Modeling & Kaggle: class imbalance, model comparison, submissions, model export |
| Betül Kaan | App, GitHub & presentation: repository, Streamlit app, deployment, slides |
