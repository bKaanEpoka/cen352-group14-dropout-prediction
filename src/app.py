import os
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Make src/ importable
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from preprocessing import prepare_features  # noqa: E402

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
CLASS_NAMES = {0: "Drop", 1: "Risk", 2: "Safe"}
CLASS_COLORS = {0: "red", 1: "orange", 2: "green"}

st.set_page_config(page_title="Student Dropout Predictor", page_icon="🎓")


@st.cache_resource
def load_models():
    lgbm = joblib.load(os.path.join(MODEL_DIR, "lgbm_final.pkl"))
    xgb = joblib.load(os.path.join(MODEL_DIR, "xgb_final.pkl"))
    cols = joblib.load(os.path.join(MODEL_DIR, "feature_columns.pkl"))
    return lgbm, xgb, cols


try:
    lgbm_model, xgb_model, feature_columns = load_models()
except Exception as e:
    st.error(f"Could not load the models: {e}")
    st.stop()

# Department options come straight from the training columns
DEPARTMENTS = sorted(c.replace("department_", "") for c in feature_columns
                     if c.startswith("department_"))

st.title("🎓 Student Dropout Risk Predictor")
st.write("CEN 352 – Group 14. Enter a student's details to predict "
         "whether they are **Safe**, at **Risk**, or likely to **Drop** out.")

with st.form("student_form"):
    st.subheader("Personal")
    c1, c2 = st.columns(2)
    age = c1.number_input("Age", min_value=15, max_value=60, value=21)
    gender = c2.selectbox("Gender", ["Female", "Male"])
    residence_type = c1.selectbox("Residence type", ["Urban", "Rural"])
    # Raw data stores this as a level from 1 to 5
    parents_education_level = c2.select_slider(
        "Parents' education level (1 = lowest, 5 = highest)",
        options=[1, 2, 3, 4, 5], value=2)

    st.subheader("Academic")
    c1, c2 = st.columns(2)
    department = c1.selectbox("Department", DEPARTMENTS)
    semester_number = c2.number_input("Semester number", min_value=1, max_value=12, value=3)
    cgpa = c1.number_input("CGPA (0–4)", min_value=0.0, max_value=4.0, value=3.0, step=0.01)
    attendance_percentage = c2.slider("Attendance (%)", 0, 100, 80)
    assignments_submitted = c1.number_input("Assignments submitted (0–10)",
                                            min_value=0, max_value=10, value=8)
    quiz_marks_per_semester = c2.slider("Quiz marks per semester (0–100)", 0, 100, 70)
    study_hours_per_week = c1.number_input("Study hours per week",
                                           min_value=0.0, max_value=80.0, value=12.0)

    st.subheader("Financial & activities")
    c1, c2 = st.columns(2)
    tuition_fee_pkr = c1.number_input("Tuition fee (PKR)", min_value=0,
                                      max_value=5_000_000, value=150_000, step=5_000)
    part_time_job = c2.selectbox("Part-time job", ["No", "Yes"])
    participation = c1.selectbox("Extracurricular activities", ["No", "Yes"])

    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    raw = pd.DataFrame([{
        "age": age,
        "gender": gender,
        "semester_number": semester_number,
        "participation_in_extracurricular_activities": participation,
        "attendance_percentage": attendance_percentage,
        "tuition_fee_pkr": tuition_fee_pkr,
        "part_time_job": part_time_job,
        "study_hours_per_week": study_hours_per_week,
        "residence_type": residence_type,
        "parents_education_level": parents_education_level,
        "cgpa": cgpa,
        "assignments_submitted": assignments_submitted,
        "quiz_marks_per_semester": quiz_marks_per_semester,
        "department": department,
    }])

    try:
        X = prepare_features(raw).reindex(columns=feature_columns, fill_value=0)
        proba = (lgbm_model.predict_proba(X) + xgb_model.predict_proba(X)) / 2
        proba = proba[0]
        pred = int(np.argmax(proba))
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        st.stop()

    label = CLASS_NAMES[pred]
    st.markdown(f"## Prediction: :{CLASS_COLORS[pred]}[{label}]")

    st.write("Probability for each class:")
    for cls, name in CLASS_NAMES.items():
        st.progress(float(proba[cls]), text=f"{name}: {proba[cls]:.0%}")

st.caption("Model: average of LightGBM and XGBoost (50/50).")
