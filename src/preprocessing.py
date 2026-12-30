import pandas as pd


def prepare_features(df):
    """Turn cleaned student data into the numeric features the models expect.

    Copied from the team's Kaggle notebook (CEN352_Group14).
    After calling it, reindex to the saved feature_columns so the
    column order matches the trained models.
    """
    df = df.copy()

    # New combined features
    df['cgpa_x_attendance'] = df['cgpa'] * df['attendance_percentage'] / 100
    df['quiz_per_study_hour'] = df['quiz_marks_per_semester'] / (df['study_hours_per_week'] + 1)
    df['academic_score'] = (df['cgpa'] / 4 + df['attendance_percentage'] / 100
                            + df['assignments_submitted'] / 10
                            + df['quiz_marks_per_semester'] / 100) / 4
    df['job_low_study'] = ((df['part_time_job'] == 'Yes')
                           & (df['study_hours_per_week'] < 10)).astype(int)

    # Two-value text columns -> 0/1
    df['gender'] = df['gender'].map({'Female': 0, 'Male': 1})
    df['residence_type'] = df['residence_type'].map({'Rural': 0, 'Urban': 1})
    for col in ['part_time_job', 'participation_in_extracurricular_activities']:
        df[col] = df[col].map({'No': 0, 'Yes': 1})

    # Department -> one column per department
    return pd.get_dummies(df, columns=['department'], dtype=int)
