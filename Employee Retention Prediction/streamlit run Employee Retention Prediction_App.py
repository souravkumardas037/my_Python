# -*- coding: utf-8 -*-
"""
Created on Thu Aug 13 15:40:37 2026

@author: ADMIN
"""
import streamlit as st
import pandas as pd
import joblib

# Load model and training columns
model = joblib.load("employee_retention_model.pkl")
columns = joblib.load("employee_retention_columns.pkl")

st.title("Employee Retention Prediction")

# User inputs
city = st.text_input("City", "city_103")
city_index = st.number_input("City Development Index", 0.0, 1.0, 0.7)
gender = st.selectbox("Gender", ["Male", "Female", "Other", "Unknown"])
relevant_exp = st.selectbox("Relevant Experience", ["Has relevent experience", "No relevent experience"])
enrolled = st.selectbox("University Enrollment", ["no_enrollment", "Full time course", "Part time course"])
education = st.selectbox("Education Level", ["Graduate", "Masters", "Phd", "High School", "Primary School"])
major = st.selectbox("Major Discipline", ["STEM", "Business Degree", "Arts", "Humanities", "Other", "Unknown"])
experience = st.number_input("Experience (Years)", 0, 21, 5)
company_size = st.selectbox("Company Size", ["1-9", "10-49", "50-99", "100-500", "500-999", "1000-4999", "5000-9999", "10000+", "Unknown"])
company_type = st.selectbox("Company Type", ["Private Ltd", "Public Sector", "NGO", "Early Stage Startup", "Funded Startup", "Other", "Unknown"])
last_job = st.number_input("Last New Job (Years)", 0, 5, 1)
training = st.number_input("Training Hours", 0, 500, 50)

if st.button("Predict"):

    data = pd.DataFrame([{
        "city": city,
        "city_development_index": city_index,
        "gender": gender,
        "relevent_experience": relevant_exp,
        "enrolled_university": enrolled,
        "education_level": education,
        "major_discipline": major,
        "experience": experience,
        "company_size": company_size,
        "company_type": company_type,
        "last_new_job": last_job,
        "training_hours": training
    }])

    # One-hot encoding and column alignment
    data = pd.get_dummies(data, drop_first=True)
    data = data.reindex(columns=columns, fill_value=0)

    prediction = model.predict(data)[0]
    probability = model.predict_proba(data)[0][1]

    if prediction == 1:
        st.error(f"Employee is likely to look for a new job. Probability: {probability:.2%}")
    else:
        st.success(f"Employee is unlikely to look for a new job. Probability: {probability:.2%}")

