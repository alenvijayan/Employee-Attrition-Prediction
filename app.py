import streamlit as st
import pandas as pd
import numpy as np
import pickle

# -------------------------------
# PAGE CONFIG
# -------------------------------

st.set_page_config(
    page_title="Employee Attrition Prediction",
    page_icon="👨‍💼",
    layout="wide"
)

# -------------------------------
# LOAD MODEL FILES
# -------------------------------

model = pickle.load(
    open("employee_attrition_model.pkl", "rb")
)

scaler = pickle.load(
    open("scaler.pkl", "rb")
)

label_encoders = pickle.load(
    open("label_encoders.pkl", "rb")
)

target_encoder = pickle.load(
    open("target_encoder.pkl", "rb")
)

selected_features = pickle.load(
    open("selected_features.pkl", "rb")
)

# -------------------------------
# TITLE
# -------------------------------

st.title("👨‍💼 Employee Attrition Prediction System")

st.markdown(
"""
Predict whether an employee is likely to leave the company
using Machine Learning.
"""
)

st.divider()

# -------------------------------
# INPUT FORM
# -------------------------------

col1, col2 = st.columns(2)

with col1:

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=60,
        value=30
    )

    business_travel = st.selectbox(
        "Business Travel",
        label_encoders["BusinessTravel"].classes_
    )

    department = st.selectbox(
        "Department",
        label_encoders["Department"].classes_
    )

    distance = st.number_input(
        "Distance From Home",
        1,
        50,
        5
    )

    education = st.selectbox(
        "Education",
        [1,2,3,4,5]
    )

    education_field = st.selectbox(
        "Education Field",
        label_encoders["EducationField"].classes_
    )

    environment = st.slider(
        "Environment Satisfaction",
        1,
        4,
        3
    )

    gender = st.selectbox(
        "Gender",
        label_encoders["Gender"].classes_
    )

    job_role = st.selectbox(
        "Job Role",
        label_encoders["JobRole"].classes_
    )

with col2:

    job_satisfaction = st.slider(
        "Job Satisfaction",
        1,
        4,
        3
    )

    marital = st.selectbox(
        "Marital Status",
        label_encoders["MaritalStatus"].classes_
    )

    monthly_income = st.number_input(
        "Monthly Income",
        1000,
        50000,
        6000
    )

    companies = st.number_input(
        "Number of Companies Worked",
        0,
        20,
        2
    )

    overtime = st.selectbox(
        "Over Time",
        label_encoders["OverTime"].classes_
    )

    stock = st.selectbox(
        "Stock Option Level",
        [0,1,2,3]
    )

    working_years = st.number_input(
        "Total Working Years",
        0,
        40,
        10
    )

    worklife = st.slider(
        "Work Life Balance",
        1,
        4,
        3
    )

    years_company = st.number_input(
        "Years At Company",
        0,
        40,
        5
    )

predict = st.button(
    "Predict Attrition"
)
# ----------------------------------------------------
# PREDICTION
# ----------------------------------------------------

if predict:

    # Encode categorical values
    business_travel = label_encoders["BusinessTravel"].transform([business_travel])[0]
    department = label_encoders["Department"].transform([department])[0]
    education_field = label_encoders["EducationField"].transform([education_field])[0]
    gender = label_encoders["Gender"].transform([gender])[0]
    job_role = label_encoders["JobRole"].transform([job_role])[0]
    marital = label_encoders["MaritalStatus"].transform([marital])[0]
    overtime = label_encoders["OverTime"].transform([overtime])[0]

    # Create DataFrame
    input_data = pd.DataFrame({

        "Age":[age],
        "BusinessTravel":[business_travel],
        "Department":[department],
        "DistanceFromHome":[distance],
        "Education":[education],
        "EducationField":[education_field],
        "EnvironmentSatisfaction":[environment],
        "Gender":[gender],
        "JobRole":[job_role],
        "JobSatisfaction":[job_satisfaction],
        "MaritalStatus":[marital],
        "MonthlyIncome":[monthly_income],
        "NumCompaniesWorked":[companies],
        "OverTime":[overtime],
        "StockOptionLevel":[stock],
        "TotalWorkingYears":[working_years],
        "WorkLifeBalance":[worklife],
        "YearsAtCompany":[years_company]

    })

    # Ensure correct feature order
    input_data = input_data[selected_features]

    # Scale
    input_scaled = scaler.transform(input_data)

    # Prediction
    prediction = model.predict(input_scaled)[0]

    probability = model.predict_proba(input_scaled)[0]

    leave_probability = probability[1] * 100

    stay_probability = probability[0] * 100

    st.divider()

    st.subheader("Prediction Result")

    col1, col2 = st.columns(2)

    with col1:

        if prediction == 1:

            st.error("Employee is likely to Leave")

        else:

            st.success("Employee is likely to Stay")

    with col2:

        st.metric(
            "Probability of Attrition",
            f"{leave_probability:.2f}%"
        )
    # ---------------------------------------
    # Risk Level
    # ---------------------------------------

    if leave_probability < 30:
        risk = "🟢 LOW"
        color = "green"

    elif leave_probability < 70:
        risk = "🟡 MEDIUM"
        color = "orange"

    else:
        risk = "🔴 HIGH"
        color = "red"

    st.markdown("---")

    st.subheader("Employee Attrition Analysis")

    metric1, metric2, metric3 = st.columns(3)

    with metric1:

        st.metric(
            "Stay Probability",
            f"{stay_probability:.2f}%"
        )

    with metric2:

        st.metric(
            "Leave Probability",
            f"{leave_probability:.2f}%"
        )

    with metric3:

        st.markdown(
            f"""
            <h3 style='color:{color};'>
            {risk}
            </h3>
            """,
            unsafe_allow_html=True
        )

    st.progress(leave_probability/100)

    # ---------------------------------------
    # Employee Summary
    # ---------------------------------------

    st.markdown("---")

    st.subheader("Employee Summary")

    summary = pd.DataFrame({

        "Feature":[

            "Age",
            "Department",
            "Job Role",
            "Monthly Income",
            "Years at Company",
            "Total Working Years",
            "Work Life Balance",
            "Job Satisfaction",
            "OverTime"

        ],

        "Value":[

            age,
            department,
            job_role,
            monthly_income,
            years_company,
            working_years,
            worklife,
            job_satisfaction,
            overtime

        ]

    })

    st.dataframe(
        summary,
        use_container_width=True
    )

    # ---------------------------------------
    # HR Recommendations
    # ---------------------------------------

    st.markdown("---")

    st.subheader("HR Recommendations")

    if prediction == 1:

        st.error(
            "High possibility of employee attrition."
        )

        recommendations = []

        if overtime == label_encoders["OverTime"].transform(["Yes"])[0]:
            recommendations.append(
                "• Reduce overtime whenever possible."
            )

        if worklife <= 2:
            recommendations.append(
                "• Improve work-life balance."
            )

        if job_satisfaction <= 2:
            recommendations.append(
                "• Conduct job satisfaction discussions."
            )

        if years_company < 3:
            recommendations.append(
                "• Provide mentoring and onboarding support."
            )

        if monthly_income < 5000:
            recommendations.append(
                "• Review compensation and benefits."
            )

        if len(recommendations) == 0:

            recommendations.append(
                "• Schedule a one-on-one meeting with HR."
            )

        for item in recommendations:

            st.write(item)

    else:

        st.success(
            "Employee appears to have a low attrition risk."
        )

        st.write("• Continue employee engagement.")
        st.write("• Maintain career development opportunities.")
        st.write("• Recognize good performance.")
        st.write("• Continue learning and development programs.")
    # ---------------------------------------
    # Download Prediction Report
    # ---------------------------------------

    st.markdown("---")

    report = pd.DataFrame({

        "Prediction":[
            "Likely to Leave" if prediction==1 else "Likely to Stay"
        ],

        "Leave Probability (%)":[
            round(leave_probability,2)
        ],

        "Stay Probability (%)":[
            round(stay_probability,2)
        ],

        "Risk Level":[
            risk
        ]

    })

    csv = report.to_csv(index=False).encode("utf-8")

    st.download_button(

        label="📥 Download Prediction Report",

        data=csv,

        file_name="Employee_Attrition_Report.csv",

        mime="text/csv"

    )

# ---------------------------------------
# SIDEBAR
# ---------------------------------------

st.sidebar.title("Employee Attrition Prediction")

st.sidebar.markdown("---")

st.sidebar.info(
"""
This application predicts whether an employee is likely to leave the organization using a Machine Learning model.

### Model Used
- Logistic Regression

### Test Accuracy
87.07%

### Features Used
18 Important HR Features

### Developed Using
- Python
- Scikit-Learn
- Streamlit
"""
)

st.sidebar.markdown("---")

st.sidebar.success(
"Built for HR Analytics & Employee Retention."
)

# ---------------------------------------
# FOOTER
# ---------------------------------------

st.markdown("---")

st.markdown(
"""
<div style='text-align:center'>

Employee Attrition Prediction System

Developed using Streamlit & Machine Learning

</div>
""",
unsafe_allow_html=True
)