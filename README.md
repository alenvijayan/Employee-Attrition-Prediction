# Employee Attrition Prediction System

## Overview

This project predicts whether an employee is likely to leave the organization using Machine Learning.

The project includes:

- Data Cleaning & Preprocessing
- Exploratory Data Analysis (EDA)
- Power BI Dashboard
- Logistic Regression Model
- Streamlit Web Application

---

## Features

- Employee Attrition Prediction
- Probability of Attrition
- Risk Level Analysis
- HR Recommendations
- Download Prediction Report
- Interactive Streamlit Interface

---

## Technologies Used

- Python
- Streamlit
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Power BI

---

## Machine Learning Models Compared

- Logistic Regression ✅ (Selected)
- Decision Tree
- Random Forest

### Final Model Performance

| Metric | Value |
|--------|--------|
| Train Accuracy | 86.82% |
| Test Accuracy | 87.07% |
| ROC-AUC | 0.7853 |

---

## Project Structure

```
Employee-Attrition-Prediction/
│
├── app.py
├── Employee_Attrition_Prediction.ipynb
├── employee_attrition_model.pkl
├── scaler.pkl
├── label_encoders.pkl
├── target_encoder.pkl
├── selected_features.pkl
├── requirements.txt
└── README.md
```

---

## Run Locally

```bash
pip install -r requirements.txt

streamlit run app.py
```

---

## Dashboard

Power BI Dashboard includes:

- Total Employees
- Attrition Rate
- Department-wise Attrition
- Job Role Analysis
- Work-Life Balance Analysis
- Job Satisfaction Analysis
- Years at Company Trend

---

## Future Improvements

- SHAP Explainability
- Batch Prediction
- PDF Report Generation
- Cloud Deployment

---

Developed by **Alen V**