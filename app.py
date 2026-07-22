import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Loan Default Predictor", page_icon="💰")

@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

model = load_model()

st.title("💰 Loan Default Risk Predictor")
st.write("Enter applicant details to estimate the probability of default.")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=18, max_value=100, value=35)
    income = st.number_input("Income ($/yr)", min_value=0, value=60000, step=1000)
    loan_amount = st.number_input("Loan Amount ($)", min_value=0, value=50000, step=1000)
    credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=650)
    months_employed = st.number_input("Months Employed", min_value=0, value=36)
    num_credit_lines = st.number_input("Number of Credit Lines", min_value=0, value=3)
    interest_rate = st.number_input("Interest Rate (%)", min_value=0.0, value=10.0, step=0.1)
    loan_term = st.selectbox("Loan Term (months)", [12, 24, 36, 48, 60])
    dti_ratio = st.slider("Debt-to-Income Ratio", 0.0, 1.0, 0.35, step=0.01)

with col2:
    education = st.selectbox("Education", ["High School", "Bachelor's", "Master's", "PhD"])
    employment_type = st.selectbox("Employment Type", ["Full-time", "Part-time", "Self-employed", "Unemployed"])
    marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
    has_mortgage = st.selectbox("Has Mortgage", ["Yes", "No"])
    has_dependents = st.selectbox("Has Dependents", ["Yes", "No"])
    loan_purpose = st.selectbox("Loan Purpose", ["Home", "Auto", "Education", "Business", "Other"])
    has_cosigner = st.selectbox("Has Co-Signer", ["Yes", "No"])

# NOTE: Column names/order below must match the training DataFrame (X) exactly.
input_df = pd.DataFrame([{
    "Age": age,
    "Income": income,
    "LoanAmount": loan_amount,
    "CreditScore": credit_score,
    "MonthsEmployed": months_employed,
    "NumCreditLines": num_credit_lines,
    "InterestRate": interest_rate,
    "LoanTerm": loan_term,
    "DTIRatio": dti_ratio,
    "Education": education,
    "EmploymentType": employment_type,
    "MaritalStatus": marital_status,
    "HasMortgage": has_mortgage,
    "HasDependents": has_dependents,
    "LoanPurpose": loan_purpose,
    "HasCoSigner": has_cosigner,
}])

if st.button("Predict Default Risk", type="primary"):
    proba = model.predict_proba(input_df)[:, 1][0]
    st.metric("Predicted Default Probability", f"{proba:.1%}")

    threshold = 0.5
    if proba >= threshold:
        st.error("⚠️ High risk of default")
    else:
        st.success("✅ Low risk of default")

    st.caption(
        "This is a demo model trained on historical data. "
        "Predictions should not be used for real lending decisions."
    )
