import streamlit as st
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load model
data = joblib.load("models/model.pkl")
model = data["model"]
encoders = data["encoders"]
features = data["features"]

st.set_page_config(page_title="Attrition Predictor", layout="centered")

st.title(" Employee Attrition Prediction System")

st.markdown("### Enter Employee Details")

# Inputs
age = st.slider("Age", 18, 60, 30)
income = st.number_input("Monthly Income", 1000, 20000, 5000)
distance = st.slider("Distance From Home", 1, 30, 5)
years = st.slider("Years at Company", 0, 40, 5)

jobrole = st.selectbox("Job Role", encoders["JobRole"].classes_)
overtime = st.selectbox("OverTime", encoders["OverTime"].classes_)

jobsat = st.slider("Job Satisfaction (1-4)", 1, 4, 3)
wlb = st.slider("Work Life Balance (1-4)", 1, 4, 3)

# Encode helper
def encode(col, val):
    return encoders[col].transform([val])[0]

# ---------------- PREDICTION ----------------
if st.button("Predict"):

    input_data = pd.DataFrame([[
        age,
        income,
        distance,
        years,
        encode("JobRole", jobrole),
        encode("OverTime", overtime),
        jobsat,
        wlb
    ]], columns=features)

    result = model.predict(input_data)[0]
    prob = model.predict_proba(input_data)[0][1]

    st.markdown("## 🔍 Prediction Result")

    if result == 1:
        st.error(" Employee Likely to Leave")
    else:
        st.success(" Employee Likely to Stay")

    st.write(f"### Confidence: {prob:.2f}")

    # Risk Level
    if prob > 0.7:
        risk = "High"
    elif prob > 0.4:
        risk = "Medium"
    else:
        risk = "Low"

    st.warning(f"Risk Level: {risk}")

    # Probability Graph
    st.subheader(" Prediction Probability")

    chart = pd.DataFrame({
        "Status": ["Stay", "Leave"],
        "Probability": [1 - prob, prob]
    })

    st.bar_chart(chart.set_index("Status"))

    # Model Info
    st.subheader(" Model Information")
    st.write("Best Model: Random Forest Classifier")
    st.write("Accuracy: ~86%")

    # Feature Importance
    if hasattr(model, "feature_importances_"):
        st.subheader(" Feature Importance")

        importance = model.feature_importances_

        fig, ax = plt.subplots()
        ax.barh(features, importance)
        ax.set_xlabel("Importance")
        ax.set_title("Feature Importance")
        plt.tight_layout()

        st.pyplot(fig)

# ---------------- EDA SECTION ----------------

st.markdown("---")
st.title(" Exploratory Data Analysis")

df = pd.read_csv("data/hr.csv")

# Attrition Distribution
st.subheader("Attrition Distribution")
fig1, ax1 = plt.subplots()
sns.countplot(x='Attrition', data=df, ax=ax1)
plt.tight_layout()
st.pyplot(fig1)

# Income vs Attrition
st.subheader("Income vs Attrition")
fig2, ax2 = plt.subplots()
sns.boxplot(x='Attrition', y='MonthlyIncome', data=df, ax=ax2)
plt.tight_layout()
st.pyplot(fig2)

# Overtime vs Attrition
st.subheader("Overtime vs Attrition")
fig3, ax3 = plt.subplots()
sns.countplot(x='OverTime', hue='Attrition', data=df, ax=ax3)
plt.tight_layout()
st.pyplot(fig3)

# Correlation Heatmap
st.subheader("Correlation Heatmap")
fig4, ax4 = plt.subplots(figsize=(10,6))
sns.heatmap(df.select_dtypes(include='number').corr(), cmap='coolwarm', ax=ax4)
plt.tight_layout()
st.pyplot(fig4)