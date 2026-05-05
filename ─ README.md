# Employee Attrition Prediction System

# Overview
This project is a Machine Learning-based web application that predicts whether an employee is likely to leave the company or stay. It analyzes various employee attributes such as age, salary, job role, overtime, job satisfaction, and work-life balance to make predictions.
The system uses multiple machine learning models, compares their performance, and selects the best model for deployment. The final model is integrated into an interactive web interface using Streamlit.

# Objective
- Predict employee attrition (Leave/Stay)
- Identify high-risk employees in advance
- Assist HR departments in decision-making
- Provide insights using data visualization
- Build a complete end-to-end ML project

# Problem Statement
Employee attrition is a major challenge for organizations. High attrition leads to increased costs, reduced productivity, and loss of talent. This project aims to use machine learning techniques to predict employee attrition based on historical HR data.

# Technologies Used
- Python
- Pandas, NumPy (Data Processing)
- Scikit-learn (Machine Learning)
- Streamlit (Frontend Web App)
- Matplotlib, Seaborn (Visualization)
- Joblib (Model Saving)

# Machine Learning Models Used
- Logistic Regression
- K-Nearest Neighbors (KNN)
- Random Forest Classifier (Best Performing Model)
  
# Features Used for Prediction
- Age
- Monthly Income
- Distance From Home
- Years At Company
- Job Role
- OverTime
- Job Satisfaction
- Work-Life Balance
- 
# Target Variable
- Attrition:
  - 1 → Employee will leave
  - 0 → Employee will stay

# How the System Works
1. User inputs employee details through the Streamlit interface
2. Categorical data is encoded into numerical format
3. The trained machine learning model processes the input
4. The system predicts:
   - Whether the employee will leave or stay
   - Confidence score (probability)
   - Risk level (Low, Medium, High)
5. Visual insights and graphs are displayed

# Key Features of the Application
- Real-time prediction
- Confidence score display
- Risk level classification
- Feature importance visualization
- Exploratory Data Analysis (EDA) graphs
- Interactive user interface
