import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
import joblib

# Load dataset
df = pd.read_csv("data/hr.csv")

# Select features
features = [
    "Age", "MonthlyIncome", "DistanceFromHome", "YearsAtCompany",
    "JobRole", "OverTime", "JobSatisfaction", "WorkLifeBalance"
]

df = df[features + ["Attrition"]]

#  FORCE ENCODE ALL CATEGORICAL COLUMNS (FINAL FIX)

encoders = {}

categorical_cols = df.select_dtypes(include=['object', 'string']).columns

print("\nCategorical columns found:", categorical_cols)

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

# FINAL CHECK
print("\nAFTER ENCODING:\n", df.dtypes)

# Split
X = df.drop("Attrition", axis=1)
y = df["Attrition"]

print("\nChecking data types:\n", X.dtypes)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(),
    "KNN": KNeighborsClassifier()
}

best_model = None
best_score = 0

print("\nModel Accuracy:\n")

for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    score = accuracy_score(y_test, pred)
    print(f"{name}: {score}")

    if score > best_score:
        best_score = score
        best_model = model

# Save model
joblib.dump({
    "model": best_model,
    "encoders": encoders,
    "features": features
}, "models/model.pkl")

print("\n Best model saved successfully!")