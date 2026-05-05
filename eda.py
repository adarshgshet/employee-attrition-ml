import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("data/hr.csv")

print(df.head())
print(df.info())

# Attrition count
sns.countplot(x='Attrition', data=df)
plt.title("Attrition Distribution")
plt.show()

# Income vs Attrition
sns.boxplot(x='Attrition', y='MonthlyIncome', data=df)
plt.title("Income vs Attrition")
plt.show()

# Overtime impact
sns.countplot(x='OverTime', hue='Attrition', data=df)
plt.title("Overtime vs Attrition")
plt.show()

# Correlation heatmap
sns.heatmap(df.select_dtypes(include='number').corr(), cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()