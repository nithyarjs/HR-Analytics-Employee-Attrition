
# HR Analytics - Employee Attrition Analysis

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Step 1: Locate the dataset
project_folder = Path(__file__).resolve().parent.parent
dataset_folder = project_folder / "dataset"

csv_files = list(dataset_folder.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError(
        "No CSV file found! Check your dataset folder."
    )

file_path = csv_files[0]

# Step 2: Load the dataset
df = pd.read_csv(file_path)

# Step 3: Display basic information
print("HR EMPLOYEE ATTRITION DATASET")
print("--------------------------------")

print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDataset loaded successfully!")

# Check dataset information
print("\nDATASET INFORMATION")
print(df.info())

# Check duplicate records
print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())

# Check missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# Check statistical summary
print("\nSTATISTICAL SUMMARY")
print(df.describe())

# DATA CLEANING

# Create a copy of the original dataset
df_clean = df.copy()

# Remove duplicate records
df_clean = df_clean.drop_duplicates()

# Remove columns with only one unique value
constant_columns = [
    col for col in df_clean.columns
    if df_clean[col].nunique(dropna=False) == 1
]

df_clean = df_clean.drop(columns=constant_columns)

# Remove EmployeeNumber (identifier, not useful for analysis)
df_clean = df_clean.drop(columns=["EmployeeNumber"], errors="ignore")

# Display cleaned dataset information
print("\nCLEANED DATASET")
print("Rows and columns:", df_clean.shape)
print("Remaining missing values:", df_clean.isnull().sum().sum())
print("Duplicate records:", df_clean.duplicated().sum())

# Save cleaned dataset
output_path = Path(__file__).resolve().parent.parent / "dataset" / "HR_Employee_Attrition_Cleaned.csv"
df_clean.to_csv(output_path, index=False)

print("\nCleaned dataset saved successfully!")

# EXPLORATORY DATA ANALYSIS (EDA)

# Employee Attrition Count
plt.figure(figsize=(7, 5))

sns.countplot(data=df_clean, x="Attrition")

plt.title("Employee Attrition Count")
plt.xlabel("Attrition")
plt.ylabel("Number of Employees")

plt.savefig("attrition_count.png")
plt.show()

# Salary-wise Employee Attrition

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df_clean,
    x="Attrition",
    y="MonthlyIncome"
)

# Department-wise Employee Attrition

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df_clean,
    x="Department",
    hue="Attrition"
)

plt.title("Department-wise Employee Attrition")
plt.xlabel("Department")
plt.ylabel("Number of Employees")
plt.xticks(rotation=15)

plt.tight_layout()
plt.savefig("department_attrition.png")
plt.show()

# Salary-wise Employee Attrition

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df_clean,
    x="Attrition",
    y="MonthlyIncome"
)

plt.title("Salary-wise Employee Attrition")
plt.xlabel("Employee Attrition")
plt.ylabel("Monthly Income")

plt.tight_layout()
plt.savefig("salary_attrition.png")
plt.show()

# Overtime vs Employee Attrition

plt.figure(figsize=(7, 5))

sns.countplot(
    data=df_clean,
    x="OverTime",
    hue="Attrition"
)

plt.title("Impact of Overtime on Employee Attrition")
plt.xlabel("Overtime")
plt.ylabel("Number of Employees")

plt.tight_layout()
plt.savefig("overtime_attrition.png")
plt.show()
# MACHINE LEARNING - DATA PREPARATION

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Create a copy
ml_data = df_clean.copy()

# Convert target column into numbers
ml_data["Attrition"] = ml_data["Attrition"].map({
    "Yes": 1,
    "No": 0
})

# Convert text columns into numerical values
ml_data = pd.get_dummies(ml_data, drop_first=True)

# Separate input and output
X = ml_data.drop("Attrition", axis=1)
y = ml_data["Attrition"]


# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nMACHINE LEARNING DATA PREPARATION")
print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)
print("Data preparation completed successfully!")

# MACHINE LEARNING MODEL - LOGISTIC REGRESSION

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Create the model
model = LogisticRegression(
    max_iter=2000,
    class_weight="balanced"
)

# Train the model
model.fit(X_train, y_train)

# Predict employee attrition
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL PERFORMANCE")
print("Accuracy:", round(accuracy * 100, 2), "%")

# Confusion Matrix
print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, y_pred))

# Classification Report
print("\nCLASSIFICATION REPORT")
print(classification_report(y_test, y_pred))


# CONFUSION MATRIX VISUALIZATION

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Stayed", "Left"],
    yticklabels=["Stayed", "Left"]
)

plt.title("Employee Attrition - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()


# SAVE MODEL PERFORMANCE REPORT

report_path = Path(__file__).resolve().parent.parent / "model_performance_report.txt"

with open(report_path, "w") as file:
    file.write("HR ANALYTICS - MODEL PERFORMANCE REPORT\n")
    file.write("=======================================\n\n")

    file.write("Model: Balanced Logistic Regression\n")
    file.write(f"Accuracy: {accuracy * 100:.2f}%\n\n")

    file.write("Confusion Matrix:\n")
    file.write(str(confusion_matrix(y_test, y_pred)))

    file.write("\n\nClassification Report:\n")
    file.write(classification_report(y_test, y_pred))

print("\nModel performance report saved successfully!")


# FEATURE IMPORTANCE ANALYSIS
# Using correlation instead of permutation importance

correlation = ml_data.corr(numeric_only=True)

importance_df = (
    correlation["Attrition"]
    .drop("Attrition")
    .abs()
    .sort_values(ascending=False)
    .reset_index()
)

importance_df.columns = ["Feature", "Importance"]

print("\nTOP 10 IMPORTANT FEATURES")
print(importance_df.head(10))

# Visualize top 10 features
plt.figure(figsize=(10, 6))

sns.barplot(
    data=importance_df.head(10),
    x="Importance",
    y="Feature"
)

plt.title("Top 10 Factors Associated with Employee Attrition")
plt.tight_layout()

plt.savefig("feature_importance.png")
plt.show()

print("\nFeature importance analysis completed!")