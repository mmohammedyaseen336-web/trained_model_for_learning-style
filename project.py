# 1. Data Preprocessing and Model Training

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# Load dataset
df = pd.read_csv("student_learning_dataset_v2.csv")
print("Initial data:")
print(df.head())

# Replace "?" with NaN
df.replace("?", np.nan, inplace=True)

# Convert numeric columns to numeric types
num_cols = ["Time_Taken_min", "Accuracy_pct", "Hints_Used", "Attempts", "Study_Hours_per_week"]
df[num_cols] = df[num_cols].apply(pd.to_numeric, errors="coerce")

# Fill missing values
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

cat_cols = ["Subject", "Question_Type", "Preferred_Medium", "Learning_Style"]
for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])  # fixed: no inplace warning

# Encode categorical columns
le = LabelEncoder()
for col in cat_cols:
    df[col] = le.fit_transform(df[col])

# Scale numeric features
scaler = MinMaxScaler()
df[num_cols] = scaler.fit_transform(df[num_cols])

# ✅ Drop Student_ID (not useful for training and causes errors)
X = df.drop(["Student_ID", "Learning_Style"], axis=1)
y = df["Learning_Style"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("✅ Preprocessing done!")
print("Training set:", X_train.shape)
print("Test set:", X_test.shape)

# 2. Model Training and Evaluation

# Train a Random Forest Classifier
clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X_train, y_train)

# Make predictions on the test set
y_pred = clf.predict(X_test)

# Evaluate the model
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Visualize the confusion matrix
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()

# Feature Importance
importances = pd.Series(clf.feature_importances_, index=X.columns)
importances.nlargest(10).plot(kind='barh')
plt.title("Top 10 Important Features")
plt.show()

# Save the trained model
joblib.dump(clf, "learning_style_classifier_model.joblib")
print("Model saved as 'learning_style_classifier_model.joblib'")
