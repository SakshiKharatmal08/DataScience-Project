import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from imblearn.over_sampling import SMOTE

import joblib

# Load dataset
df = pd.read_csv("palo_alto_networks.csv")

# Drop unnecessary columns if present
drop_cols = ['EmployeeCount', 'Over18', 'StandardHours']
for col in drop_cols:
    if col in df.columns:
        df.drop(col, axis=1, inplace=True)

# Encode categorical columns
label_encoders = {}

categorical_cols = df.select_dtypes(include=['object']).columns

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# Feature Engineering

# Income to experience ratio
df['IncomeExperienceRatio'] = df['MonthlyIncome'] / (df['TotalWorkingYears'] + 1)

# Promotion delay
df['PromotionDelay'] = df['YearsSinceLastPromotion'] > 3
df['PromotionDelay'] = df['PromotionDelay'].astype(int)

# Engagement score
df['EngagementScore'] = (
    df['JobSatisfaction'] +
    df['EnvironmentSatisfaction'] +
    df['RelationshipSatisfaction'] +
    df['WorkLifeBalance']
)

# Workload stress flag
df['WorkStress'] = (
    (df['OverTime'] == 1) &
    (df['WorkLifeBalance'] <= 2)
).astype(int)

# Split features and target
X = df.drop('Attrition', axis=1)
y = df['Attrition']

# Handle imbalance
smote = SMOTE(random_state=42)
X, y = smote.fit_resample(X, y)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Scale data
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# Save model
joblib.dump(model, "employee_attrition_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\nModel saved successfully.")