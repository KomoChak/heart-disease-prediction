# ==========================================================
# 💓 Heart Disease Prediction Model - Training Script
# ==========================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib

print("🔹 Loading dataset...")
df = pd.read_csv("heart.csv")

# Ensure your dataset has a column named 'target' (0 = healthy, 1 = disease)
print("✅ Dataset loaded. Shape:", df.shape)
print(df.head())

# ----------------------------------------------------------
# 1️⃣ Split into Features (X) and Target (y)
# ----------------------------------------------------------
X = df.drop("target", axis=1)
y = df["target"]

# ----------------------------------------------------------
# 2️⃣ Scale the Data
# ----------------------------------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ----------------------------------------------------------
# 3️⃣ Train-Test Split
# ----------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)

# ----------------------------------------------------------
# 4️⃣ Train Model
# ----------------------------------------------------------
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    random_state=42,
    class_weight="balanced"
)
model.fit(X_train, y_train)

# ----------------------------------------------------------
# 5️⃣ Evaluate
# ----------------------------------------------------------
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\n✅ Model trained successfully! Accuracy: {acc*100:.2f}%")
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ----------------------------------------------------------
# 6️⃣ Save Model and Scaler
# ----------------------------------------------------------
joblib.dump(model, "heart_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\n💾 Model and Scaler saved successfully!")
print("📁 Files created: heart_model.pkl, scaler.pkl")
