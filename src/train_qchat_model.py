import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

print("📌 Loading dataset...")
df = pd.read_csv("ASD-QCHAT Screening Dataset.csv")
print("Dataset loaded. Shape:", df.shape)

# ---- CLEANING ----
# Drop columns we don't need
df = df.drop(columns=["Case_No", "Qchat-10-Score"])

# Convert categorical columns to numeric
categorical_cols = ["Sex", "Ethnicity", "Jaundice", "Family_mem_with_ASD", "Who completed the test"]
df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

# Define features and labels
X = df.drop(columns=["class"])
y = df["class"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ---- TRAIN MODEL ----
print("🚀 Training Random Forest model...")
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# ---- EVALUATION ----
pred = model.predict(X_test)
acc = accuracy_score(y_test, pred)
print("\n🎯 Accuracy:", acc)
print("\n📄 Classification Report:")
print(classification_report(y_test, pred))

# ---- SAVE MODEL ----
joblib.dump(model, "qchat_model.pkl")
joblib.dump(scaler, "qchat_scaler.pkl")

print("\n💾 Model saved as qchat_model.pkl")
print("💾 Scaler saved as qchat_scaler.pkl")
print("✅ QCHAT training complete!")
