import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import os

DATA_PATH = "data/DEAP/heart_rate_emotion_dataset.csv"
MODEL_PATH = "models/deap_model.pkl"

print("📥 Loading DEAP heart-rate dataset...")

df = pd.read_csv(DATA_PATH)
print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())

# Auto-detect label column
label_candidates = ["label", "emotion", "class", "target"]

label_col = None
for col in df.columns:
    if col.lower() in label_candidates:
        label_col = col
        break

if label_col is None:
    raise ValueError("❌ No label column found. Add a column named 'label' or 'emotion' to dataset.")

print(f"✅ Using '{label_col}' as target label.")

# Split features/labels
X = df.drop(columns=[label_col])
y = df[label_col]

# Fix missing values
X = X.fillna(X.mean())

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Normalize
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train model
print("🚀 Training RandomForest model...")
clf = RandomForestClassifier(n_estimators=300, random_state=42)
clf.fit(X_train, y_train)

# Evaluate
preds = clf.predict(X_test)
acc = accuracy_score(y_test, preds)
print(f"🎉 Training complete! Accuracy = {acc:.4f}")

# Save model + scaler
joblib.dump({"model": clf, "scaler": scaler}, MODEL_PATH)
print(f"📦 Saved model to {MODEL_PATH}")
