import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

DATA_DIR = "D:/personalized-therapy-for-ASD/data/ASD_EEG32"
LABELS_PATH = os.path.join(DATA_DIR, "labels.csv")

print("[INFO] Loading labels...")
labels = pd.read_csv(LABELS_PATH)
labels_dict = dict(zip(labels.filename, labels.label))

print("[INFO] Scanning all EEG CSV files...")

# -----------------------------
# 1) Collect all column names
# -----------------------------
eeg_files = sorted([f for f in os.listdir(DATA_DIR) if f.startswith("s") and f.endswith(".csv")])

all_columns = []
for fname in eeg_files:
    path = os.path.join(DATA_DIR, fname)
    try:
        df = pd.read_csv(path, engine="python", on_bad_lines="skip", nrows=10)
        all_columns.append(set(df.columns.tolist()))
    except Exception as e:
        print(f"[WARN] Could not scan columns of {fname}: {e}")

# INTERSECTION OF ALL COLUMNS = common stable channels
common_cols = set.intersection(*all_columns)
common_cols = sorted(list(common_cols))

print(f"[INFO] Common columns across all CSVs: {len(common_cols)}")
print(common_cols)

# -----------------------------
# 2) Extract features
# -----------------------------
X = []
y = []

print("\n[INFO] Extracting features from EEG files...\n")

for fname in eeg_files:
    path = os.path.join(DATA_DIR, fname)
    print(f"[READ] Loading {fname} (max 5000 rows)...")

    try:
        df = pd.read_csv(path, engine="python", on_bad_lines="skip", nrows=5000)

        # Keep only common columns
        df = df[common_cols]

        # Clean missing
        df = df.ffill().bfill()

        # mean + std → feature vector length = 2 × len(common_cols)
        features = np.concatenate([df.mean().values, df.std().values])

        X.append(features)
        y.append(labels_dict[fname])

        print(f"[OK] Processed {fname} → feature length = {len(features)}")

    except Exception as e:
        print(f"[ERROR] Could not process {fname}: {e}")

X = np.array(X)
y = np.array(y)

print("\n[INFO] Final dataset:")
print("X shape =", X.shape)
print("y shape =", y.shape)

# -----------------------------
# 3) Train classifier
# -----------------------------
print("\n[INFO] Training Logistic Regression model...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

clf = LogisticRegression(max_iter=2000)
clf.fit(X_train, y_train)

preds = clf.predict(X_test)
acc = accuracy_score(y_test, preds)

print(f"\n🎉 DONE — EEG model trained! Accuracy = {acc:.4f}")
joblib.dump(clf, "eeg_simple_model.pkl")
print("📦 Saved eeg_simple_model.pkl")
