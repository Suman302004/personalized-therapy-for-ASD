# src/train_model.py
import os, joblib, numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(MODEL_DIR, exist_ok=True)

def train():
    # Load preprocessed arrays
    X_train = np.load(os.path.join(PROCESSED_DIR,'X_train.npy'))
    X_test  = np.load(os.path.join(PROCESSED_DIR,'X_test.npy'))
    y_train = np.load(os.path.join(PROCESSED_DIR,'y_train.npy'))
    y_test  = np.load(os.path.join(PROCESSED_DIR,'y_test.npy'))

    # Train a RandomForest
    clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)

    # Evaluate
    preds = clf.predict(X_test)
    print("✅ Accuracy:", accuracy_score(y_test, preds))
    print(classification_report(y_test, preds))

    # Save model
    joblib.dump(clf, os.path.join(MODEL_DIR, "therapy_emotion_model.pkl"))
    print("✅ Model saved to models/therapy_emotion_model.pkl")

if __name__ == "__main__":
    train()
