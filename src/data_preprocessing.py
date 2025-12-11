# src/data_preprocessing.py
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

RAW_CSV = os.path.join(os.path.dirname(__file__), "..", "ASD Dataset.csv")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
os.makedirs(OUT_DIR, exist_ok=True)

def load_and_clean():
    df = pd.read_csv(RAW_CSV)

    # If there's no 'class' column, try renaming from alternatives
    if 'class' not in df.columns:
        for c in ['therapy','target','emotion','label']:
            if c in df.columns:
                df = df.rename(columns={c:'class'})
                break

    # Drop rows with missing target values
    df = df.dropna(subset=['class'])

    # Encode categorical features except the target
    cat_cols = df.select_dtypes(include=['object']).columns.tolist()
    cat_cols = [c for c in cat_cols if c != 'class']
    encoders = {}
    for c in cat_cols:
        le = LabelEncoder()
        df[c] = le.fit_transform(df[c].astype(str))
        encoders[c] = le

    # Drop non-useful cols if present
    drop_cols = [c for c in ['id','timestamp','date','Case_No'] if c in df.columns]
    df = df.drop(columns=drop_cols, errors='ignore')

    # Features (everything except 'class') and labels
    X = df.drop(columns=['class']).values
    y = df['class'].values

    # Encode labels
    label_encoder = LabelEncoder()
    y_enc = label_encoder.fit_transform(y.astype(str))

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )

    # Save arrays
    np.save(os.path.join(OUT_DIR, 'X_train.npy'), X_train)
    np.save(os.path.join(OUT_DIR, 'X_test.npy'), X_test)
    np.save(os.path.join(OUT_DIR, 'y_train.npy'), y_train)
    np.save(os.path.join(OUT_DIR, 'y_test.npy'), y_test)

    # Save encoders
    import joblib
    joblib.dump(label_encoder, os.path.join(OUT_DIR, 'label_encoder.joblib'))
    joblib.dump(encoders, os.path.join(OUT_DIR, 'feature_encoders.joblib'))

    print("✅ Preprocessing done. Data saved to:", OUT_DIR)

if __name__ == "__main__":
    load_and_clean()
