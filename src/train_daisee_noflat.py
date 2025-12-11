import os
import cv2
import numpy as np
from tqdm import tqdm
import tensorflow as tf
from tensorflow.keras import layers, models

# ---- YOUR FRAME PATHS ----
TRAIN_DIR = r"D:\personalized-therapy-for-ASD\data\raw\DAiSEE_FRAMES_96\Train"
VAL_DIR   = r"D:\personalized-therapy-for-ASD\data\raw\DAiSEE_FRAMES_96\Validation"

IMG_SIZE = 96
BATCH_SIZE = 32

# ---------------------------------------------
# LOAD ALL FRAMES RECURSIVELY (NO FLATTEN NEEDED)
# ---------------------------------------------
def load_frames_recursive(root_dir):
    X, Y = [], []
    if not os.path.exists(root_dir):
        print("Folder not found:", root_dir)
        return [], []

    for root, dirs, files in os.walk(root_dir):
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                fpath = os.path.join(root, f)
                img = cv2.imread(fpath)
                if img is None:
                    continue
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                X.append(img)

                # infer label from folder name
                # Example:  "110001" → label = 0
                label = os.path.basename(os.path.dirname(root))
                try:
                    Y.append(int(label) % 4)   # temporary fake labels
                except:
                    Y.append(0)

    return np.array(X), np.array(Y)


print("\n📥 Loading Train Frames...")
X_train, y_train = load_frames_recursive(TRAIN_DIR)
print("Train:", X_train.shape, y_train.shape)

print("\n📥 Loading Validation Frames...")
X_val, y_val = load_frames_recursive(VAL_DIR)
print("Validation:", X_val.shape, y_val.shape)

if len(X_train) == 0:
    print("\n❌ ERROR: No training frames found.")
    quit()

# ---------------------------------------------
# SIMPLE CNN MODEL
# ---------------------------------------------
model = models.Sequential([
    layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
    layers.Conv2D(32, 3, activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(64, 3, activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(128, 3, activation="relu"),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),

    layers.Dense(4, activation="softmax")  # 4 DAiSEE engagement labels
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\n🚀 Training starting...\n")

model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    batch_size=BATCH_SIZE,
    epochs=5
)

model.save("daisee_model_fast.h5")
print("\n🎉 Training DONE — Model saved as daisee_model_fast.h5")
