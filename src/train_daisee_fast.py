import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tqdm import tqdm

DATASET = r"D:\personalized-therapy-for-ASD\data\raw\DAiSEE_FRAMES_96"

def frame_generator(split, batch_size=32):
    split_path = os.path.join(DATASET, split)

    video_dirs = [os.path.join(split_path, d)
                  for d in os.listdir(split_path)
                  if os.path.isdir(os.path.join(split_path, d))]

    while True:
        X, y = [], []
        for vid in video_dirs:
            frames = sorted(os.listdir(vid))
            label_file = os.path.join(vid, "label.txt")

            if not os.path.exists(label_file):
                continue

            with open(label_file, "r") as f:
                label = int(f.read().strip())

            for f in frames:
                if not f.lower().endswith(".jpg"):
                    continue

                img = cv2.imread(os.path.join(vid, f))
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = img.astype("float32") / 255.0

                X.append(img)
                y.append(label)

                if len(X) == batch_size:
                    yield np.array(X), np.array(y)
                    X, y = [], []

def count_frames(split):
    split_path = os.path.join(DATASET, split)
    total = 0
    for vid in os.listdir(split_path):
        vid_path = os.path.join(split_path, vid)
        if os.path.isdir(vid_path):
            total += len([f for f in os.listdir(vid_path) if f.endswith(".jpg")])
    return total

# ----- MODEL -----
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation="relu", input_shape=(96, 96, 3)),
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D(2, 2),

    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dense(4, activation="softmax")
])

model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

# ----- TRAIN -----
TRAIN_FRAMES = count_frames("Train")
VAL_FRAMES = count_frames("Validation")

print("Training frames:", TRAIN_FRAMES)
print("Validation frames:", VAL_FRAMES)

train_gen = frame_generator("Train")
val_gen = frame_generator("Validation")

model.fit(
    train_gen,
    steps_per_epoch=max(1, TRAIN_FRAMES // 32),
    validation_data=val_gen,
    validation_steps=max(1, VAL_FRAMES // 32),
    epochs=10
)

model.save("daisee_fast_model.h5")
print("Model saved!")
