import os
import cv2
import numpy as np
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import tensorflow as tf
from tensorflow.keras import layers, models

# -----------------------------------------------------------
# 🚀 SUPER FAST IMAGE LOADER (MULTI-THREAD)
# -----------------------------------------------------------
def load_images_fast(root_dir):
    print(f"\n📂 Scanning: {root_dir}")

    image_paths = []
    for subdir, _, files in os.walk(root_dir):
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                image_paths.append(os.path.join(subdir, f))

    total = len(image_paths)
    print(f"➡ Found {total} images")

    if total == 0:
        return np.array([]), np.array([])

    labels = []

    def load_one(path):
        img = cv2.imread(path)
        if img is None:
            return None, None
        img = cv2.resize(img, (128, 128))
        img = img.astype("float32") / 255.0

        label = int(os.path.basename(os.path.dirname(path)))
        return img, label

    images = []
    with ThreadPoolExecutor(max_workers=16) as ex:
        futures = {ex.submit(load_one, p): p for p in image_paths}

        for f in tqdm(as_completed(futures), total=len(futures), desc="⚡ Loading"):
            img, lab = f.result()
            if img is not None:
                images.append(img)
                labels.append(lab)

    X = np.array(images)
    Y = np.array(labels)

    print(f"✅ Loaded dataset: {X.shape}, Labels: {Y.shape}")
    return X, Y


# -----------------------------------------------------------
# 🚀 SIMPLE CNN MODEL
# -----------------------------------------------------------
def build_model():
    model = models.Sequential([
        layers.Input(shape=(128, 128, 3)),
        layers.Conv2D(32, (3,3), activation="relu"),
        layers.MaxPooling2D(2,2),

        layers.Conv2D(64, (3,3), activation="relu"),
        layers.MaxPooling2D(2,2),

        layers.Conv2D(128, (3,3), activation="relu"),
        layers.MaxPooling2D(2,2),

        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dense(4, activation="softmax")   # 4 engagement levels
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


# -----------------------------------------------------------
# 🚀 MAIN TRAINING SCRIPT
# -----------------------------------------------------------
if __name__ == "__main__":

    print("📌 Starting dataset load...")

    TRAIN_DIR = r"D:\personalized-therapy-for-ASD\data\raw\DAiSEE_FRAMES_96\Train"
    VAL_DIR = r"D:\personalized-therapy-for-ASD\data\raw\DAiSEE_FRAMES_96\Validation"
    TEST_DIR = r"D:\personalized-therapy-for-ASD\data\raw\DAiSEE_FRAMES_96\Test"


    X_train, y_train = load_images_fast(TRAIN_DIR)
    X_val,   y_val   = load_images_fast(VAL_DIR)
    X_test,  y_test  = load_images_fast(TEST_DIR)

    if len(X_train) == 0:
        print("❌ ERROR: No training images found!")
        exit()

    print("\n📌 Building model...")
    model = build_model()
    model.summary()

    print("\n🚀 Training model...")
    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=5,
        batch_size=32
    )

    print("\n📌 Evaluating on test set...")
    loss, acc = model.evaluate(X_test, y_test)
    print(f"\n✅ Test Accuracy: {acc*100:.2f}%")

    model.save("daisee_model_fast.h5")
    print("\n🎉 Model saved as daisee_model_fast.h5")
