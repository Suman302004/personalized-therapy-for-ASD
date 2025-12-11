import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import ModelCheckpoint

print("🚀 Training ASD BehaviorLab model...")

DATA_DIR = "data/ASD_BehaviorLab"

# ----------------------
# Data Generators
# ----------------------
train_gen = ImageDataGenerator(
    rescale=1/255.0,
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True
).flow_from_directory(
    f"{DATA_DIR}/train",
    target_size=(224, 224),
    batch_size=32,
    class_mode="binary"
)

valid_gen = ImageDataGenerator(
    rescale=1/255.0
).flow_from_directory(
    f"{DATA_DIR}/valid",
    target_size=(224, 224),
    batch_size=32,
    class_mode="binary"
)

# ----------------------
# Model
# ----------------------
model = Sequential([
    Conv2D(32, (3,3), activation="relu", input_shape=(224,224,3)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation="relu"),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation="relu"),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(128, activation="relu"),
    Dropout(0.3),
    Dense(1, activation="sigmoid")  # Binary classification
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("🧠 Model Summary:")
model.summary()

# Save only the best model
checkpoint = ModelCheckpoint(
    "asd_behaviorlab_model.h5",
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1
)

print("🔥 Starting training...")

history = model.fit(
    train_gen,
    validation_data=valid_gen,
    epochs=10
)

print("🎉 Training complete! Best model saved as asd_behaviorlab_model.h5")
