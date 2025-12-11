import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models

TRAIN_PATH = r"data/ASD_VEE/Autism emotion recogition dataset/train"
TEST_PATH = r"data/ASD_VEE/Autism emotion recogition dataset/test"

# Image settings
IMG_SIZE = (128, 128)
BATCH_SIZE = 16

train_gen = ImageDataGenerator(rescale=1/255)
test_gen = ImageDataGenerator(rescale=1/255)

train_data = train_gen.flow_from_directory(
    TRAIN_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

test_data = test_gen.flow_from_directory(
    TEST_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

# Simple CNN Model
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation="relu", input_shape=(128, 128, 3)),
    layers.MaxPool2D(2, 2),
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPool2D(2, 2),
    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPool2D(2, 2),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dense(train_data.num_classes, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

print("🚀 Starting training...")
model.fit(
    train_data,
    epochs=10,
    validation_data=test_data
)

model.save("asd_vee_model.h5")
print("🎉 Training complete — model saved as asd_vee_model.h5")

