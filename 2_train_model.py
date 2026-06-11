"""
Step 2 - Train the face recognition model.

This reads all the face images you collected in dataset/<person>/,
builds a small Convolutional Neural Network (CNN) with TensorFlow/Keras,
trains it to tell the different people apart, and saves the trained
model to 'face_model.keras' plus the list of names to 'labels.txt'.

Usage:
    python 2_train_model.py

You need at least 2 different people in the dataset folder for this to
make sense (the model learns to distinguish between them).
"""

import os
import tensorflow as tf
from tensorflow.keras import layers, models

DATASET_DIR = "dataset"
IMG_SIZE = (160, 160)
BATCH_SIZE = 16
EPOCHS = 15


def build_model(num_classes):
    """A simple CNN: it looks at the image through several filter layers,
    then decides which person it is."""
    model = models.Sequential([
        layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
        layers.Rescaling(1.0 / 255),               # scale pixels to 0-1

        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),

        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(),

        layers.Conv2D(128, 3, activation="relu"),
        layers.MaxPooling2D(),

        layers.Flatten(),
        layers.Dropout(0.3),                       # helps avoid overfitting
        layers.Dense(128, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    # Load images from folders. Each subfolder name becomes a label.
    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR,
        validation_split=0.2,
        subset="training",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR,
        validation_split=0.2,
        subset="validation",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
    )

    class_names = train_ds.class_names
    print("People the model will learn:", class_names)

    # Save the label order so we can read predictions later
    with open("labels.txt", "w") as f:
        f.write("\n".join(class_names))

    # Speed up loading
    train_ds = train_ds.cache().prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.cache().prefetch(tf.data.AUTOTUNE)

    model = build_model(num_classes=len(class_names))
    model.summary()

    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS)

    model.save("face_model.keras")
    print("Training finished. Saved model to 'face_model.keras'.")


if __name__ == "__main__":
    main()
