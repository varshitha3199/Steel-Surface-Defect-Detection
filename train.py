"""
Standalone Training Pipeline for NEU Surface Defect Database.

Trains both MobileNetV2 (Main) and Custom CNN (Baseline).
Supports:
- Image augmentation & preprocessing (grayscale -> 160x160 -> 3-channel -> normalized).
- Transfer learning & fine-tuning with MobileNetV2.
- 4-block Custom CNN baseline.
- Early stopping, learning rate reduction, and model checkpointing.
"""

import os
keras_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".keras_home")
os.makedirs(keras_dir, exist_ok=True)
os.environ["KERAS_HOME"] = keras_dir

import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, callbacks

from models.architecture import build_mobilenet_v2, build_custom_cnn
from utils.defect_info import DEFECT_CLASSES

def parse_args():
    parser = argparse.ArgumentParser(description="Train Steel Surface Defect Classification Models")
    parser.add_argument("--data_dir", type=str, default="data/NEU-CLS", help="Path to NEU dataset directory")
    parser.add_argument("--model", type=str, default="mobilenet_v2", choices=["mobilenet_v2", "custom_cnn", "both"], help="Model to train")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for training")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate")
    parser.add_argument("--img_size", type=int, default=160, help="Image size (160x160)")
    return parser.parse_args()

def load_neu_dataset(data_dir, img_size=(160, 160), batch_size=32, model_type="mobilenet_v2"):
    """
    Loads NEU dataset from directory structure:
    data_dir/
      train/ (or class folders directly)
        Crazing/
        Inclusion/
        Patches/
        Pitted surface/
        Rolled-in scale/
        Scratches/
    """
    if not os.path.exists(data_dir):
        print(f"Warning: Data directory '{data_dir}' not found. Please place NEU dataset in '{data_dir}'")
        return None, None

    # Load images as grayscale first, resize to 160x160
    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="training",
        seed=1337,
        color_mode="grayscale",
        image_size=img_size,
        batch_size=batch_size,
        label_mode="categorical"
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="validation",
        seed=1337,
        color_mode="grayscale",
        image_size=img_size,
        batch_size=batch_size,
        label_mode="categorical"
    )

    def prepare_pipeline(x, y):
        # 1. Expand grayscale to 3 channels
        x_3ch = tf.repeat(x, 3, axis=-1)
        # 2. Apply preprocessing
        if model_type == "mobilenet_v2":
            x_norm = tf.keras.applications.mobilenet_v2.preprocess_input(x_3ch)
        else:
            x_norm = x_3ch / 255.0
        return x_norm, y

    # Data augmentation pipeline
    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.15)
    ], name="data_augmentation")

    train_ds = train_ds.map(lambda x, y: (data_augmentation(x), y), num_parallel_calls=tf.data.AUTOTUNE)
    train_ds = train_ds.map(prepare_pipeline, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.map(prepare_pipeline, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)

    return train_ds, val_ds

def train_model(model_name, train_ds, val_ds, epochs=20, lr=1e-3):
    os.makedirs("models", exist_ok=True)
    if model_name == "mobilenet_v2":
        model = build_mobilenet_v2()
        weights_path = os.path.join("models", "mobilenet_v2_steel.weights.h5")
    else:
        model = build_custom_cnn()
        weights_path = os.path.join("models", "custom_cnn_steel.weights.h5")

    optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
    model.compile(
        optimizer=optimizer,
        loss="categorical_crossentropy",
        metrics=["accuracy", tf.keras.metrics.Precision(name="precision"), tf.keras.metrics.Recall(name="recall")]
    )

    cb_list = [
        callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
        callbacks.ModelCheckpoint(filepath=weights_path, save_weights_only=True, monitor="val_accuracy", save_best_only=True)
    ]

    print(f"\n--- Training {model.name} for {epochs} epochs ---")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=cb_list
    )

    model.save_weights(weights_path)
    print(f"Training completed. Weights saved to {weights_path}")
    return model, history

if __name__ == "__main__":
    args = parse_args()
    if args.model in ["mobilenet_v2", "both"]:
        train_ds, val_ds = load_neu_dataset(args.data_dir, (args.img_size, args.img_size), args.batch_size, "mobilenet_v2")
        if train_ds is not None:
            train_model("mobilenet_v2", train_ds, val_ds, args.epochs, args.lr)

    if args.model in ["custom_cnn", "both"]:
        train_ds, val_ds = load_neu_dataset(args.data_dir, (args.img_size, args.img_size), args.batch_size, "custom_cnn")
        if train_ds is not None:
            train_model("custom_cnn", train_ds, val_ds, args.epochs, args.lr)
