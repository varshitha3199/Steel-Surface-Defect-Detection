"""
Model Architectures for Steel Surface Defect Classification.

Includes:
1. MobileNetV2: Transfer-learning based main classifier (optimized for edge & cloud inference).
2. Custom CNN: 4-block Convolutional Neural Network baseline for performance benchmarking.
"""

import os
# Ensure Keras config/cache directory is local to prevent permission issues
keras_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".keras_home")
os.makedirs(keras_dir, exist_ok=True)
os.environ["KERAS_HOME"] = keras_dir

import tensorflow as tf
from tensorflow.keras import layers, Model

NUM_CLASSES = 6
INPUT_SHAPE = (160, 160, 3)

def build_mobilenet_v2(input_shape=INPUT_SHAPE, num_classes=NUM_CLASSES, weights="imagenet"):
    """
    Constructs the MobileNetV2 architecture with a custom classification head
    specialized for NEU steel surface defect categorization.
    """
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights=weights
    )
    
    # If pretrained weights provided, freeze lower layers for transfer learning
    # If training from scratch (weights=None), keep all layers trainable
    base_model.trainable = True
    if weights is not None:
        for layer in base_model.layers[:-30]:
            layer.trainable = False

    inputs = base_model.input
    x = base_model.output
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.BatchNormalization(name="head_bn")(x)
    x = layers.Dropout(0.3, name="head_dropout_1")(x)
    x = layers.Dense(128, activation="relu", name="head_dense")(x)
    x = layers.Dropout(0.2, name="head_dropout_2")(x)
    predictions = layers.Dense(num_classes, activation="softmax", name="defect_predictions")(x)

    model = Model(inputs=inputs, outputs=predictions, name="MobileNetV2_SteelDefect")
    return model

def build_custom_cnn(input_shape=INPUT_SHAPE, num_classes=NUM_CLASSES):
    """
    Constructs a 4-stage Custom CNN baseline for steel defect classification.
    """
    inputs = tf.keras.Input(shape=input_shape, name="custom_input")

    # Block 1: Low-level edge & gradient features
    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu", name="conv1_1")(inputs)
    x = layers.BatchNormalization(name="bn1_1")(x)
    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu", name="conv1_2")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool1")(x)
    x = layers.Dropout(0.2, name="drop1")(x)

    # Block 2: Texture & micro-crack patterns
    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu", name="conv2_1")(x)
    x = layers.BatchNormalization(name="bn2_1")(x)
    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu", name="conv2_2")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool2")(x)
    x = layers.Dropout(0.25, name="drop2")(x)

    # Block 3: Complex defect morphology
    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu", name="conv3_1")(x)
    x = layers.BatchNormalization(name="bn3_1")(x)
    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu", name="conv3_2")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool3")(x)
    x = layers.Dropout(0.3, name="drop3")(x)

    # Block 4: High-level semantic representation (Target Conv for Grad-CAM)
    x = layers.Conv2D(256, (3, 3), padding="same", activation="relu", name="custom_target_conv")(x)
    x = layers.BatchNormalization(name="bn4_1")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool4")(x)
    x = layers.Dropout(0.35, name="drop4")(x)

    # Classification Head
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(128, activation="relu", name="dense_feat")(x)
    x = layers.Dropout(0.3, name="drop_feat")(x)
    predictions = layers.Dense(num_classes, activation="softmax", name="defect_predictions")(x)

    model = Model(inputs=inputs, outputs=predictions, name="Custom_CNN_Baseline")
    return model

def get_last_conv_layer_name(model):
    """
    Finds the name of the last 4D convolutional layer suitable for Grad-CAM.
    """
    for layer in reversed(model.layers):
        # Look for 4D output tensors (batch, height, width, channels)
        if isinstance(layer, (layers.Conv2D, layers.DepthwiseConv2D)):
            return layer.name
        if "relu" in layer.name.lower() or "conv" in layer.name.lower() or "block_16" in layer.name.lower():
            if len(getattr(layer, "output_shape", ())) == 4:
                return layer.name
    return "Conv_1" if "MobileNetV2" in model.name else "custom_target_conv"
