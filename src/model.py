import tensorflow as tf
from tensorflow.keras import layers, models  # type: ignore[import]
from tensorflow.keras.applications import MobileNetV2  # type: ignore[import]


def build_transfer_learning_model(
    input_shape=(224, 224, 3),
    num_classes: int = 2,
    dropout_rate: float = 0.3
):
    """
    Build a transfer learning model using MobileNetV2.
    """
    base_model = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet"
    )
    base_model.trainable = False

    inputs = layers.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="mobilenetv2_classifier")
    return model, base_model


def build_custom_cnn(input_shape=(224, 224, 3), num_classes: int = 2):
    """
    Build a custom CNN model.
    """
    model = models.Sequential([
        layers.Input(shape=input_shape),

        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D(),

        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D(),

        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.MaxPooling2D(),

        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax")
    ], name="custom_cnn")

    return model


def compile_model(model, learning_rate=0.001):
    """
    Compile Keras model.
    """
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model