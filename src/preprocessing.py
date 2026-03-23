from pathlib import Path
from PIL import Image, ImageOps
import tensorflow as tf


def preprocess_and_save_image(
    input_path: Path,
    output_path: Path,
    target_size=(224, 224)
):
    """
    Open image, convert to RGB, resize/crop, and save.
    """
    try:
        with Image.open(input_path) as img:
            img = img.convert("RGB")
            img = ImageOps.fit(img, target_size, Image.Resampling.LANCZOS)

            output_path.parent.mkdir(parents=True, exist_ok=True)
            img.save(output_path, quality=95)

        return True, None
    except Exception as e:
        return False, str(e)


def get_data_augmentation():
    """
    Returns Keras data augmentation pipeline.
    """
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.1),
        tf.keras.layers.RandomZoom(0.1),
        tf.keras.layers.RandomContrast(0.1)
    ], name="data_augmentation")


def normalize_image(image, label):
    """
    Normalize image pixel values to [0, 1].
    """
    image = tf.cast(image, tf.float32) / 255.0
    return image, label