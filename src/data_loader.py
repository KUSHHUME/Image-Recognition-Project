from pathlib import Path
import tensorflow as tf


def load_datasets(
    data_dir: str,
    image_size=(224, 224),
    batch_size: int = 32,
    validation_split: float = 0.2,
    seed: int = 42
):
    """
    Load training and validation datasets from directory.

    Expected structure:
    data_dir/
        class_1/
        class_2/
        ...

    Returns:
        train_ds, val_ds, class_names
    """
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_path}")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_path,
        validation_split=validation_split,
        subset="training",
        seed=seed,
        image_size=image_size,
        batch_size=batch_size
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_path,
        validation_split=validation_split,
        subset="validation",
        seed=seed,
        image_size=image_size,
        batch_size=batch_size
    )

    class_names = train_ds.class_names
    return train_ds, val_ds, class_names


def optimize_datasets(train_ds, val_ds):
    """
    Optimize tf.data pipeline for performance.
    """
    autotune = tf.data.AUTOTUNE

    # Apply preprocessing
    preprocess = lambda x, y: (tf.keras.applications.mobilenet_v2.preprocess_input(x), y)
    train_ds = train_ds.map(preprocess, num_parallel_calls=autotune)
    val_ds = val_ds.map(preprocess, num_parallel_calls=autotune)

    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=autotune)
    val_ds = val_ds.cache().prefetch(buffer_size=autotune)

    return train_ds, val_ds