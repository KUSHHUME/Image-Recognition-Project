import tensorflow as tf

from src.data_loader import load_datasets, optimize_datasets


def test_load_datasets_returns_train_val_and_classes(temp_dataset_dir):
    train_ds, val_ds, class_names = load_datasets(
        data_dir=str(temp_dataset_dir),
        image_size=(224, 224),
        batch_size=2,
        validation_split=0.2,
        seed=42
    )

    assert train_ds is not None
    assert val_ds is not None
    assert isinstance(class_names, list)
    assert len(class_names) == 2
    assert set(class_names) == {"cat", "dog"}


def test_load_datasets_returns_tensor_batches(temp_dataset_dir):
    train_ds, _, _ = load_datasets(
        data_dir=str(temp_dataset_dir),
        image_size=(224, 224),
        batch_size=2,
        validation_split=0.2,
        seed=42
    )

    images, labels = next(iter(train_ds))

    assert isinstance(images, tf.Tensor)
    assert isinstance(labels, tf.Tensor)
    assert images.shape[-1] == 3


def test_optimize_datasets_returns_datasets(temp_dataset_dir):
    train_ds, val_ds, _ = load_datasets(
        data_dir=str(temp_dataset_dir),
        image_size=(224, 224),
        batch_size=2,
        validation_split=0.2,
        seed=42
    )

    optimized_train_ds, optimized_val_ds = optimize_datasets(train_ds, val_ds)

    assert optimized_train_ds is not None
    assert optimized_val_ds is not None