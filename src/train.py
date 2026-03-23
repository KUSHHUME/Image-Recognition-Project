from pathlib import Path
import sys
import tensorflow as tf

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.data_loader import load_datasets, optimize_datasets
from src.preprocessing import get_data_augmentation
from src.model import build_transfer_learning_model, compile_model
from src.utils import set_seed, ensure_dir, save_class_labels, save_json


DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models")
OUTPUT_DIR = Path("outputs/reports")

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
VALIDATION_SPLIT = 0.2
SEED = 42
EPOCHS = 10


def main():
    set_seed(SEED)
    ensure_dir(MODEL_DIR)
    ensure_dir(OUTPUT_DIR)

    print("Loading dataset...")
    train_ds, val_ds, class_names = load_datasets(
        data_dir=str(DATA_DIR),
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        validation_split=VALIDATION_SPLIT,
        seed=SEED
    )

    train_ds, val_ds = optimize_datasets(train_ds, val_ds)

    print("Classes:", class_names)
    num_classes = len(class_names)

    print("Building model...")
    model, base_model = build_transfer_learning_model(
        input_shape=IMAGE_SIZE + (3,),
        num_classes=num_classes
    )

    augmentation = get_data_augmentation()

    inputs = tf.keras.Input(shape=IMAGE_SIZE + (3,))
    x = augmentation(inputs)
    x = model(x)
    final_model = tf.keras.Model(inputs, x, name="augmented_classifier")

    final_model = compile_model(final_model, learning_rate=0.001)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_DIR / "best_model.h5"),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=2,
            verbose=1
        )
    ]

    print("Training started...")
    history = final_model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks
    )

    print("Saving final model...")
    final_model.save(MODEL_DIR / "trained_model.h5")
    save_class_labels(class_names, MODEL_DIR / "labels.txt")

    history_dict = {
        "accuracy": [float(x) for x in history.history.get("accuracy", [])],
        "val_accuracy": [float(x) for x in history.history.get("val_accuracy", [])],
        "loss": [float(x) for x in history.history.get("loss", [])],
        "val_loss": [float(x) for x in history.history.get("val_loss", [])]
    }
    save_json(history_dict, OUTPUT_DIR / "training_history.json")

    print("Training completed successfully.")
    print(f"Best model saved at: {MODEL_DIR / 'best_model.h5'}")
    print(f"Final model saved at: {MODEL_DIR / 'trained_model.h5'}")


if __name__ == "__main__":
    main()