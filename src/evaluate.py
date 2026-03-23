from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from src.data_loader import load_datasets, optimize_datasets
from src.utils import load_class_labels, save_json


DATA_DIR = Path("data/processed")
MODEL_PATH = Path("models/best_model.h5")
LABELS_PATH = Path("models/labels.txt")
OUTPUT_REPORT = Path("outputs/reports/evaluation_report.json")

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
VALIDATION_SPLIT = 0.2
SEED = 42


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

    print("Loading validation dataset...")
    train_ds, val_ds, class_names = load_datasets(
        data_dir=str(DATA_DIR),
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        validation_split=VALIDATION_SPLIT,
        seed=SEED
    )

    train_ds, val_ds = optimize_datasets(train_ds, val_ds)

    print("Loading model...")
    model = tf.keras.models.load_model(MODEL_PATH)

    print("Evaluating model on validation set...")
    y_true = []
    y_pred = []

    for images, labels in val_ds:
        predictions = model.predict(images, verbose=0)
        predicted_classes = np.argmax(predictions, axis=1)

        y_true.extend(labels.numpy())
        y_pred.extend(predicted_classes)

    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True
    )

    matrix = confusion_matrix(y_true, y_pred)

    evaluation_results = {
        "classification_report": report,
        "confusion_matrix": matrix.tolist()
    }

    save_json(evaluation_results, OUTPUT_REPORT)

    print("Evaluation completed.")
    print("Classification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names))
    print("\nConfusion Matrix:")
    print(matrix)
    print(f"\nSaved evaluation report to: {OUTPUT_REPORT}")


if __name__ == "__main__":
    main()