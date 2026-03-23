from __future__ import annotations

from pathlib import Path
import tensorflow as tf

from src.utils import load_class_labels


class ModelManager:
    """Helper for loading models and label metadata."""

    def __init__(self, model_dir: str | Path = "models"):
        self.model_dir = Path(model_dir)
        self.model_path = self.model_dir / "trained_model.h5"
        self.labels_path = self.model_dir / "labels.txt"

    def load_best_model(self) -> tf.keras.Model:
        """Load the best-trained Keras model."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        return tf.keras.models.load_model(self.model_path, safe_mode=False, custom_objects={'TrueDivide': tf.keras.layers.Lambda(lambda x: x / 127.5 - 1)})

    def load_labels(self) -> list[str]:
        """Load class labels corresponding to the model outputs."""
        return load_class_labels(self.labels_path)
