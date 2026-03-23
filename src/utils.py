from pathlib import Path
import json
import random
import numpy as np
import tensorflow as tf


def set_seed(seed: int = 42) -> None:
    """
    Set random seed for reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def ensure_dir(path: Path) -> None:
    """
    Create directory if it does not exist.
    """
    path.mkdir(parents=True, exist_ok=True)


def save_class_labels(class_names, output_file: Path) -> None:
    """
    Save class labels to a text file.
    """
    ensure_dir(output_file.parent)
    with open(output_file, "w", encoding="utf-8") as f:
        for label in class_names:
            f.write(f"{label}\n")


def load_class_labels(label_file: Path):
    """
    Load class labels from a text file.
    """
    if not label_file.exists():
        raise FileNotFoundError(f"Label file not found: {label_file}")

    with open(label_file, "r", encoding="utf-8") as f:
        labels = [line.strip() for line in f if line.strip()]
    return labels


def save_json(data: dict, output_file: Path) -> None:
    """
    Save dictionary data as JSON.
    """
    ensure_dir(output_file.parent)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)


def load_json(input_file: Path) -> dict:
    """
    Load JSON file.
    """
    if not input_file.exists():
        raise FileNotFoundError(f"JSON file not found: {input_file}")

    with open(input_file, "r", encoding="utf-8") as f:
        return json.load(f)