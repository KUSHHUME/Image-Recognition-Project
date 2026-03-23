from pathlib import Path
import numpy as np
from PIL import Image
import tensorflow as tf

from src.utils import load_class_labels


MODEL_PATH = Path("models/best_model.h5")
LABELS_PATH = Path("models/labels.txt")
IMAGE_SIZE = (224, 224)


def load_and_prepare_image(image_path: Path, target_size=(224, 224)):
    """
    Load and preprocess an image for prediction.
    """
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    with Image.open(image_path) as img:
        img = img.convert("RGB")
        img = img.resize(target_size)

    image_array = np.array(img, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)
    return image_array


def predict_image(image_path: str):
    """
    Predict class for a given image.
    """
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    class_names = load_class_labels(LABELS_PATH)
    model = tf.keras.models.load_model(MODEL_PATH)

    image_array = load_and_prepare_image(Path(image_path), IMAGE_SIZE)
    predictions = model.predict(image_array, verbose=0)

    predicted_index = int(np.argmax(predictions, axis=1)[0])
    confidence = float(np.max(predictions))

    return {
        "predicted_class": class_names[predicted_index],
        "confidence": round(confidence, 4),
        "all_probabilities": {
            class_names[i]: round(float(prob), 4)
            for i, prob in enumerate(predictions[0])
        }
    }


if __name__ == "__main__":
    test_image_path = "sample.jpg"  # replace with your image path
    result = predict_image(test_image_path)
    print("Prediction Result:")
    print(result)