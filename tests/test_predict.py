from pathlib import Path
import numpy as np
from PIL import Image
import pytest

from src.predict import load_and_prepare_image


def test_load_and_prepare_image(sample_image_file):
    image_array = load_and_prepare_image(sample_image_file, target_size=(224, 224))

    assert image_array.shape == (1, 224, 224, 3)
    assert image_array.dtype == np.float32


def test_load_and_prepare_image_raises_for_missing_file(tmp_path):
    missing_file = tmp_path / "missing.jpg"

    with pytest.raises(FileNotFoundError):
        load_and_prepare_image(missing_file, target_size=(224, 224))


def test_predict_image_with_mocked_deps(monkeypatch, sample_image_file, tmp_path):
    from src import predict

    # Create dummy model and label files so predict_image will pass existence checks
    model_path = tmp_path / "best_model.h5"
    model_path.write_bytes(b"")

    labels_path = tmp_path / "labels.txt"
    labels_path.write_text("cat\ndog\nhorse\n")

    monkeypatch.setattr(predict, "MODEL_PATH", model_path)
    monkeypatch.setattr(predict, "LABELS_PATH", labels_path)

    # Patch the dependencies used in predict_image
    monkeypatch.setattr(predict, "load_class_labels", lambda _: ["cat", "dog", "horse"])

    class DummyModelForPredict:
        def predict(self, image_array, verbose=0):
            return np.array([[0.1, 0.8, 0.1]], dtype=np.float32)

    monkeypatch.setattr(predict.tf.keras.models, "load_model", lambda _: DummyModelForPredict())

    result = predict.predict_image(str(sample_image_file))

    assert isinstance(result, dict)
    assert result["predicted_class"] == "dog"
    assert "confidence" in result
    assert "all_probabilities" in result
    assert set(result["all_probabilities"].keys()) == {"cat", "dog", "horse"}
