from pathlib import Path

path = Path(r"e:\My Projects\Image Rercoginition Project\tests\test_predict.py")
text = path.read_text(encoding="utf-8")
lines = text.splitlines(keepends=True)
start = None
for i, line in enumerate(lines):
    if line.startswith("def test_predict_image_with_mocked_manager"):
        start = i
        break

if start is None:
    raise SystemExit("Could not find test_predict_image_with_mocked_manager")

new_block = '''def test_predict_image_with_mocked_deps(monkeypatch, sample_image_file, tmp_path):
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
'''

lines = lines[:start] + [new_block]
path.write_text(''.join(lines), encoding="utf-8")
print("Updated test_predict.py")
