import tensorflow as tf

from src.model import (
    build_transfer_learning_model,
    build_custom_cnn,
    compile_model
)


def test_build_transfer_learning_model():
    model, base_model = build_transfer_learning_model(
        input_shape=(224, 224, 3),
        num_classes=3
    )

    assert model is not None
    assert base_model is not None
    assert isinstance(model, tf.keras.Model)
    assert model.output_shape[-1] == 3


def test_build_custom_cnn():
    model = build_custom_cnn(
        input_shape=(224, 224, 3),
        num_classes=4
    )

    assert model is not None
    assert isinstance(model, tf.keras.Model)
    assert model.output_shape[-1] == 4


def test_compile_model():
    model = build_custom_cnn(
        input_shape=(224, 224, 3),
        num_classes=2
    )
    compiled_model = compile_model(model, learning_rate=0.001)

    assert compiled_model.optimizer is not None
    assert compiled_model.loss == "sparse_categorical_crossentropy"