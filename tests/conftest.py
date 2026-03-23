from pathlib import Path
import shutil
import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def temp_dataset_dir(tmp_path):
    """
    Create a temporary dataset directory with two classes and sample images.

    Structure:
    tmp_path/
        data/
            cat/
            dog/
    """
    data_dir = tmp_path / "data"
    class_names = ["cat", "dog"]

    for class_name in class_names:
        class_dir = data_dir / class_name
        class_dir.mkdir(parents=True, exist_ok=True)

        for i in range(3):
            image = Image.fromarray(
                np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            )
            image.save(class_dir / f"{class_name}_{i}.jpg")

    return data_dir


@pytest.fixture
def sample_image_file(tmp_path):
    """
    Create a single temporary image file.
    """
    image_path = tmp_path / "sample.jpg"
    image = Image.fromarray(
        np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)
    )
    image.save(image_path)
    return image_path


@pytest.fixture
def output_image_file(tmp_path):
    """
    Output path for processed image.
    """
    return tmp_path / "processed" / "sample_processed.jpg"