from pathlib import Path
import sys
import uuid
import logging

from flask import Flask, render_template, request, url_for, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename
from PIL import Image
import numpy as np
import tensorflow as tf

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.model_manager import ModelManager

APP_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = APP_DIR / "static" / "uploads"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
IMAGE_SIZE = (224, 224)

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

# Configure Flask with correct template folder
app = Flask(__name__, template_folder=str(APP_DIR / "frontend"), static_folder=str(APP_DIR / "frontend"))
CORS(app)
app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB

# Initialize prediction service
class PredictionService:
    """Handles model loading and image prediction."""
    
    def __init__(self, model_dir: str = "models"):
        self.manager = ModelManager(model_dir=model_dir)
        self.model = self.manager.load_best_model()
        self.labels = self.manager.load_labels()
    
    def prepare_image(self, image_path: Path) -> np.ndarray:
        """Load and preprocess image for model prediction."""
        with Image.open(image_path) as img:
            img = img.convert("RGB")
            img = img.resize(IMAGE_SIZE)
            img_array = np.array(img) / 255.0
            return np.expand_dims(img_array, axis=0)
    
    def predict(self, image_path: Path) -> dict:
        """Predict class of image."""
        img_array = self.prepare_image(image_path)
        predictions = self.model.predict(img_array, verbose=0)
        class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][class_idx]) * 100
        
        predicted_class = self.labels[class_idx] if class_idx < len(self.labels) else "Unknown"
        
        return {
            "predicted_class": predicted_class,
            "confidence": round(confidence, 2)
        }

# Initialize the prediction service
prediction_service = None
try:
    prediction_service = PredictionService(model_dir=str(PROJECT_ROOT / "models"))
except Exception as e:
    print(f"Warning: Could not load model - {e}")

def allowed_file(filename):
    """Check if uploaded file extension is allowed."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    """Handle image prediction requests."""
    try:
        if prediction_service is None:
            return jsonify({"error": "Model not loaded. Please train the model first."}), 500
        
        if "image" not in request.files:
            return jsonify({"error": "No image uploaded"}), 400
        
        file = request.files["image"]
        
        if file.filename == "":
            return jsonify({"error": "No file selected"}), 400
        
        if not allowed_file(file.filename):
            return jsonify({"error": "Unsupported file type. Please upload PNG, JPG, JPEG, or WEBP."}), 400
        
        # Save the uploaded file
        original_name = secure_filename(file.filename)
        extension = original_name.rsplit(".", 1)[1].lower()
        unique_filename = f"{uuid.uuid4().hex}.{extension}"
        save_path = UPLOAD_FOLDER / unique_filename
        file.save(save_path)
        
        # Make prediction
        result = prediction_service.predict(save_path)
        
        return jsonify({
            "prediction": result["predicted_class"],
            "confidence": result["confidence"]
        }), 200
    
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

if __name__ == "__main__":
    app.run(debug=False)