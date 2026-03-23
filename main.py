from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict

import yaml


# ============================================
# Paths
# ============================================
PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


# ============================================
# Setup Functions
# ============================================
def setup_paths() -> None:
    """
    Ensure project root is in Python path.
    """
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))


def load_config() -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    """
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Config file not found: {CONFIG_PATH}")

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError("Invalid config.yaml format")

    return config


def setup_logging(config: Dict[str, Any]) -> None:
    """
    Configure logging system.
    """
    logging_config = config.get("logging", {})

    level = logging_config.get("level", "INFO").upper()
    log_file = PROJECT_ROOT / logging_config.get("log_file", "logs/app.log")

    log_file.parent.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(sys.stdout)
        ]
    )


# ============================================
# Commands
# ============================================
def run_train():
    from src.train import main as train_main

    logging.info("🚀 Starting training...")
    train_main()
    logging.info("✅ Training completed.")


def run_evaluate():
    from src.evaluate import main as evaluate_main

    logging.info("📊 Starting evaluation...")
    evaluate_main()
    logging.info("✅ Evaluation completed.")


def run_predict(image_path: str):
    from src.predict import predict_image

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    logging.info(f"🔍 Predicting image: {image_path}")

    result = predict_image(str(image_path))

    print("\n========== Prediction Result ==========")
    print(f"Class       : {result['predicted_class']}")
    print(f"Confidence  : {result['confidence']}")
    print("\nProbabilities:")
    for label, score in result["all_probabilities"].items():
        print(f"  {label:10s} -> {score}")
    print("======================================\n")


def run_app(config: Dict[str, Any]):
    from app.app import app

    app_config = config.get("app", {})

    host = app_config.get("host", "127.0.0.1")
    port = int(app_config.get("port", 5000))
    debug = bool(app_config.get("debug", True))

    logging.info(f"🌐 Starting Flask app on {host}:{port}")
    app.run(host=host, port=port, debug=debug)


# ============================================
# CLI Parser
# ============================================
def build_parser():
    parser = argparse.ArgumentParser(
        description="Image Recognition System CLI"
    )

    parser.add_argument(
        "command",
        choices=["train", "evaluate", "predict", "app"],
        help="Command to execute"
    )

    parser.add_argument(
        "--image",
        type=str,
        help="Path to image for prediction"
    )

    return parser


# ============================================
# Main Entry
# ============================================
def main():
    setup_paths()
    config = load_config()
    setup_logging(config)

    parser = build_parser()
    args = parser.parse_args()

    try:
        if args.command == "train":
            run_train()

        elif args.command == "evaluate":
            run_evaluate()

        elif args.command == "predict":
            if not args.image:
                raise ValueError("❌ Please provide --image path")
            run_predict(args.image)

        elif args.command == "app":
            run_app(config)

    except Exception as e:
        logging.exception("❌ Error occurred")
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()