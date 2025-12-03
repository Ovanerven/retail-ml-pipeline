"""Flask API for serving model predictions."""
from flask import Flask, request, jsonify
from http import HTTPStatus
import pickle
from pathlib import Path
from functools import lru_cache

app = Flask(__name__)


@lru_cache(maxsize=1)
def load_model(model_path: str = "models/model.pkl"):
    """
    Load trained model from disk (cached).
    
    Args:
        model_path: Path to the saved model
        
    Returns:
        Dictionary containing model and feature extractor
    """
    with open(model_path, 'rb') as f:
        artifacts = pickle.load(f)
    return artifacts


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint."""
    return "OK", HTTPStatus.OK


@app.route("/predict", methods=["POST"])
def predict():
    """
    Prediction endpoint.
    
    Expected JSON payload:
    {
        "features": {...}  # Feature values as key-value pairs
    }
    
    Returns:
        JSON with prediction
    """
    try:
        # Get request data
        data = request.get_json()
        
        if not data or 'features' not in data:
            return jsonify({
                "error": "Missing 'features' in request"
            }), HTTPStatus.BAD_REQUEST
        
        # Load model
        artifacts = load_model()
        model = artifacts['model']
        feature_extractor = artifacts['feature_extractor']
        
        # TODO: Convert input data to DataFrame and extract features
        # features = feature_extractor.transform(df)
        # prediction = model.predict(features)
        
        # Placeholder response
        prediction = 0
        
        return jsonify({"prediction": int(prediction)}), HTTPStatus.OK
    
    except Exception as e:
        return jsonify({
            "error": str(e)
        }), HTTPStatus.INTERNAL_SERVER_ERROR


@app.route("/reload", methods=["POST"])
def reload():
    """Reload the model from disk."""
    try:
        load_model.cache_clear()
        load_model()  # Reload
        return jsonify({
            "status": "success",
            "message": "Model reloaded successfully"
        }), HTTPStatus.OK
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), HTTPStatus.INTERNAL_SERVER_ERROR


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
