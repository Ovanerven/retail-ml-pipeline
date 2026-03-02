import json
import os
import shutil
import time
from pathlib import Path
from flask import Flask, request, jsonify
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
from configs.config import API_HOST, API_PORT, TRAINING_METRICS_PATH
from src.prediction_service import PredictionService

app = Flask(__name__)

_prediction_service = None
_bootstrapped = False


def _copy_tree_contents(src: Path, dst: Path):
    if not src.exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        target = dst / item.name
        if target.exists():
            continue
        if item.is_dir():
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)


def _bootstrap_once():
    global _bootstrapped
    if _bootstrapped:
        return
    _bootstrapped = True
    _copy_tree_contents(Path("/seed/models"), Path("/app/models"))
    _copy_tree_contents(Path("/seed/artifacts"), Path("/app/artifacts"))

def get_prediction_service():
    global _prediction_service
    if _prediction_service is None:
        _bootstrap_once()
        _prediction_service = PredictionService()
    return _prediction_service

ml_requests_total = Counter("ml_requests_total", "Total ML API requests", ["status", "endpoint"])
ml_request_latency_seconds = Histogram("ml_request_latency_seconds", "ML request latency seconds", ["endpoint"])
ml_predictions_total = Counter("ml_predictions_total", "Total predictions", ["class"])
ml_prediction_confidence = Histogram("ml_prediction_confidence", "Max predicted probability")
ml_insufficient_history_total = Counter("ml_insufficient_history_total", "Total requests with missing features")
ml_feature_mean_invoice_value = Histogram("ml_feature_mean_invoice_value", "mean_invoice_value at inference", buckets=(0, 50, 100, 200, 300, 500, 800, 1200, 2000, 5000))
ml_feature_value_trend = Histogram("ml_feature_value_trend", "value_trend at inference", buckets=(-1.0, -0.5, -0.25, -0.1, 0.0, 0.1, 0.25, 0.5, 1.0))
ml_feature_invoice_value_slope = Histogram("ml_feature_invoice_value_slope", "invoice_value_slope at inference", buckets=(-0.3, -0.15, -0.08, -0.03, 0.0, 0.03, 0.08, 0.15, 0.3))
ml_feature_days_since_last = Histogram("ml_feature_days_since_last", "days_since_last at inference", buckets=(0, 1, 3, 7, 14, 30, 60, 90, 180, 365))
ml_feature_avg_unique_items = Histogram("ml_feature_avg_unique_items", "avg_unique_items at inference", buckets=(0, 1, 2, 3, 5, 8, 12, 20, 40))
ml_training_last_success_timestamp = Gauge("ml_training_last_success_timestamp", "Last successful training time (unix)")
ml_eval_f1 = Gauge("ml_eval_f1", "Model evaluation F1 score")
ml_eval_accuracy = Gauge("ml_eval_accuracy", "Model evaluation accuracy")
ml_label_q1 = Gauge("ml_label_q1", "Label threshold Q1")
ml_label_q2 = Gauge("ml_label_q2", "Label threshold Q2")
ml_training_cleaning_filter_rate = Gauge("ml_training_cleaning_filter_rate", "Fraction of raw rows dropped by preprocessing filters")
_nan = float("nan")
_training_gauges = {
    "last_success_timestamp": ml_training_last_success_timestamp,
    "eval_f1": ml_eval_f1,
    "eval_accuracy": ml_eval_accuracy,
    "label_q1": ml_label_q1,
    "label_q2": ml_label_q2,
    "cleaning_filter_rate": ml_training_cleaning_filter_rate,
}
for g in _training_gauges.values():
    g.set(_nan)


def _class_label(predicted_class):
    try:
        value = int(predicted_class)
    except Exception:
        return "unknown"
    if value == 0:
        return "low"
    if value == 1:
        return "medium"
    if value == 2:
        return "high"
    return "unknown"


def _extract_float(features, key):
    if not isinstance(features, dict):
        return None
    value = features.get(key)
    if value is None:
        return None
    try:
        return float(value)
    except Exception:
        return None


def _observe_features(features):
    for key, hist in (
        ("mean_invoice_value", ml_feature_mean_invoice_value),
        ("value_trend", ml_feature_value_trend),
        ("invoice_value_slope", ml_feature_invoice_value_slope),
        ("avg_unique_items", ml_feature_avg_unique_items),
        ("days_since_last", ml_feature_days_since_last),
    ):
        value = _extract_float(features, key)
        if value is not None:
            hist.observe(value)


def _refresh_training_metrics():
    try:
        path = str(TRAINING_METRICS_PATH)
        if not os.path.exists(path):
            for g in _training_gauges.values():
                g.set(_nan)
            return
        with open(path, "r") as f:
            payload = json.load(f)
        for key, gauge in _training_gauges.items():
            value = payload.get(key)
            if value is not None:
                gauge.set(float(value))
    except Exception:
        for g in _training_gauges.values():
            g.set(_nan)
        return


@app.route('/health', methods=['GET'])
def health():
    ml_requests_total.labels(status="200", endpoint="/health").inc()
    return jsonify({"status": "healthy"}), 200


@app.route('/predict', methods=['POST'])
def predict():
    start = time.perf_counter()
    try:
        data = request.get_json(silent=True) or {}
        features = data.get("features") if isinstance(data.get("features"), dict) else data
        service = get_prediction_service()
        result = service.predict(features)
        missing = result.get("missing_features") or []
        if missing:
            ml_insufficient_history_total.inc()
        _observe_features(features)
        probs = result.get("probabilities") or []
        if probs:
            ml_prediction_confidence.observe(float(max(probs)))
        ml_predictions_total.labels(**{"class": _class_label(result["predicted_class"])}).inc()
        ml_requests_total.labels(status="200", endpoint="/predict").inc()
        return jsonify(result), 200
    except Exception as e:
        ml_requests_total.labels(status="500", endpoint="/predict").inc()
        return jsonify({"error": str(e)}), 500
    finally:
        ml_request_latency_seconds.labels(endpoint="/predict").observe(time.perf_counter() - start)


@app.route('/predict_batch', methods=['POST'])
def predict_batch():
    start = time.perf_counter()
    try:
        data = request.get_json(silent=True) or {}
        features_list = data.get("features_list", [])
        service = get_prediction_service()
        results = service.predict_batch(features_list)
        missing_any = False
        for features in features_list:
            _observe_features(features)
        for result in results:
            missing = result.get("missing_features") or []
            if missing:
                missing_any = True
            probs = result.get("probabilities") or []
            if probs:
                ml_prediction_confidence.observe(float(max(probs)))
            ml_predictions_total.labels(**{"class": _class_label(result["predicted_class"])}).inc()
        if missing_any:
            ml_insufficient_history_total.inc()
        ml_requests_total.labels(status="200", endpoint="/predict_batch").inc()
        return jsonify({"predictions": results}), 200
    except Exception as e:
        ml_requests_total.labels(status="500", endpoint="/predict_batch").inc()
        return jsonify({"error": str(e)}), 500
    finally:
        ml_request_latency_seconds.labels(endpoint="/predict_batch").observe(time.perf_counter() - start)


@app.route("/alerts", methods=["POST"])
def alerts():
    payload = request.get_json(silent=True) or {}
    ml_requests_total.labels(status="200", endpoint="/alerts").inc()
    return jsonify({"status": "ok"}), 200


@app.route("/reload", methods=["POST"])
def reload_model():
    global _prediction_service
    if _prediction_service is not None:
        try:
            _prediction_service.stop()
        except Exception:
            pass
    _prediction_service = None
    ml_requests_total.labels(status="200", endpoint="/reload").inc()
    return jsonify({"status": "reloaded"}), 200


@app.route('/metrics', methods=['GET'])
def metrics():
    _refresh_training_metrics()
    return generate_latest(), 200, {'Content-Type': CONTENT_TYPE_LATEST}


if __name__ == '__main__':
    app.run(host=API_HOST, port=API_PORT, debug=False)
