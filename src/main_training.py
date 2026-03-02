import argparse
import json
import shutil
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import requests
from pyspark.sql import SparkSession

from configs.config import (
    SPARK_APP_NAME,
    SPARK_MASTER,
    TRAIN_TEST_SPLIT_RATIO,
    RAW_DATA_FILE,
    RAW_DATA_FILE_EXCEL,
    FEATURES_TRAIN_PATH,
    FEATURES_TEST_PATH,
    FEATURE_COLUMNS_PATH,
    LABEL_THRESHOLDS_PATH,
    DATA_QUALITY_PATH,
    CANDIDATE_MODEL_PATH,
    CANDIDATE_MODEL_METADATA_PATH,
    CANDIDATE_VERSION_PATH,
    MODEL_PATH,
    MODEL_METADATA_PATH,
    TRAINING_METRICS_PATH,
    EVAL_METRICS_PATH,
    F1_GATE_THRESHOLD,
)
from src.customer_segmentation import prepare_customer_windows
from src.data_processing import (
    load_csv_data,
    load_excel_data,
    clean_data,
    aggregate_invoices,
    create_value_labels,
    compute_label_thresholds,
)
from src.feature_engineering import extract_all_features, get_feature_column_names
from src.model_training import time_based_split, train_model, save_model, evaluate_model


def _spark(app_suffix: str):
    return (
        SparkSession.builder.appName(f"{SPARK_APP_NAME}_{app_suffix}")
        .master(SPARK_MASTER)
        .config("spark.jars.packages", "com.crealytics:spark-excel_2.12:3.3.1_0.18.5")
        .getOrCreate()
    )


def build_features():
    spark = _spark("BuildFeatures")
    use_csv = Path(str(RAW_DATA_FILE)).exists()
    df_raw = load_csv_data(spark, RAW_DATA_FILE) if use_csv else load_excel_data(spark, RAW_DATA_FILE_EXCEL)
    raw_rows = int(df_raw.count())
    df_clean = clean_data(df_raw)
    cleaned_rows = int(df_clean.count())
    cleaning_filter_rate = 0.0 if raw_rows == 0 else 1.0 - (cleaned_rows / float(raw_rows))
    df = aggregate_invoices(df_clean)
    df_windowed = prepare_customer_windows(df)
    train_windowed, test_windowed = time_based_split(df_windowed, TRAIN_TEST_SPLIT_RATIO)
    q1, q2 = compute_label_thresholds(train_windowed)
    train_labeled = create_value_labels(train_windowed, thresholds=(q1, q2))
    test_labeled = create_value_labels(test_windowed, thresholds=(q1, q2))
    train_features = extract_all_features(train_labeled)
    test_features = extract_all_features(test_labeled)
    tmp_train = Path("/tmp") / f"features_train_{uuid.uuid4().hex}"
    tmp_test = Path("/tmp") / f"features_test_{uuid.uuid4().hex}"
    train_features.write.mode("overwrite").parquet(str(tmp_train))
    test_features.write.mode("overwrite").parquet(str(tmp_test))
    FEATURES_TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    if Path(str(FEATURES_TRAIN_PATH)).exists():
        shutil.rmtree(Path(str(FEATURES_TRAIN_PATH)))
    if Path(str(FEATURES_TEST_PATH)).exists():
        shutil.rmtree(Path(str(FEATURES_TEST_PATH)))
    shutil.move(str(tmp_train), str(FEATURES_TRAIN_PATH))
    shutil.move(str(tmp_test), str(FEATURES_TEST_PATH))
    feature_cols = get_feature_column_names()
    FEATURE_COLUMNS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(FEATURE_COLUMNS_PATH, "w") as f:
        json.dump(feature_cols, f)
    LABEL_THRESHOLDS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LABEL_THRESHOLDS_PATH, "w") as f:
        json.dump({"q1": float(q1), "q2": float(q2)}, f)
    DATA_QUALITY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(DATA_QUALITY_PATH, "w") as f:
        json.dump(
            {
                "raw_rows": raw_rows,
                "cleaned_rows": cleaned_rows,
                "cleaning_filter_rate": float(cleaning_filter_rate),
            },
            f,
        )
    spark.stop()


def train_candidate_model():
    spark = _spark("TrainCandidate")
    if not Path(str(FEATURES_TRAIN_PATH)).exists():
        raise FileNotFoundError(f"Missing features at {FEATURES_TRAIN_PATH}")
    train_df = spark.read.parquet(str(FEATURES_TRAIN_PATH))
    test_df = spark.read.parquet(str(FEATURES_TEST_PATH))
    with open(FEATURE_COLUMNS_PATH, "r") as f:
        feature_cols = json.load(f)
    model, _ = train_model(train_df, test_df, feature_cols)
    save_model(model, feature_cols, model_path=CANDIDATE_MODEL_PATH, metadata_path=CANDIDATE_MODEL_METADATA_PATH)
    version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    CANDIDATE_VERSION_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CANDIDATE_VERSION_PATH, "w") as f:
        json.dump({"model_version": version}, f)
    spark.stop()


def evaluate_candidate_model():
    from pyspark.ml import PipelineModel

    spark = _spark("EvaluateCandidate")
    test_df = spark.read.parquet(str(FEATURES_TEST_PATH))
    model = PipelineModel.load(str(CANDIDATE_MODEL_PATH))
    predictions = model.transform(test_df)
    metrics = evaluate_model(predictions)
    with open(CANDIDATE_VERSION_PATH, "r") as f:
        version_payload = json.load(f)
    payload = {"metrics": metrics, "model_version": version_payload.get("model_version")}
    EVAL_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(EVAL_METRICS_PATH, "w") as f:
        json.dump(payload, f)
    spark.stop()


def gate():
    with open(EVAL_METRICS_PATH, "r") as f:
        payload = json.load(f)
    f1 = float(payload.get("metrics", {}).get("f1", 0.0))
    if f1 < float(F1_GATE_THRESHOLD):
        raise ValueError(f"F1 gate failed: f1={f1} threshold={float(F1_GATE_THRESHOLD)}")


def promote_model():
    active_model_path = Path(str(MODEL_PATH))
    candidate_path = Path(str(CANDIDATE_MODEL_PATH))
    if not candidate_path.exists():
        raise FileNotFoundError(f"Missing candidate model at {candidate_path}")
    if active_model_path.exists():
        shutil.rmtree(active_model_path)
    shutil.copytree(str(candidate_path), str(active_model_path))
    candidate_meta = Path(str(CANDIDATE_MODEL_METADATA_PATH))
    if candidate_meta.exists():
        Path(str(MODEL_METADATA_PATH)).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(candidate_meta), str(MODEL_METADATA_PATH))


def publish_metrics():
    with open(EVAL_METRICS_PATH, "r") as f:
        eval_payload = json.load(f)
    with open(LABEL_THRESHOLDS_PATH, "r") as f:
        thresholds = json.load(f)
    with open(DATA_QUALITY_PATH, "r") as f:
        quality = json.load(f)
    payload = {
        "last_success_timestamp": float(time.time()),
        "model_version": eval_payload.get("model_version"),
        "eval_f1": float(eval_payload.get("metrics", {}).get("f1", 0.0)),
        "eval_accuracy": float(eval_payload.get("metrics", {}).get("accuracy", 0.0)),
        "label_q1": float(thresholds.get("q1", 0.0)),
        "label_q2": float(thresholds.get("q2", 0.0)),
        "cleaning_filter_rate": float(quality.get("cleaning_filter_rate", 0.0)),
    }
    TRAINING_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = Path(str(TRAINING_METRICS_PATH)).with_suffix(".tmp")
    with open(tmp_path, "w") as f:
        json.dump(payload, f)
    tmp_path.replace(Path(str(TRAINING_METRICS_PATH)))
    try:
        requests.post("http://api:5001/reload", timeout=10)
    except Exception:
        return


def run_training_pipeline():
    build_features()
    train_candidate_model()
    evaluate_candidate_model()
    gate()
    promote_model()
    publish_metrics()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-features", action="store_true")
    parser.add_argument("--train-model", action="store_true")
    parser.add_argument("--evaluate-model", action="store_true")
    parser.add_argument("--gate", action="store_true")
    parser.add_argument("--promote-model", action="store_true")
    parser.add_argument("--publish-metrics", action="store_true")
    parser.add_argument("--run-all", action="store_true")
    args = parser.parse_args()

    if args.run_all or not any(vars(args).values()):
        run_training_pipeline()
        return
    if args.build_features:
        build_features()
    if args.train_model:
        train_candidate_model()
    if args.evaluate_model:
        evaluate_candidate_model()
    if args.gate:
        gate()
    if args.promote_model:
        promote_model()
    if args.publish_metrics:
        publish_metrics()


if __name__ == "__main__":
    main()
