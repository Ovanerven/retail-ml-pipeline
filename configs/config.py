from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
MODELS_DIR = BASE_DIR / "models"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

RAW_DATA_FILE_EXCEL = BASE_DIR / "data" / "raw" / "online_retail_II.xlsx"
RAW_DATA_FILE = BASE_DIR / "data" / "raw" / "online_retail_II.csv"

LABEL_QUANTILES = [0.33, 0.67]

SLIDING_WINDOW_SIZE = 5

TRAIN_TEST_SPLIT_RATIO = 0.8
RANDOM_SEED = 42

MODEL_PATH = MODELS_DIR / "retail_classifier_model"
MODEL_METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"
TRAINING_METRICS_PATH = ARTIFACTS_DIR / "training_metrics.json"
DATA_QUALITY_PATH = ARTIFACTS_DIR / "data_quality.json"
EVAL_METRICS_PATH = ARTIFACTS_DIR / "eval_metrics.json"
LABEL_THRESHOLDS_PATH = ARTIFACTS_DIR / "label_thresholds.json"
FEATURES_TRAIN_PATH = ARTIFACTS_DIR / "features_train"
FEATURES_TEST_PATH = ARTIFACTS_DIR / "features_test"
FEATURE_COLUMNS_PATH = ARTIFACTS_DIR / "feature_columns.json"
CANDIDATE_MODEL_PATH = MODELS_DIR / "candidate_model"
CANDIDATE_MODEL_METADATA_PATH = ARTIFACTS_DIR / "candidate_model_metadata.json"
CANDIDATE_VERSION_PATH = ARTIFACTS_DIR / "candidate_model_version.json"
F1_GATE_THRESHOLD = 0.55

SPARK_APP_NAME = "RetailValueClassification"
SPARK_MASTER = "local[*]"

API_HOST = "0.0.0.0"
API_PORT = 5001

RF_NUM_TREES = 100
RF_MAX_DEPTH = 10
RF_MIN_INSTANCES_PER_NODE = 5
RF_SUBSAMPLING_RATE = 1.0
