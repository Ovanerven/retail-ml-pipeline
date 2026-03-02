import json
import re
import sys
from unittest.mock import MagicMock, patch

import pytest

import src.main_training as mt


def test_run_training_pipeline_calls_all_steps():
    with (
        patch.object(mt, "build_features") as build_features,
        patch.object(mt, "train_candidate_model") as train_candidate_model,
        patch.object(mt, "evaluate_candidate_model") as evaluate_candidate_model,
        patch.object(mt, "gate") as gate,
        patch.object(mt, "promote_model") as promote_model,
        patch.object(mt, "publish_metrics") as publish_metrics,
    ):
        mt.run_training_pipeline()
    build_features.assert_called_once()
    train_candidate_model.assert_called_once()
    evaluate_candidate_model.assert_called_once()
    gate.assert_called_once()
    promote_model.assert_called_once()
    publish_metrics.assert_called_once()


@pytest.mark.parametrize(
    "argv,expected_calls",
    [
        (["prog"], {"run_training_pipeline": 1}),
        (["prog", "--run-all"], {"run_training_pipeline": 1}),
        (["prog", "--build-features"], {"build_features": 1}),
        (["prog", "--train-model"], {"train_candidate_model": 1}),
        (["prog", "--evaluate-model"], {"evaluate_candidate_model": 1}),
        (["prog", "--gate"], {"gate": 1}),
        (["prog", "--promote-model"], {"promote_model": 1}),
        (["prog", "--publish-metrics"], {"publish_metrics": 1}),
        (["prog", "--build-features", "--train-model"], {"build_features": 1, "train_candidate_model": 1}),
    ],
)
def test_main_dispatches_steps(argv, expected_calls):
    stubs = {
        "run_training_pipeline": MagicMock(),
        "build_features": MagicMock(),
        "train_candidate_model": MagicMock(),
        "evaluate_candidate_model": MagicMock(),
        "gate": MagicMock(),
        "promote_model": MagicMock(),
        "publish_metrics": MagicMock(),
    }
    with (
        patch.object(sys, "argv", argv),
        patch.object(mt, "run_training_pipeline", stubs["run_training_pipeline"]),
        patch.object(mt, "build_features", stubs["build_features"]),
        patch.object(mt, "train_candidate_model", stubs["train_candidate_model"]),
        patch.object(mt, "evaluate_candidate_model", stubs["evaluate_candidate_model"]),
        patch.object(mt, "gate", stubs["gate"]),
        patch.object(mt, "promote_model", stubs["promote_model"]),
        patch.object(mt, "publish_metrics", stubs["publish_metrics"]),
    ):
        mt.main()
    for name, stub in stubs.items():
        assert stub.call_count == expected_calls.get(name, 0)


def _spark_stub():
    spark = MagicMock()
    spark.stop = MagicMock()
    spark.read.parquet = MagicMock()
    return spark


def _df_with_count(n: int):
    df = MagicMock()
    df.count.return_value = n
    df.select.return_value.distinct.return_value.count.return_value = n
    df.write.mode.return_value.parquet = MagicMock()
    return df


def test_build_features_writes_artifacts(tmp_path, monkeypatch):
    spark = _spark_stub()
    monkeypatch.setattr(mt, "_spark", lambda _: spark)

    raw_csv = tmp_path / "raw.csv"
    raw_csv.write_text("Invoice,StockCode,Description,Quantity,InvoiceDate,Price,Customer ID,Country\n")
    monkeypatch.setattr(mt, "RAW_DATA_FILE", raw_csv)
    monkeypatch.setattr(mt, "RAW_DATA_FILE_EXCEL", tmp_path / "raw.xlsx")

    df_raw = _df_with_count(100)
    df_clean = _df_with_count(80)
    df_agg = _df_with_count(50)
    df_windowed = _df_with_count(10)
    train_windowed = _df_with_count(8)
    test_windowed = _df_with_count(2)
    train_labeled = _df_with_count(8)
    test_labeled = _df_with_count(2)
    train_features = _df_with_count(8)
    test_features = _df_with_count(2)

    monkeypatch.setattr(mt, "load_csv_data", lambda _spark, _path: df_raw)
    monkeypatch.setattr(mt, "load_excel_data", lambda _spark, _path: df_raw)
    monkeypatch.setattr(mt, "clean_data", lambda df: df_clean)
    monkeypatch.setattr(mt, "aggregate_invoices", lambda df: df_agg)
    monkeypatch.setattr(mt, "prepare_customer_windows", lambda df: df_windowed)
    monkeypatch.setattr(mt, "time_based_split", lambda df, ratio: (train_windowed, test_windowed))
    monkeypatch.setattr(mt, "compute_label_thresholds", lambda df: (1.0, 2.0))
    monkeypatch.setattr(mt, "create_value_labels", lambda df, thresholds: train_labeled if df is train_windowed else test_labeled)
    monkeypatch.setattr(mt, "extract_all_features", lambda df: train_features if df is train_labeled else test_features)
    monkeypatch.setattr(mt, "get_feature_column_names", lambda: ["f1", "f2"])

    features_train = tmp_path / "features_train"
    features_test = tmp_path / "features_test"
    feature_cols_path = tmp_path / "feature_columns.json"
    label_thresholds_path = tmp_path / "label_thresholds.json"
    data_quality_path = tmp_path / "data_quality.json"
    monkeypatch.setattr(mt, "FEATURES_TRAIN_PATH", features_train)
    monkeypatch.setattr(mt, "FEATURES_TEST_PATH", features_test)
    monkeypatch.setattr(mt, "FEATURE_COLUMNS_PATH", feature_cols_path)
    monkeypatch.setattr(mt, "LABEL_THRESHOLDS_PATH", label_thresholds_path)
    monkeypatch.setattr(mt, "DATA_QUALITY_PATH", data_quality_path)

    monkeypatch.setattr(mt.uuid, "uuid4", lambda: type("U", (), {"hex": "abc"})())
    moved = []
    monkeypatch.setattr(mt.shutil, "move", lambda src, dst: moved.append((src, dst)))
    monkeypatch.setattr(mt.shutil, "rmtree", lambda p: None)

    mt.build_features()

    assert json.loads(feature_cols_path.read_text()) == ["f1", "f2"]
    assert json.loads(label_thresholds_path.read_text()) == {"q1": 1.0, "q2": 2.0}
    quality = json.loads(data_quality_path.read_text())
    assert quality["raw_rows"] == 100
    assert quality["cleaned_rows"] == 80
    assert moved
    spark.stop.assert_called_once()


def test_train_candidate_model_writes_version_file(tmp_path, monkeypatch):
    spark = _spark_stub()
    monkeypatch.setattr(mt, "_spark", lambda _: spark)

    features_train = tmp_path / "features_train"
    features_test = tmp_path / "features_test"
    features_train.mkdir()
    features_test.mkdir()
    monkeypatch.setattr(mt, "FEATURES_TRAIN_PATH", features_train)
    monkeypatch.setattr(mt, "FEATURES_TEST_PATH", features_test)

    feature_cols_path = tmp_path / "feature_columns.json"
    feature_cols_path.write_text(json.dumps(["a", "b"]))
    monkeypatch.setattr(mt, "FEATURE_COLUMNS_PATH", feature_cols_path)

    spark.read.parquet.side_effect = [_df_with_count(1), _df_with_count(1)]
    model = MagicMock()
    monkeypatch.setattr(mt, "train_model", lambda train_df, test_df, cols: (model, {}))
    monkeypatch.setattr(mt, "save_model", lambda m, cols, model_path=None, metadata_path=None: None)
    monkeypatch.setattr(mt, "CANDIDATE_MODEL_PATH", tmp_path / "candidate_model")
    monkeypatch.setattr(mt, "CANDIDATE_MODEL_METADATA_PATH", tmp_path / "candidate_model_metadata.json")

    version_path = tmp_path / "candidate_model_version.json"
    monkeypatch.setattr(mt, "CANDIDATE_VERSION_PATH", version_path)

    mt.train_candidate_model()

    payload = json.loads(version_path.read_text())
    assert re.fullmatch(r"\d{8}T\d{6}Z", payload["model_version"])
    spark.stop.assert_called_once()


def test_evaluate_candidate_model_writes_eval_metrics(tmp_path, monkeypatch):
    spark = _spark_stub()
    monkeypatch.setattr(mt, "_spark", lambda _: spark)
    spark.read.parquet.return_value = _df_with_count(1)

    candidate_version = tmp_path / "candidate_model_version.json"
    candidate_version.write_text(json.dumps({"model_version": "v1"}))
    monkeypatch.setattr(mt, "CANDIDATE_VERSION_PATH", candidate_version)

    candidate_model = tmp_path / "candidate_model"
    candidate_model.mkdir()
    monkeypatch.setattr(mt, "CANDIDATE_MODEL_PATH", candidate_model)

    eval_path = tmp_path / "eval_metrics.json"
    monkeypatch.setattr(mt, "EVAL_METRICS_PATH", eval_path)
    monkeypatch.setattr(mt, "FEATURES_TEST_PATH", tmp_path / "features_test")

    class FakeModel:
        def transform(self, df):
            return df

    class FakePipelineModel:
        @staticmethod
        def load(_path):
            return FakeModel()

    monkeypatch.setattr(mt, "evaluate_model", lambda predictions: {"f1": 0.9, "accuracy": 0.8})
    monkeypatch.setitem(__import__("sys").modules, "pyspark.ml", MagicMock(PipelineModel=FakePipelineModel))

    mt.evaluate_candidate_model()

    payload = json.loads(eval_path.read_text())
    assert payload["metrics"] == {"f1": 0.9, "accuracy": 0.8}
    assert payload["model_version"] == "v1"
    spark.stop.assert_called_once()


@pytest.mark.parametrize(
    "f1,threshold,should_raise",
    [
        (0.2, 0.5, True),
        (0.5, 0.5, False),
        (0.8, 0.5, False),
    ],
)
def test_gate_enforces_threshold(tmp_path, monkeypatch, f1, threshold, should_raise):
    eval_path = tmp_path / "eval_metrics.json"
    eval_path.write_text(json.dumps({"metrics": {"f1": f1}}))
    monkeypatch.setattr(mt, "EVAL_METRICS_PATH", eval_path)
    monkeypatch.setattr(mt, "F1_GATE_THRESHOLD", threshold)
    if should_raise:
        with pytest.raises(ValueError):
            mt.gate()
    else:
        mt.gate()


def test_promote_model_copies_candidate_and_metadata(tmp_path, monkeypatch):
    candidate_model = tmp_path / "candidate_model"
    active_model = tmp_path / "active_model"
    artifacts = tmp_path / "artifacts"
    candidate_meta = artifacts / "candidate_model_metadata.json"
    active_meta = artifacts / "model_metadata.json"
    (candidate_model / "subdir").mkdir(parents=True)
    (candidate_model / "subdir" / "part.txt").write_text("ok")
    artifacts.mkdir(parents=True)
    candidate_meta.write_text(json.dumps({"feature_cols": ["a", "b"]}))
    monkeypatch.setattr(mt, "CANDIDATE_MODEL_PATH", candidate_model)
    monkeypatch.setattr(mt, "MODEL_PATH", active_model)
    monkeypatch.setattr(mt, "CANDIDATE_MODEL_METADATA_PATH", candidate_meta)
    monkeypatch.setattr(mt, "MODEL_METADATA_PATH", active_meta)
    mt.promote_model()
    assert (active_model / "subdir" / "part.txt").read_text() == "ok"
    assert json.loads(active_meta.read_text()) == {"feature_cols": ["a", "b"]}


def test_publish_metrics_writes_training_metrics(tmp_path, monkeypatch):
    eval_path = tmp_path / "eval_metrics.json"
    thresholds_path = tmp_path / "label_thresholds.json"
    quality_path = tmp_path / "data_quality.json"
    training_metrics_path = tmp_path / "training_metrics.json"
    eval_path.write_text(json.dumps({"metrics": {"f1": 0.6, "accuracy": 0.7}, "model_version": "v1"}))
    thresholds_path.write_text(json.dumps({"q1": 10.0, "q2": 20.0}))
    quality_path.write_text(json.dumps({"cleaning_filter_rate": 0.1}))
    post = MagicMock()
    monkeypatch.setattr(mt, "requests", MagicMock(post=post))
    monkeypatch.setattr(mt, "EVAL_METRICS_PATH", eval_path)
    monkeypatch.setattr(mt, "LABEL_THRESHOLDS_PATH", thresholds_path)
    monkeypatch.setattr(mt, "DATA_QUALITY_PATH", quality_path)
    monkeypatch.setattr(mt, "TRAINING_METRICS_PATH", training_metrics_path)
    monkeypatch.setattr(mt.time, "time", lambda: 123.0)
    mt.publish_metrics()
    payload = json.loads(training_metrics_path.read_text())
    assert payload["last_success_timestamp"] == 123.0
    assert payload["model_version"] == "v1"
    assert payload["eval_f1"] == 0.6
    assert payload["eval_accuracy"] == 0.7
    assert payload["label_q1"] == 10.0
    assert payload["label_q2"] == 20.0
    assert payload["cleaning_filter_rate"] == 0.1
    post.assert_called_once()


