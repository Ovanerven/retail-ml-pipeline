import pytest
from unittest.mock import patch, MagicMock, mock_open
import json
from pyspark.ml import PipelineModel
from src.prediction_service import PredictionService
from configs.config import MODEL_PATH, MODEL_METADATA_PATH


@pytest.fixture
def mock_model_metadata():
    return {
        "feature_columns": [
            "mean_invoice_value",
            "value_trend",
            "invoice_value_slope",
            "days_since_last",
            "avg_unique_items",
        ],
        "model_type": "RandomForestClassifier",
        "num_classes": 3
    }


@patch('builtins.open', new_callable=mock_open)
@patch('src.prediction_service.PipelineModel.load')
@patch('src.prediction_service.SparkSession.builder')
def test_prediction_service_initialization(mock_spark_builder, mock_model_load, mock_file, mock_model_metadata):
    mock_model = MagicMock()
    mock_model_load.return_value = mock_model
    
    mock_file.return_value.read.return_value = json.dumps(mock_model_metadata)
    
    service = PredictionService()
    
    assert service.model is not None
    assert service.feature_columns == mock_model_metadata["feature_columns"]


@patch('builtins.open', new_callable=mock_open)
@patch('src.prediction_service.PipelineModel.load')
def test_predict_returns_prediction(mock_model_load, mock_file, mock_model_metadata):
    mock_model = MagicMock()
    mock_predictions_df = MagicMock()
    mock_row = MagicMock()
    mock_row.prediction = 1
    mock_probability = MagicMock()
    mock_probability.toArray.return_value = [0.1, 0.8, 0.1]
    mock_row.probability = mock_probability
    
    mock_predictions_df.select.return_value.collect.return_value = [mock_row]
    mock_model.transform.return_value = mock_predictions_df
    
    mock_model_load.return_value = mock_model
    
    mock_file.return_value.read.return_value = json.dumps(mock_model_metadata)
    
    service = PredictionService()
    df = MagicMock()
    df.columns = ["mean_invoice_value"]
    df.withColumn.return_value = df
    spark = MagicMock()
    spark.createDataFrame.return_value = df
    service.spark = spark
    service.model = mock_model
    service.feature_columns = mock_model_metadata["feature_columns"]
    
    features = {
        "mean_invoice_value": 50.0,
        "days_since_last": 5.0
    }
    
    result = service.predict(features)
    
    assert "predicted_class" in result
    assert "probabilities" in result
    assert "missing_features" in result


@patch('builtins.open', new_callable=mock_open)
@patch('src.prediction_service.PipelineModel.load')
def test_predict_handles_missing_features(mock_model_load, mock_file, mock_model_metadata):
    mock_model = MagicMock()
    mock_predictions_df = MagicMock()
    mock_row = MagicMock()
    mock_row.prediction = 0
    mock_probability = MagicMock()
    mock_probability.toArray.return_value = [0.9, 0.05, 0.05]
    mock_row.probability = mock_probability
    
    mock_predictions_df.select.return_value.collect.return_value = [mock_row]
    mock_model.transform.return_value = mock_predictions_df
    
    mock_model_load.return_value = mock_model
    
    mock_file.return_value.read.return_value = json.dumps(mock_model_metadata)
    
    service = PredictionService()
    df = MagicMock()
    df.columns = ["mean_invoice_value"]
    df.withColumn.return_value = df
    spark = MagicMock()
    spark.createDataFrame.return_value = df
    service.spark = spark
    service.model = mock_model
    service.feature_columns = mock_model_metadata["feature_columns"]
    
    features = {
        "mean_invoice_value": 50.0
    }
    
    result = service.predict(features)
    
    assert "predicted_class" in result
    assert result["missing_features"]


@patch('builtins.open', new_callable=mock_open)
@patch('src.prediction_service.PipelineModel.load')
def test_predict_batch_returns_multiple_predictions(mock_model_load, mock_file, mock_model_metadata):
    mock_model = MagicMock()
    mock_predictions_df = MagicMock()
    
    mock_row1 = MagicMock()
    mock_row1.prediction = 1
    mock_prob1 = MagicMock()
    mock_prob1.toArray.return_value = [0.1, 0.8, 0.1]
    mock_row1.probability = mock_prob1
    
    mock_row2 = MagicMock()
    mock_row2.prediction = 2
    mock_prob2 = MagicMock()
    mock_prob2.toArray.return_value = [0.1, 0.1, 0.8]
    mock_row2.probability = mock_prob2
    
    mock_predictions_df.select.return_value.collect.return_value = [mock_row1, mock_row2]
    mock_model.transform.return_value = mock_predictions_df
    
    mock_model_load.return_value = mock_model
    
    mock_file.return_value.read.return_value = json.dumps(mock_model_metadata)
    
    service = PredictionService()
    df = MagicMock()
    df.columns = ["mean_invoice_value"]
    df.withColumn.return_value = df
    spark = MagicMock()
    spark.createDataFrame.return_value = df
    service.spark = spark
    service.model = mock_model
    service.feature_columns = mock_model_metadata["feature_columns"]
    
    features_list = [
        {"mean_invoice_value": 50.0},
        {"mean_invoice_value": 150.0}
    ]
    
    results = service.predict_batch(features_list)
    
    assert len(results) == 2
    assert "predicted_class" in results[0]
    assert "predicted_class" in results[1]
    assert "missing_features" in results[0]

