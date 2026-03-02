import pytest
import json
from unittest.mock import patch, MagicMock
from src.main_api import app, get_prediction_service


@pytest.fixture
def client():
    with app.test_client() as client:
        yield client


@pytest.fixture(autouse=True)
def reset_prediction_service():
    import src.main_api
    src.main_api._prediction_service = None
    yield
    src.main_api._prediction_service = None


def test_health_endpoint_returns_200(client):
    response = client.get('/health')
    
    assert response.status_code == 200
    
    data = json.loads(response.data)
    assert data["status"] == "healthy"


@patch('src.main_api.PredictionService')
def test_predict_endpoint_returns_prediction(mock_service_class, client):
    mock_service = MagicMock()
    mock_service.predict.return_value = {
        "predicted_class": 1,
        "probabilities": [0.1, 0.8, 0.1],
        "missing_features": []
    }
    mock_service_class.return_value = mock_service
    
    payload = {
        "features": {
            "mean_invoice_value": 50.0,
            "days_since_last": 5.0
        }
    }
    
    response = client.post('/predict', 
                           data=json.dumps(payload),
                           content_type='application/json')
    
    assert response.status_code == 200
    
    data = json.loads(response.data)
    assert "predicted_class" in data
    assert data["predicted_class"] == 1


@patch('src.main_api.PredictionService')
def test_predict_endpoint_handles_error(mock_service_class, client):
    mock_service = MagicMock()
    mock_service.predict.side_effect = Exception("Test error")
    mock_service_class.return_value = mock_service
    
    payload = {
        "features": {}
    }
    
    response = client.post('/predict', 
                           data=json.dumps(payload),
                           content_type='application/json')
    
    assert response.status_code == 500


@patch('src.main_api.PredictionService')
def test_predict_batch_endpoint_returns_predictions(mock_service_class, client):
    mock_service = MagicMock()
    mock_service.predict_batch.return_value = [
        {"predicted_class": 1, "probabilities": [0.1, 0.8, 0.1], "missing_features": []},
        {"predicted_class": 2, "probabilities": [0.1, 0.1, 0.8], "missing_features": []}
    ]
    mock_service_class.return_value = mock_service
    
    payload = {
        "features_list": [
            {"mean_invoice_value": 50.0},
            {"mean_invoice_value": 150.0}
        ]
    }
    
    response = client.post('/predict_batch', 
                           data=json.dumps(payload),
                           content_type='application/json')
    
    assert response.status_code == 200
    
    data = json.loads(response.data)
    assert "predictions" in data
    assert len(data["predictions"]) == 2


@patch('src.main_api.PredictionService')
def test_predict_batch_endpoint_handles_error(mock_service_class, client):
    mock_service = MagicMock()
    mock_service.predict_batch.side_effect = Exception("Test error")
    mock_service_class.return_value = mock_service
    
    payload = {
        "features_list": []
    }
    
    response = client.post('/predict_batch', 
                           data=json.dumps(payload),
                           content_type='application/json')
    
    assert response.status_code == 500


def test_metrics_endpoint_returns_prometheus_format(client):
    response = client.get('/metrics')
    
    assert response.status_code == 200
    assert b'ml_requests_total' in response.data
