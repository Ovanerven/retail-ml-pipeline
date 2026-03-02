import pytest
import requests
import time
import os


API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:5001")
RUN_DOCKER_API_TESTS = os.getenv("RUN_DOCKER_API_TESTS", "0") == "1"


@pytest.fixture(scope="module", autouse=True)
def wait_for_api():
    if not RUN_DOCKER_API_TESTS:
        pytest.skip("Docker API integration tests are disabled")
    health_url = f"{API_BASE_URL}/health"
    retries = 10
    for i in range(retries):
        try:
            response = requests.get(health_url, timeout=2)
            if response.status_code == 200 and response.json().get("status") == "healthy":
                print(f"\nAPI is healthy after {i+1} attempt(s).")
                return
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
            pass
        print(f"Waiting for API... (Attempt {i+1}/{retries})")
        time.sleep(3)
    pytest.skip(f"API not reachable at {health_url}")


def test_health_endpoint():
    response = requests.get(f"{API_BASE_URL}/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_predict_endpoint_low_value_customer():
    payload = {
        "CustomerID": "11111",
        "mean_invoice_value": 50.0,
        "value_trend": 0.1,
        "invoice_value_slope": -0.01,
        "days_since_last": 30,
        "avg_unique_items": 2.0,
        "invoice_count": 3,
        "total_spend": 150.0
    }
    response = requests.post(f"{API_BASE_URL}/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "predicted_class" in data
    assert isinstance(data["predicted_class"], int)
    assert "probabilities" in data


def test_predict_endpoint_high_value_customer():
    payload = {
        "CustomerID": "99999",
        "mean_invoice_value": 600.0,
        "value_trend": 0.8,
        "invoice_value_slope": 0.05,
        "days_since_last": 5,
        "avg_unique_items": 10.0,
        "invoice_count": 20,
        "total_spend": 12000.0
    }
    response = requests.post(f"{API_BASE_URL}/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "predicted_class" in data
    assert isinstance(data["predicted_class"], int)
    assert "probabilities" in data


def test_metrics_endpoint():
    response = requests.get(f"{API_BASE_URL}/metrics")
    assert response.status_code == 200
    assert "ml_requests_total" in response.text
    assert "ml_predictions_total" in response.text

