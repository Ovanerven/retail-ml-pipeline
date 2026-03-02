# Online Retail II — Customer Invoice Value Classification (MLOps)

Train and serve a model that predicts a customer’s **next invoice value class** (0/1/2) from historical purchase behavior using the Online Retail II dataset.

## Overview
- Loads raw Online Retail II data
- Cleans and aggregates line-items into invoice-level totals
- Builds customer history using a sliding window over the last 5 invoices
- Creates labels using quantiles computed from the training split
- Trains a PySpark ML pipeline (VectorAssembler + RandomForestClassifier)
- Evaluates, gates on F1, promotes candidate → active model
- Serves predictions over HTTP (Flask)
- Publishes metrics to Prometheus, dashboards in Grafana, alerts via Alertmanager
- Runs the batch pipeline daily via Airflow

## Dataset details
Expected outputs in `data/raw/` after `make data`:
- `online_retail_ii.zip`
- `online_retail_II.xlsx`
- `online_retail_II.csv` (used by the pipeline)

## Tech stack
- PySpark (batch processing + ML)
- Flask (HTTP API)
- Airflow (orchestration)
- Docker + Docker Compose (deployment + integration tests)
- Prometheus + Grafana + Alertmanager (monitoring + alerting)
- pytest + pytest-cov (testing + coverage)

## Quickstart (Make / Docker)

Dataset (download + convert to CSV):

```bash
make data
```

Build + start the full stack:

```bash
make build
make up
```

Run tests (in Docker):

```bash
make test
```

Stop:

```bash
make down
```

## Run locally (no Docker)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Train:

```bash
python -m src.main_training
```

Start API:

```bash
python -m src.main_api
```

## Modeling

### Labels
- Target column: `value_class` in {0, 1, 2}
- Thresholds are computed from approximate training quantiles (0.33, 0.67)

### Features
All features use the customer’s last 5 invoices (sliding window):
- `mean_invoice_value`
- `value_trend`
- `invoice_value_slope`
- `days_since_last`
- `avg_unique_items`

## API
We validate the API behavior in unit/integration tests; curl examples are optional.

### Services:
- API: `http://localhost:5001`
- Prometheus: `http://localhost:9090`
- Grafana: `http://localhost:3000`
- Airflow: `http://localhost:8080`
- Alertmanager: `http://localhost:9093`

### Endpoints
- `GET /health`
- `POST /predict`
- `POST /predict_batch`
- `GET /metrics`
- `POST /reload` (reload model)
- `POST /alerts` (Alertmanager webhook)