.PHONY: help build up down logs test test-unit test-integration test-api clean data

help:
	@echo "MLOps Final Project - Docker Commands"
	@echo ""
	@echo "  make build              - Build all Docker images"
	@echo "  make up                 - Start all services"
	@echo "  make down               - Stop all services"
	@echo "  make logs               - View logs from all services"
	@echo "  make test               - Run all tests in container"
	@echo "  make test-unit          - Run unit tests in container"
	@echo "  make test-integration   - Run integration tests in container"
	@echo "  make test-api           - Test the API endpoint"
	@echo "  make data               - Download Online Retail II + convert to CSV"
	@echo "  make metrics            - Print latest training accuracy/F1 (from artifacts/)"
	@echo "  make clean              - Remove all containers and volumes"

build:
	docker-compose -f infra/docker-compose.yaml build

up: build
	docker-compose -f infra/docker-compose.yaml up -d

down:
	docker-compose -f infra/docker-compose.yaml down

logs:
	docker-compose -f infra/docker-compose.yaml logs -f

test:
	docker-compose -f infra/docker-compose.yaml exec tests pytest /app/tests/ --cov=/app/src --cov-report=term-missing -v

test-unit:
	docker-compose -f infra/docker-compose.yaml exec tests pytest /app/tests/unit/ -v

test-integration:
	docker-compose -f infra/docker-compose.yaml exec tests pytest /app/tests/integration/ -v

test-api:
	@echo "Testing API health..."
	@curl -s http://localhost:5001/health | jq .
	@echo "\nTesting API prediction..."
	@curl -s -X POST http://localhost:5001/predict \
		-H "Content-Type: application/json" \
		-d '{"CustomerID": "12345", "mean_invoice_value": 300.0, "value_trend": 0.5, "invoice_value_slope": 0.02, "days_since_last": 10, "avg_unique_items": 3.5, "invoice_count": 5, "total_spend": 1500.0}' | jq .

clean:
	docker-compose -f infra/docker-compose.yaml down -v
	docker system prune -f

data:
	@bash scripts/download_dataset.sh data/raw

metrics:
	@python3 scripts/print_training_metrics.py

shell-tests:
	docker-compose -f infra/docker-compose.yaml exec tests /bin/bash

shell-api:
	docker-compose -f infra/docker-compose.yaml exec api /bin/bash
