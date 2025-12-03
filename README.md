# ML Project

A machine learning project following MLOps best practices.

## Project Structure

```
my_ml_project/
├── src/                    # Source code
│   ├── __init__.py
│   ├── data_loading.py     # Data loading utilities
│   ├── features.py         # Feature engineering
│   ├── train.py            # Model training pipeline
│   └── serve_api.py        # Flask API for serving predictions
├── tests/                  # Unit tests
│   ├── test_data_loading.py
│   └── test_features.py
├── notebooks/              # Jupyter notebooks for exploration
├── data/
│   ├── raw/               # Raw data files
│   └── processed/         # Processed data files
├── models/                # Trained models
├── requirements.txt       # Python dependencies
└── README.md
```

## Setup

1. Create and activate a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Training
```bash
python -m src.train
```

### Running the API
```bash
python -m src.serve_api
```

### Running Tests
```bash
pytest tests/
```

## TODO
- [ ] Add actual data processing logic
- [ ] Implement feature engineering
- [ ] Add model evaluation metrics
- [ ] Set up MLflow tracking
- [ ] Add Docker support
- [ ] Create CI/CD pipeline
