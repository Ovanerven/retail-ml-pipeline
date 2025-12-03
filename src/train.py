"""Model training pipeline."""
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

from src.data_loading import load_raw_data, save_processed_data
from src.features import FeatureExtractor


def train_model(data_path: str, model_output_path: str = "models/model.pkl"):
    """
    Train ML model pipeline.
    
    Args:
        data_path: Path to the training data
        model_output_path: Path to save the trained model
    """
    # Load data
    print(f"Loading data from {data_path}...")
    df = load_raw_data(data_path)
    
    # Split data
    # TODO: Adjust target column name
    X = df.drop('target', axis=1)
    y = df['target']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Feature extraction
    print("Extracting features...")
    feature_extractor = FeatureExtractor()
    X_train_features = feature_extractor.fit_transform(X_train)
    X_test_features = feature_extractor.transform(X_test)
    
    # Train model
    print("Training model...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_features, y_train)
    
    # Evaluate
    train_score = model.score(X_train_features, y_train)
    test_score = model.score(X_test_features, y_test)
    
    print(f"Train accuracy: {train_score:.4f}")
    print(f"Test accuracy: {test_score:.4f}")
    
    # Save model
    Path(model_output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(model_output_path, 'wb') as f:
        pickle.dump({'model': model, 'feature_extractor': feature_extractor}, f)
    
    print(f"Model saved to {model_output_path}")


if __name__ == "__main__":
    # TODO: Update with actual data path
    train_model("data/raw/train.csv")
