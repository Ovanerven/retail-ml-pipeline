"""Tests for feature extraction."""
import pytest
import pandas as pd

from src.features import FeatureExtractor


def test_feature_extractor_init():
    """Test FeatureExtractor initialization."""
    fe = FeatureExtractor()
    assert not fe.is_fitted
    assert fe.scaler is not None


def test_feature_extractor_fit():
    """Test fitting the feature extractor."""
    df = pd.DataFrame({
        'feature1': [1, 2, 3, 4, 5],
        'feature2': [10, 20, 30, 40, 50]
    })
    
    fe = FeatureExtractor()
    fe.fit(df)
    
    assert fe.is_fitted


def test_feature_extractor_transform_not_fitted():
    """Test transform raises error when not fitted."""
    df = pd.DataFrame({
        'feature1': [1, 2, 3],
        'feature2': [10, 20, 30]
    })
    
    fe = FeatureExtractor()
    
    with pytest.raises(ValueError, match="must be fitted"):
        fe.transform(df)


def test_feature_extractor_fit_transform():
    """Test fit_transform method."""
    df = pd.DataFrame({
        'feature1': [1, 2, 3, 4, 5],
        'feature2': [10, 20, 30, 40, 50]
    })
    
    fe = FeatureExtractor()
    result = fe.fit_transform(df)
    
    assert fe.is_fitted
    assert isinstance(result, pd.DataFrame)
