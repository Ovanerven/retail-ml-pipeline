"""Tests for data loading utilities."""
import pytest
import pandas as pd
from pathlib import Path
import tempfile
import os

from src.data_loading import load_raw_data, save_processed_data


def test_load_raw_data():
    """Test loading data from CSV file."""
    # Create temporary CSV file
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.csv') as f:
        f.write("col1,col2,col3\n")
        f.write("1,2,3\n")
        f.write("4,5,6\n")
        temp_file = f.name
    
    try:
        df = load_raw_data(temp_file)
        
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 2
        assert list(df.columns) == ['col1', 'col2', 'col3']
    finally:
        os.unlink(temp_file)


def test_save_processed_data():
    """Test saving processed data."""
    df = pd.DataFrame({
        'a': [1, 2, 3],
        'b': [4, 5, 6]
    })
    
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "output" / "data.csv"
        save_processed_data(df, str(output_path))
        
        assert output_path.exists()
        
        loaded_df = pd.read_csv(output_path)
        pd.testing.assert_frame_equal(df, loaded_df)
