"""Data loading utilities."""
import pandas as pd
from pathlib import Path


def load_raw_data(filepath: str) -> pd.DataFrame:
    """
    Load raw data from file.
    
    Args:
        filepath: Path to the data file
        
    Returns:
        DataFrame containing the raw data
    """
    return pd.read_csv(filepath)


def save_processed_data(df: pd.DataFrame, filepath: str) -> None:
    """
    Save processed data to file.
    
    Args:
        df: DataFrame to save
        filepath: Path to save the data
    """
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(filepath, index=False)
