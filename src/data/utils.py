"""
Utility functions for data processing
"""
import pandas as pd
import numpy as np
from pathlib import Path


def get_project_root():
    """Get project root directory"""
    return Path(__file__).resolve().parents[2]


def load_raw_data():
    """
    Load raw data from CSV
    
    Returns:
        pd.DataFrame: Raw dataset
    """
    project_root = get_project_root()
    csv_path = project_root / "data" / "raw" / "UCI_Credit_Card.csv"
    
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. "
            "Please run 'python src/data/download_data.py' first."
        )
    
    df = pd.read_csv(csv_path)
    return df


def get_target_column_name(df):
    """
    Get the name of the target column (handles different naming conventions)
    
    Args:
        df: DataFrame
        
    Returns:
        str: Name of target column
    """
    if 'default.payment.next.month' in df.columns:
        return 'default.payment.next.month'
    elif 'default payment next month' in df.columns:
        return 'default payment next month'
    elif 'default' in df.columns:
        return 'default'
    else:
        raise ValueError("Target column not found in dataset")


def basic_data_info(df, target_col):
    """
    Print basic information about the dataset
    
    Args:
        df: DataFrame
        target_col: Name of target column
    """
    print("="*60)
    print("DATASET INFORMATION")
    print("="*60)
    print(f"Shape: {df.shape}")
    print(f"Number of samples: {len(df):,}")
    print(f"Number of features: {len(df.columns) - 1}")
    print(f"\nTarget variable: {target_col}")
    print(f"Default rate: {df[target_col].mean():.2%}")
    print(f"Class distribution:")
    print(df[target_col].value_counts())
    print(f"\nMissing values: {df.isnull().sum().sum()}")
    print(f"\nMemory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    print("="*60)
