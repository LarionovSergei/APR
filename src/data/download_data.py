"""
Script for downloading UCI Credit Card Dataset
"""
import os
import urllib.request
import zipfile
import pandas as pd
from pathlib import Path


def download_dataset(url, save_path):
    """
    Download dataset from URL
    
    Args:
        url: URL to download from
        save_path: Path to save downloaded file
    """
    print(f"Downloading dataset from {url}...")
    urllib.request.urlretrieve(url, save_path)
    print(f"Dataset downloaded to {save_path}")


def load_dataset(file_path):
    """
    Load dataset from Excel file
    
    Args:
        file_path: Path to Excel file
        
    Returns:
        pd.DataFrame: Loaded dataset
    """
    print(f"Loading dataset from {file_path}...")
    
    # Try different ways to load the file
    try:
        df = pd.read_excel(file_path, header=1)  # UCI dataset has header in second row
        print(f"Dataset loaded successfully. Shape: {df.shape}")
        return df
    except Exception as e:
        print(f"Error loading with pandas: {e}")
        print("Trying alternative method...")
        df = pd.read_excel(file_path)
        return df


def save_raw_data(df, output_path):
    """
    Save raw data to CSV
    
    Args:
        df: DataFrame to save
        output_path: Path to save CSV
    """
    df.to_csv(output_path, index=False)
    print(f"Raw data saved to {output_path}")


def main():
    """Main function to download and save dataset"""
    
    # Define paths
    project_root = Path(__file__).resolve().parents[2]
    raw_data_dir = project_root / "data" / "raw"
    raw_data_dir.mkdir(parents=True, exist_ok=True)
    
    # Dataset URL from UCI repository
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00350/default%20of%20credit%20card%20clients.xls"
    
    excel_path = raw_data_dir / "UCI_Credit_Card.xls"
    csv_path = raw_data_dir / "UCI_Credit_Card.csv"
    
    # Download if not exists
    if not excel_path.exists():
        try:
            download_dataset(url, excel_path)
        except Exception as e:
            print(f"Error downloading dataset: {e}")
            print("\nPlease download manually from:")
            print("https://archive.ics.uci.edu/ml/datasets/default+of+credit+card+clients")
            print(f"And save to: {excel_path}")
            return
    else:
        print(f"Dataset already exists at {excel_path}")
    
    # Load and convert to CSV
    if not csv_path.exists():
        df = load_dataset(excel_path)
        save_raw_data(df, csv_path)
    else:
        print(f"CSV already exists at {csv_path}")
        df = pd.read_csv(csv_path)
    
    # Display basic info
    print("\n" + "="*50)
    print("Dataset Information:")
    print("="*50)
    print(f"Shape: {df.shape}")
    print(f"\nColumns: {list(df.columns)}")
    print(f"\nFirst few rows:")
    print(df.head())
    print(f"\nData types:")
    print(df.dtypes)
    print(f"\nMissing values:")
    print(df.isnull().sum())
    
    # Check target variable
    target_col = 'default.payment.next.month' if 'default.payment.next.month' in df.columns else 'default payment next month'
    if target_col in df.columns:
        print(f"\nTarget variable distribution:")
        print(df[target_col].value_counts())
        print(f"\nDefault rate: {df[target_col].mean():.2%}")


if __name__ == "__main__":
    main()
