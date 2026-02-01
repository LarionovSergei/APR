"""
Make dataset script - загрузка и первичная обработка данных
Использование: python src/data/make_dataset.py <input_filepath> <output_dir>
Пример: python src/data/make_dataset.py data/raw/UCI_Credit_Card.csv data/processed/
"""
import argparse
import logging
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_data(input_path):
    """
    Загрузка данных из CSV
    
    Args:
        input_path: Путь к CSV файлу
        
    Returns:
        pd.DataFrame: Загруженные данные
    """
    logger.info(f"Loading data from {input_path}")
    df = pd.read_csv(input_path)
    logger.info(f"Data loaded successfully. Shape: {df.shape}")
    return df


def get_target_column(df):
    """
    Определение названия целевой переменной
    
    Args:
        df: DataFrame
        
    Returns:
        str: Название целевой переменной
    """
    possible_names = [
        'default.payment.next.month',
        'default payment next month',
        'default'
    ]
    
    for name in possible_names:
        if name in df.columns:
            logger.info(f"Target column found: {name}")
            return name
    
    raise ValueError(f"Target column not found. Available columns: {list(df.columns)}")


def clean_data(df, target_col):
    """
    Первичная очистка данных
    
    Args:
        df: DataFrame для очистки
        target_col: Название целевой переменной
        
    Returns:
        pd.DataFrame: Очищенные данные
    """
    logger.info("Starting data cleaning...")
    
    df_clean = df.copy()
    initial_shape = df_clean.shape
    
    # 1. Удаление ID колонки если есть
    id_cols = [col for col in df_clean.columns if col.upper() == 'ID']
    if id_cols:
        df_clean = df_clean.drop(columns=id_cols)
        logger.info(f"Removed ID column: {id_cols}")
    
    # 2. Проверка и удаление дубликатов
    n_duplicates = df_clean.duplicated().sum()
    if n_duplicates > 0:
        df_clean = df_clean.drop_duplicates()
        logger.info(f"Removed {n_duplicates} duplicate rows")
    
    # 3. Проверка пропущенных значений
    missing = df_clean.isnull().sum()
    if missing.sum() > 0:
        logger.warning(f"Missing values found:\n{missing[missing > 0]}")
        # Для этого датасета пропусков быть не должно, но на всякий случай
        df_clean = df_clean.dropna()
        logger.info(f"Dropped rows with missing values")
    
    # 4. Проверка целевой переменной
    if target_col not in df_clean.columns:
        raise ValueError(f"Target column '{target_col}' not found in data")
    
    # Убедимся что целевая переменная имеет правильные значения (0 или 1)
    unique_values = df_clean[target_col].unique()
    if not set(unique_values).issubset({0, 1}):
        logger.warning(f"Unexpected values in target column: {unique_values}")
        df_clean = df_clean[df_clean[target_col].isin([0, 1])]
        logger.info(f"Filtered target column to binary values")
    
    # 5. Очистка категориальных признаков
    # EDUCATION: допустимые значения 1-4, остальные преобразуем в 4 (others)
    if 'EDUCATION' in df_clean.columns:
        df_clean['EDUCATION'] = df_clean['EDUCATION'].apply(
            lambda x: x if x in [1, 2, 3, 4] else 4
        )
        logger.info("Cleaned EDUCATION column")
    
    # MARRIAGE: допустимые значения 1-3, остальные преобразуем в 3 (others)
    if 'MARRIAGE' in df_clean.columns:
        df_clean['MARRIAGE'] = df_clean['MARRIAGE'].apply(
            lambda x: x if x in [1, 2, 3] else 3
        )
        logger.info("Cleaned MARRIAGE column")
    
    # 6. Проверка на выбросы в AGE
    if 'AGE' in df_clean.columns:
        age_valid = (df_clean['AGE'] >= 18) & (df_clean['AGE'] <= 100)
        if not age_valid.all():
            logger.warning(f"Removing {(~age_valid).sum()} rows with invalid AGE")
            df_clean = df_clean[age_valid]
    
    # 7. Проверка LIMIT_BAL
    if 'LIMIT_BAL' in df_clean.columns:
        limit_valid = df_clean['LIMIT_BAL'] >= 0
        if not limit_valid.all():
            logger.warning(f"Removing {(~limit_valid).sum()} rows with negative LIMIT_BAL")
            df_clean = df_clean[limit_valid]
    
    logger.info(f"Data cleaning completed. Shape: {initial_shape} -> {df_clean.shape}")
    
    # Статистика по классам
    class_counts = df_clean[target_col].value_counts()
    default_rate = df_clean[target_col].mean()
    logger.info(f"Class distribution:\n{class_counts}")
    logger.info(f"Default rate: {default_rate:.2%}")
    
    return df_clean


def split_data(df, target_col, test_size=0.2, random_state=42):
    """
    Разделение данных на train и test
    
    Args:
        df: DataFrame для разделения
        target_col: Название целевой переменной
        test_size: Размер тестовой выборки
        random_state: Seed для воспроизводимости
        
    Returns:
        tuple: (train_df, test_df)
    """
    logger.info(f"Splitting data into train/test (test_size={test_size})")
    
    # Стратифицированное разделение для сохранения пропорций классов
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df[target_col]
    )
    
    logger.info(f"Train set shape: {train_df.shape}")
    logger.info(f"Test set shape: {test_df.shape}")
    logger.info(f"Train default rate: {train_df[target_col].mean():.2%}")
    logger.info(f"Test default rate: {test_df[target_col].mean():.2%}")
    
    return train_df, test_df


def save_data(train_df, test_df, output_dir):
    """
    Сохранение обработанных данных
    
    Args:
        train_df: Training DataFrame
        test_df: Test DataFrame
        output_dir: Директория для сохранения
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    train_path = output_path / "train.csv"
    test_path = output_path / "test.csv"
    
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    logger.info(f"Train data saved to: {train_path}")
    logger.info(f"Test data saved to: {test_path}")


def main(input_filepath, output_dir):
    """
    Основная функция для выполнения пайплайна обработки данных
    
    Args:
        input_filepath: Путь к исходному CSV файлу
        output_dir: Директория для сохранения обработанных данных
    """
    logger.info("="*60)
    logger.info("Starting data processing pipeline")
    logger.info("="*60)
    
    # Загрузка данных
    df = load_data(input_filepath)
    
    # Определение целевой переменной
    target_col = get_target_column(df)
    
    # Очистка данных
    df_clean = clean_data(df, target_col)
    
    # Разделение на train/test
    train_df, test_df = split_data(df_clean, target_col)
    
    # Сохранение данных
    save_data(train_df, test_df, output_dir)
    
    logger.info("="*60)
    logger.info("Data processing pipeline completed successfully!")
    logger.info("="*60)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Process raw data and split into train/test sets'
    )
    parser.add_argument(
        'input_filepath',
        type=str,
        help='Path to input CSV file (e.g., data/raw/UCI_Credit_Card.csv)'
    )
    parser.add_argument(
        'output_dir',
        type=str,
        help='Directory to save processed data (e.g., data/processed/)'
    )
    
    args = parser.parse_args()
    
    main(args.input_filepath, args.output_dir)
