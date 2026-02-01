"""
Train Neural Network model for credit default prediction
Обучение нейронной сети для предсказания дефолта
"""
import argparse
import logging
from pathlib import Path
import sys
import pandas as pd
import numpy as np

# Добавляем корень проекта в путь
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.models.neural_network import train_neural_network
from sklearn.model_selection import train_test_split

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_data(train_path, test_path):
    """
    Загрузка train и test данных
    
    Args:
        train_path: Путь к train.csv
        test_path: Путь к test.csv
        
    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    logger.info(f"Loading training data from {train_path}")
    train_df = pd.read_csv(train_path)
    
    logger.info(f"Loading test data from {test_path}")
    test_df = pd.read_csv(test_path)
    
    # Определяем целевую переменную
    target_cols = ['default.payment.next.month', 'default payment next month', 'default']
    target_col = None
    for col in target_cols:
        if col in train_df.columns:
            target_col = col
            break
    
    if target_col is None:
        raise ValueError("Target column not found")
    
    logger.info(f"Target column: {target_col}")
    
    # Разделяем на X и y
    X_train = train_df.drop(columns=[target_col]).values
    y_train = train_df[target_col].values
    
    X_test = test_df.drop(columns=[target_col]).values
    y_test = test_df[target_col].values
    
    logger.info(f"Train set: {X_train.shape}, Test set: {X_test.shape}")
    logger.info(f"Class distribution - Train: {np.bincount(y_train.astype(int))}")
    logger.info(f"Class distribution - Test: {np.bincount(y_test.astype(int))}")
    
    return X_train, X_test, y_train, y_test


def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description='Train Neural Network for credit default prediction'
    )
    
    parser.add_argument(
        '--train-data',
        type=str,
        default='data/processed/train.csv',
        help='Path to training data'
    )
    parser.add_argument(
        '--test-data',
        type=str,
        default='data/processed/test.csv',
        help='Path to test data'
    )
    parser.add_argument(
        '--hidden-dims',
        type=int,
        nargs='+',
        default=[128, 64, 32],
        help='Hidden layer dimensions (e.g., --hidden-dims 128 64 32)'
    )
    parser.add_argument(
        '--dropout-rate',
        type=float,
        default=0.3,
        help='Dropout rate'
    )
    parser.add_argument(
        '--learning-rate',
        type=float,
        default=0.001,
        help='Learning rate'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=64,
        help='Batch size'
    )
    parser.add_argument(
        '--n-epochs',
        type=int,
        default=50,
        help='Number of epochs'
    )
    parser.add_argument(
        '--val-split',
        type=float,
        default=0.2,
        help='Validation split ratio'
    )
    parser.add_argument(
        '--output-model',
        type=str,
        default='models/neural_network_model.pth',
        help='Path to save trained model'
    )
    
    args = parser.parse_args()
    
    # Загрузка данных
    X_train, X_test, y_train, y_test = load_data(args.train_data, args.test_data)
    
    # Создание validation split
    if args.val_split > 0:
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train,
            test_size=args.val_split,
            random_state=42,
            stratify=y_train
        )
        logger.info(f"Validation set: {X_val.shape}")
    else:
        X_val = None
        y_val = None
    
    # Обучение модели
    nn_model = train_neural_network(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        hidden_dims=args.hidden_dims,
        dropout_rate=args.dropout_rate,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        model_path=args.output_model
    )
    
    # Оценка на тестовых данных
    test_auc = nn_model.score(X_test, y_test)
    logger.info(f"\nTest ROC-AUC: {test_auc:.4f}")
    
    # Предсказания на тестовых данных
    y_pred = nn_model.predict(X_test)
    y_proba = nn_model.predict_proba(X_test)[:, 1]
    
    # Метрики
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    logger.info("\nTest Set Metrics:")
    logger.info(f"  Accuracy:  {accuracy:.4f}")
    logger.info(f"  Precision: {precision:.4f}")
    logger.info(f"  Recall:    {recall:.4f}")
    logger.info(f"  F1-Score:  {f1:.4f}")
    logger.info(f"  ROC-AUC:   {test_auc:.4f}")
    
    logger.info(f"\nModel saved to: {args.output_model}")


if __name__ == '__main__':
    main()
