"""
Model training script with MLflow tracking
Обучение модели с отслеживанием экспериментов в MLflow
"""
import argparse
import logging
from pathlib import Path
import sys
import pandas as pd
import numpy as np
import joblib
import json

import mlflow
import mlflow.sklearn

# Добавляем корень проекта в путь
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sklearn.model_selection import RandomizedSearchCV, GridSearchCV

from src.models.pipeline import (
    create_model_pipeline,
    get_model_params_grid,
    get_model_params_distribution,
    get_feature_groups
)
from src.models.metrics import (
    evaluate_model,
    calculate_classification_metrics,
    plot_roc_curve,
    plot_confusion_matrix,
    print_metrics
)
from src.features.build_features import CreditFeatureEngineer


# Настройка логирования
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
    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col]
    
    X_test = test_df.drop(columns=[target_col])
    y_test = test_df[target_col]
    
    logger.info(f"Train set: {X_train.shape}, Test set: {X_test.shape}")
    
    return X_train, X_test, y_train, y_test


def train_model(
    X_train, y_train,
    model_type='logistic_regression',
    use_feature_engineering=True,
    use_hyperparameter_tuning=False,
    search_type='random',
    n_iter=10,
    cv=5
):
    """
    Обучение модели
    
    Args:
        X_train: Training features
        y_train: Training labels
        model_type: Тип модели
        use_feature_engineering: Использовать ли feature engineering
        use_hyperparameter_tuning: Использовать ли подбор гиперпараметров
        search_type: Тип поиска ('random' или 'grid')
        n_iter: Количество итераций для RandomizedSearchCV
        cv: Количество фолдов для кросс-валидации
        
    Returns:
        Обученная модель
    """
    logger.info("="*60)
    logger.info("Starting model training")
    logger.info("="*60)
    
    # Feature Engineering
    if use_feature_engineering:
        logger.info("Applying feature engineering...")
        engineer = CreditFeatureEngineer()
        X_train_fe = engineer.fit_transform(X_train)
        logger.info(f"Features after engineering: {X_train_fe.shape[1]}")
    else:
        X_train_fe = X_train.copy()
    
    # Получаем списки признаков
    feature_groups = get_feature_groups()
    numeric_features = [f for f in feature_groups['numeric'] if f in X_train_fe.columns]
    categorical_features = [f for f in feature_groups['categorical'] if f in X_train_fe.columns]
    
    logger.info(f"Numeric features: {len(numeric_features)}")
    logger.info(f"Categorical features: {len(categorical_features)}")
    
    # Создаём pipeline
    pipeline = create_model_pipeline(
        model_type=model_type,
        numeric_features=numeric_features,
        categorical_features=categorical_features
    )
    
    # Подбор гиперпараметров
    if use_hyperparameter_tuning:
        logger.info(f"Performing hyperparameter tuning ({search_type} search)...")
        
        if search_type == 'random':
            param_dist = get_model_params_distribution(model_type)
            search = RandomizedSearchCV(
                pipeline,
                param_distributions=param_dist,
                n_iter=n_iter,
                cv=cv,
                scoring='roc_auc',
                random_state=42,
                n_jobs=-1,
                verbose=1
            )
        else:  # grid search
            param_grid = get_model_params_grid(model_type)
            search = GridSearchCV(
                pipeline,
                param_grid=param_grid,
                cv=cv,
                scoring='roc_auc',
                n_jobs=-1,
                verbose=1
            )
        
        search.fit(X_train_fe, y_train)
        best_model = search.best_estimator_
        
        logger.info(f"Best parameters: {search.best_params_}")
        logger.info(f"Best CV score: {search.best_score_:.4f}")
        
        return best_model, X_train_fe, search.best_params_
    else:
        # Простое обучение без подбора параметров
        logger.info("Training model without hyperparameter tuning...")
        pipeline.fit(X_train_fe, y_train)
        return pipeline, X_train_fe, {}


def run_experiment(
    train_path,
    test_path,
    model_type='logistic_regression',
    use_feature_engineering=True,
    use_hyperparameter_tuning=False,
    experiment_name="Credit_Default_Prediction",
    run_name=None
):
    """
    Запуск эксперимента с отслеживанием в MLflow
    
    Args:
        train_path: Путь к train.csv
        test_path: Путь к test.csv
        model_type: Тип модели
        use_feature_engineering: Использовать ли feature engineering
        use_hyperparameter_tuning: Использовать ли подбор гиперпараметров
        experiment_name: Название эксперимента в MLflow
        run_name: Название запуска в MLflow
    """
    # Настройка MLflow
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment(experiment_name)
    
    # Загрузка данных
    X_train, X_test, y_train, y_test = load_data(train_path, test_path)
    
    # Начало MLflow run
    with mlflow.start_run(run_name=run_name):
        # Логирование параметров
        mlflow.log_param("model_type", model_type)
        mlflow.log_param("use_feature_engineering", use_feature_engineering)
        mlflow.log_param("use_hyperparameter_tuning", use_hyperparameter_tuning)
        mlflow.log_param("train_size", len(X_train))
        mlflow.log_param("test_size", len(X_test))
        mlflow.log_param("n_features", X_train.shape[1])
        
        # Обучение модели
        model, X_train_fe, best_params = train_model(
            X_train, y_train,
            model_type=model_type,
            use_feature_engineering=use_feature_engineering,
            use_hyperparameter_tuning=use_hyperparameter_tuning
        )
        
        # Логирование лучших параметров
        if best_params:
            for param_name, param_value in best_params.items():
                mlflow.log_param(param_name, param_value)
        
        # Feature engineering для test set
        if use_feature_engineering:
            engineer = CreditFeatureEngineer()
            X_test_fe = engineer.fit_transform(X_test)
        else:
            X_test_fe = X_test.copy()
        
        # Предсказания
        y_train_pred = model.predict(X_train_fe)
        y_train_proba = model.predict_proba(X_train_fe)[:, 1]
        
        y_test_pred = model.predict(X_test_fe)
        y_test_proba = model.predict_proba(X_test_fe)[:, 1]
        
        # Расчет метрик
        train_metrics = calculate_classification_metrics(y_train, y_train_pred, y_train_proba)
        test_metrics = calculate_classification_metrics(y_test, y_test_pred, y_test_proba)
        
        # Логирование метрик
        for metric_name, value in train_metrics.items():
            mlflow.log_metric(f"train_{metric_name}", value)
        
        for metric_name, value in test_metrics.items():
            mlflow.log_metric(f"test_{metric_name}", value)
        
        # Вывод метрик
        print_metrics(train_metrics, title="Training Set Performance")
        print_metrics(test_metrics, title="Test Set Performance")
        
        # Создание и логирование графиков
        figures_dir = Path("reports/figures")
        figures_dir.mkdir(parents=True, exist_ok=True)
        
        # ROC curve
        plot_roc_curve(y_test, y_test_proba, save_path=figures_dir / "roc_curve.png")
        mlflow.log_artifact(str(figures_dir / "roc_curve.png"))
        
        # Confusion matrix
        plot_confusion_matrix(y_test, y_test_pred, save_path=figures_dir / "confusion_matrix.png")
        mlflow.log_artifact(str(figures_dir / "confusion_matrix.png"))
        
        # Сохранение модели
        models_dir = Path("models")
        models_dir.mkdir(parents=True, exist_ok=True)
        model_path = models_dir / f"{model_type}_model.pkl"
        joblib.dump(model, model_path)
        
        # Логирование модели в MLflow (без регистрации для file store)
        tracking_uri = mlflow.get_tracking_uri() or ""
        try:
            if tracking_uri.startswith("file:"):
                mlflow.sklearn.log_model(model, "model")
            else:
                mlflow.sklearn.log_model(
                    model,
                    "model",
                    registered_model_name=f"CreditDefault_{model_type}"
                )
        except Exception as e:
            logger.warning(f"MLflow model logging fallback: {e}")
            mlflow.sklearn.log_model(model, "model")
        
        # Сохранение метрик в JSON
        metrics_path = "metrics.json"
        with open(metrics_path, 'w') as f:
            json.dump({
                'train': train_metrics,
                'test': test_metrics
            }, f, indent=2)
        mlflow.log_artifact(metrics_path)
        
        logger.info("="*60)
        logger.info("Training completed successfully!")
        logger.info(f"Model saved to: {model_path}")
        logger.info("="*60)
        
        return model, test_metrics


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Train credit default prediction model')
    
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
        '--model-type',
        type=str,
        default='logistic_regression',
        choices=['logistic_regression', 'random_forest', 'gradient_boosting'],
        help='Type of model to train'
    )
    parser.add_argument(
        '--feature-engineering',
        action='store_true',
        default=True,
        help='Use feature engineering'
    )
    parser.add_argument(
        '--hyperparameter-tuning',
        action='store_true',
        help='Perform hyperparameter tuning'
    )
    parser.add_argument(
        '--experiment-name',
        type=str,
        default='Credit_Default_Prediction',
        help='MLflow experiment name'
    )
    parser.add_argument(
        '--run-name',
        type=str,
        help='MLflow run name'
    )
    
    args = parser.parse_args()
    
    run_experiment(
        train_path=args.train_data,
        test_path=args.test_data,
        model_type=args.model_type,
        use_feature_engineering=args.feature_engineering,
        use_hyperparameter_tuning=args.hyperparameter_tuning,
        experiment_name=args.experiment_name,
        run_name=args.run_name
    )


if __name__ == '__main__':
    main()
