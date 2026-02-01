"""
Tests for ML pipeline and model training
"""
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.pipeline import (
    create_model_pipeline,
    get_feature_groups,
    create_preprocessing_pipeline
)
from src.models.metrics import calculate_classification_metrics


@pytest.fixture
def sample_ml_data():
    """Создание тестового датасета для ML"""
    np.random.seed(42)
    n_samples = 200
    
    data = {
        'LIMIT_BAL': np.random.randint(10000, 500000, n_samples),
        'AGE': np.random.randint(21, 70, n_samples),
        'SEX': np.random.choice([1, 2], n_samples),
        'EDUCATION': np.random.choice([1, 2, 3, 4], n_samples),
        'MARRIAGE': np.random.choice([1, 2, 3], n_samples),
        'PAY_0': np.random.randint(-2, 9, n_samples),
        'PAY_2': np.random.randint(-2, 9, n_samples),
        'PAY_3': np.random.randint(-2, 9, n_samples),
        'PAY_4': np.random.randint(-2, 9, n_samples),
        'PAY_5': np.random.randint(-2, 9, n_samples),
        'PAY_6': np.random.randint(-2, 9, n_samples),
        'BILL_AMT1': np.random.randint(0, 100000, n_samples),
        'BILL_AMT2': np.random.randint(0, 100000, n_samples),
        'BILL_AMT3': np.random.randint(0, 100000, n_samples),
        'BILL_AMT4': np.random.randint(0, 100000, n_samples),
        'BILL_AMT5': np.random.randint(0, 100000, n_samples),
        'BILL_AMT6': np.random.randint(0, 100000, n_samples),
        'PAY_AMT1': np.random.randint(0, 50000, n_samples),
        'PAY_AMT2': np.random.randint(0, 50000, n_samples),
        'PAY_AMT3': np.random.randint(0, 50000, n_samples),
        'PAY_AMT4': np.random.randint(0, 50000, n_samples),
        'PAY_AMT5': np.random.randint(0, 50000, n_samples),
        'PAY_AMT6': np.random.randint(0, 50000, n_samples),
    }
    
    X = pd.DataFrame(data)
    y = np.random.choice([0, 1], n_samples, p=[0.78, 0.22])  # имитация несбалансированности
    
    return X, y


class TestPipeline:
    """Тесты для ML pipeline"""
    
    def test_pipeline_creation(self):
        """Тест создания pipeline"""
        pipeline = create_model_pipeline('logistic_regression')
        assert pipeline is not None
        assert hasattr(pipeline, 'fit')
        assert hasattr(pipeline, 'predict')
    
    def test_pipeline_fit_predict(self, sample_ml_data):
        """Тест обучения и предсказания"""
        X, y = sample_ml_data
        pipeline = create_model_pipeline('logistic_regression')
        
        # Обучение
        pipeline.fit(X, y)
        
        # Предсказание
        y_pred = pipeline.predict(X)
        
        assert len(y_pred) == len(y)
        assert all(np.isin(y_pred, [0, 1]))
    
    def test_pipeline_predict_proba(self, sample_ml_data):
        """Тест предсказания вероятностей"""
        X, y = sample_ml_data
        pipeline = create_model_pipeline('logistic_regression')
        
        pipeline.fit(X, y)
        y_proba = pipeline.predict_proba(X)
        
        assert y_proba.shape == (len(y), 2)
        assert np.allclose(y_proba.sum(axis=1), 1.0)
    
    def test_different_model_types(self, sample_ml_data):
        """Тест разных типов моделей"""
        X, y = sample_ml_data
        model_types = ['logistic_regression', 'random_forest', 'gradient_boosting']
        
        for model_type in model_types:
            pipeline = create_model_pipeline(model_type)
            pipeline.fit(X, y)
            y_pred = pipeline.predict(X)
            
            assert len(y_pred) == len(y)
    
    def test_feature_groups(self):
        """Тест получения групп признаков"""
        feature_groups = get_feature_groups()
        
        assert 'numeric' in feature_groups
        assert 'categorical' in feature_groups
        assert len(feature_groups['numeric']) > 0
        assert len(feature_groups['categorical']) > 0


class TestMetrics:
    """Тесты для метрик"""
    
    def test_calculate_classification_metrics_basic(self):
        """Тест базового расчета метрик"""
        y_true = np.array([0, 0, 1, 1, 0, 1])
        y_pred = np.array([0, 1, 1, 1, 0, 0])
        
        metrics = calculate_classification_metrics(y_true, y_pred)
        
        assert 'accuracy' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1_score' in metrics
        
        # Проверяем что все метрики в диапазоне [0, 1]
        for metric_value in metrics.values():
            assert 0 <= metric_value <= 1
    
    def test_calculate_classification_metrics_with_proba(self):
        """Тест расчета метрик с вероятностями"""
        y_true = np.array([0, 0, 1, 1, 0, 1])
        y_pred = np.array([0, 1, 1, 1, 0, 0])
        y_proba = np.array([0.1, 0.6, 0.8, 0.9, 0.2, 0.4])
        
        metrics = calculate_classification_metrics(y_true, y_pred, y_proba)
        
        assert 'roc_auc' in metrics
        assert 'average_precision' in metrics
        assert 0 <= metrics['roc_auc'] <= 1
    
    def test_perfect_predictions(self):
        """Тест идеальных предсказаний"""
        y_true = np.array([0, 0, 1, 1, 0, 1])
        y_pred = np.array([0, 0, 1, 1, 0, 1])
        
        metrics = calculate_classification_metrics(y_true, y_pred)
        
        assert metrics['accuracy'] == 1.0
        assert metrics['precision'] == 1.0
        assert metrics['recall'] == 1.0
        assert metrics['f1_score'] == 1.0
    
    def test_worst_predictions(self):
        """Тест худших предсказаний"""
        y_true = np.array([0, 0, 0, 0])
        y_pred = np.array([1, 1, 1, 1])
        
        metrics = calculate_classification_metrics(y_true, y_pred)
        
        assert metrics['accuracy'] == 0.0


class TestPreprocessing:
    """Тесты для preprocessing pipeline"""
    
    def test_preprocessing_handles_missing_values(self):
        """Тест обработки пропущенных значений"""
        feature_groups = get_feature_groups()
        numeric_features = feature_groups['numeric'][:5]
        categorical_features = feature_groups['categorical'][:2]
        
        preprocessor = create_preprocessing_pipeline(numeric_features, categorical_features)
        
        # Создаем данные с пропусками
        X = pd.DataFrame({
            'LIMIT_BAL': [10000, np.nan, 30000],
            'AGE': [25, 30, np.nan],
            'PAY_0': [0, 1, 2],
            'PAY_2': [0, np.nan, 1],
            'PAY_3': [1, 2, 3],
            'SEX': [1, 2, 1],
            'EDUCATION': [1, np.nan, 3]
        })
        
        X_transformed = preprocessor.fit_transform(X)
        
        # После preprocessing не должно быть NaN
        assert not np.isnan(X_transformed).any()


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
