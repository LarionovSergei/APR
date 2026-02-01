"""
Tests for feature engineering
"""
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features.build_features import CreditFeatureEngineer, create_features


@pytest.fixture
def sample_features_data():
    """Создание тестового датасета для feature engineering"""
    np.random.seed(42)
    data = {
        'LIMIT_BAL': np.random.randint(10000, 500000, 100),
        'AGE': np.random.randint(21, 70, 100),
        'SEX': np.random.choice([1, 2], 100),
        'EDUCATION': np.random.choice([1, 2, 3, 4], 100),
        'MARRIAGE': np.random.choice([1, 2, 3], 100),
        'PAY_0': np.random.randint(-2, 9, 100),
        'PAY_2': np.random.randint(-2, 9, 100),
        'PAY_3': np.random.randint(-2, 9, 100),
        'PAY_4': np.random.randint(-2, 9, 100),
        'PAY_5': np.random.randint(-2, 9, 100),
        'PAY_6': np.random.randint(-2, 9, 100),
        'BILL_AMT1': np.random.randint(0, 100000, 100),
        'BILL_AMT2': np.random.randint(0, 100000, 100),
        'BILL_AMT3': np.random.randint(0, 100000, 100),
        'BILL_AMT4': np.random.randint(0, 100000, 100),
        'BILL_AMT5': np.random.randint(0, 100000, 100),
        'BILL_AMT6': np.random.randint(0, 100000, 100),
        'PAY_AMT1': np.random.randint(0, 50000, 100),
        'PAY_AMT2': np.random.randint(0, 50000, 100),
        'PAY_AMT3': np.random.randint(0, 50000, 100),
        'PAY_AMT4': np.random.randint(0, 50000, 100),
        'PAY_AMT5': np.random.randint(0, 50000, 100),
        'PAY_AMT6': np.random.randint(0, 50000, 100),
    }
    return pd.DataFrame(data)


class TestCreditFeatureEngineer:
    """Тесты для инженерии признаков"""
    
    def test_feature_engineer_creates_new_features(self, sample_features_data):
        """Тест создания новых признаков"""
        engineer = CreditFeatureEngineer()
        original_shape = sample_features_data.shape
        
        transformed_df = engineer.fit_transform(sample_features_data)
        
        # Должно быть больше признаков
        assert transformed_df.shape[1] > original_shape[1]
        # Количество строк не должно измениться
        assert transformed_df.shape[0] == original_shape[0]
    
    def test_age_group_creation(self, sample_features_data):
        """Тест создания возрастных групп"""
        engineer = CreditFeatureEngineer()
        transformed_df = engineer.fit_transform(sample_features_data)
        
        assert 'AGE_GROUP' in transformed_df.columns
        assert 'IS_YOUNG' in transformed_df.columns
        assert 'IS_SENIOR' in transformed_df.columns
        
        # Проверяем валидность значений
        assert all(transformed_df['AGE_GROUP'].isin([1, 2, 3, 4, 5]))
        assert all(transformed_df['IS_YOUNG'].isin([0, 1]))
        assert all(transformed_df['IS_SENIOR'].isin([0, 1]))
    
    def test_payment_features_creation(self, sample_features_data):
        """Тест создания признаков из истории платежей"""
        engineer = CreditFeatureEngineer()
        transformed_df = engineer.fit_transform(sample_features_data)
        
        payment_features = ['PAY_MAX', 'PAY_MEAN', 'PAY_DELAY_COUNT', 
                           'PAY_SERIOUS_DELAY_COUNT', 'HAS_PAYMENT_DELAY']
        
        for feature in payment_features:
            assert feature in transformed_df.columns
    
    def test_bill_features_creation(self, sample_features_data):
        """Тест создания признаков из счетов"""
        engineer = CreditFeatureEngineer()
        transformed_df = engineer.fit_transform(sample_features_data)
        
        bill_features = ['BILL_MEAN', 'BILL_MAX', 'BILL_MIN', 'BILL_STD']
        
        for feature in bill_features:
            assert feature in transformed_df.columns
    
    def test_ratio_features_creation(self, sample_features_data):
        """Тест создания признаков-отношений"""
        engineer = CreditFeatureEngineer()
        transformed_df = engineer.fit_transform(sample_features_data)
        
        ratio_features = ['PAYMENT_TO_BILL_RATIO', 'BILL_TO_LIMIT_RATIO']
        
        for feature in ratio_features:
            assert feature in transformed_df.columns
            # Проверяем что нет NaN или inf
            assert not transformed_df[feature].isnull().any()
            assert not np.isinf(transformed_df[feature]).any()
    
    def test_no_data_leakage(self, sample_features_data):
        """Тест отсутствия утечки данных (feature engineering не использует target)"""
        engineer = CreditFeatureEngineer()
        
        # Feature engineering не должен требовать target
        transformed_df = engineer.fit_transform(sample_features_data)
        
        # Просто проверяем что метод работает без y
        assert transformed_df is not None
    
    def test_create_features_function(self, sample_features_data):
        """Тест удобной функции create_features"""
        transformed_df = create_features(sample_features_data)
        
        assert transformed_df.shape[1] > sample_features_data.shape[1]
        assert transformed_df.shape[0] == sample_features_data.shape[0]


class TestFeatureValidity:
    """Тесты валидности созданных признаков"""
    
    def test_no_infinite_values(self, sample_features_data):
        """Тест отсутствия бесконечных значений"""
        engineer = CreditFeatureEngineer()
        transformed_df = engineer.fit_transform(sample_features_data)
        
        # Проверяем все численные колонки
        numeric_cols = transformed_df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            assert not np.isinf(transformed_df[col]).any(), f"Column {col} has infinite values"
    
    def test_no_null_values_in_new_features(self, sample_features_data):
        """Тест отсутствия null значений в новых признаках"""
        engineer = CreditFeatureEngineer()
        transformed_df = engineer.fit_transform(sample_features_data)
        
        # Получаем только новые признаки
        new_features = [f for f in transformed_df.columns if f not in sample_features_data.columns]
        
        for feature in new_features:
            null_count = transformed_df[feature].isnull().sum()
            assert null_count == 0, f"Feature {feature} has {null_count} null values"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
