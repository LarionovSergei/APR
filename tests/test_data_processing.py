"""
Tests for data processing functions
"""
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Добавляем src в путь
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.utils import get_target_column_name, basic_data_info
from src.data.make_dataset import clean_data, split_data


@pytest.fixture
def sample_data():
    """Создание тестового датасета"""
    np.random.seed(42)
    data = {
        'ID': range(100),
        'LIMIT_BAL': np.random.randint(10000, 500000, 100),
        'SEX': np.random.choice([1, 2], 100),
        'EDUCATION': np.random.choice([1, 2, 3, 4], 100),
        'MARRIAGE': np.random.choice([1, 2, 3], 100),
        'AGE': np.random.randint(21, 70, 100),
        'PAY_0': np.random.randint(-2, 9, 100),
        'default.payment.next.month': np.random.choice([0, 1], 100)
    }
    return pd.DataFrame(data)


class TestDataUtils:
    """Тесты для утилит работы с данными"""
    
    def test_get_target_column_name(self, sample_data):
        """Тест определения названия целевой переменной"""
        target_col = get_target_column_name(sample_data)
        assert target_col == 'default.payment.next.month'
    
    def test_get_target_column_name_alternative(self):
        """Тест с альтернативным названием"""
        df = pd.DataFrame({'default payment next month': [0, 1]})
        target_col = get_target_column_name(df)
        assert target_col == 'default payment next month'
    
    def test_get_target_column_name_not_found(self):
        """Тест выброса исключения когда целевая переменная не найдена"""
        df = pd.DataFrame({'col1': [1, 2], 'col2': [3, 4]})
        with pytest.raises(ValueError):
            get_target_column_name(df)


class TestDataCleaning:
    """Тесты для очистки данных"""
    
    def test_clean_data_removes_id(self, sample_data):
        """Тест удаления ID колонки"""
        target_col = 'default.payment.next.month'
        cleaned_df = clean_data(sample_data, target_col)
        assert 'ID' not in cleaned_df.columns
    
    def test_clean_data_removes_duplicates(self, sample_data):
        """Тест удаления дубликатов"""
        # Добавляем дубликат
        df_with_duplicates = pd.concat([sample_data, sample_data.iloc[[0]]])
        target_col = 'default.payment.next.month'
        cleaned_df = clean_data(df_with_duplicates, target_col)
        assert len(cleaned_df) == len(sample_data)
    
    def test_clean_data_preserves_valid_data(self, sample_data):
        """Тест сохранения валидных данных"""
        target_col = 'default.payment.next.month'
        initial_len = len(sample_data)
        cleaned_df = clean_data(sample_data, target_col)
        # Минус 1 для ID колонки
        assert len(cleaned_df.columns) >= len(sample_data.columns) - 1
        assert len(cleaned_df) <= initial_len
    
    def test_clean_data_handles_invalid_target(self, sample_data):
        """Тест обработки невалидных значений целевой переменной"""
        df_invalid = sample_data.copy()
        df_invalid.loc[0, 'default.payment.next.month'] = 999  # невалидное значение
        target_col = 'default.payment.next.month'
        cleaned_df = clean_data(df_invalid, target_col)
        assert all(cleaned_df[target_col].isin([0, 1]))


class TestDataSplitting:
    """Тесты для разделения данных"""
    
    def test_split_data_proportions(self, sample_data):
        """Тест правильности пропорций разделения"""
        target_col = 'default.payment.next.month'
        train_df, test_df = split_data(sample_data, target_col, test_size=0.2)
        
        total_size = len(sample_data)
        train_size = len(train_df)
        test_size = len(test_df)
        
        assert train_size + test_size == total_size
        assert abs(test_size / total_size - 0.2) < 0.05  # допуск 5%
    
    def test_split_data_stratification(self, sample_data):
        """Тест стратификации (пропорции классов сохраняются)"""
        target_col = 'default.payment.next.month'
        original_ratio = sample_data[target_col].mean()
        
        train_df, test_df = split_data(sample_data, target_col, test_size=0.2)
        
        train_ratio = train_df[target_col].mean()
        test_ratio = test_df[target_col].mean()
        
        # Проверяем что пропорции примерно равны
        assert abs(train_ratio - original_ratio) < 0.1
        assert abs(test_ratio - original_ratio) < 0.1
    
    def test_split_data_no_overlap(self, sample_data):
        """Тест отсутствия пересечений между train и test"""
        target_col = 'default.payment.next.month'
        
        # Добавим уникальный ID если его нет
        if 'ID' not in sample_data.columns:
            sample_data['ID'] = range(len(sample_data))
        
        train_df, test_df = split_data(sample_data, target_col, test_size=0.2)
        
        train_ids = set(train_df.index)
        test_ids = set(test_df.index)
        
        assert len(train_ids.intersection(test_ids)) == 0


class TestDataValidation:
    """Тесты для валидации данных"""
    
    def test_age_validation(self, sample_data):
        """Тест валидации возраста"""
        target_col = 'default.payment.next.month'
        cleaned_df = clean_data(sample_data, target_col)
        
        assert all(cleaned_df['AGE'] >= 18)
        assert all(cleaned_df['AGE'] <= 100)
    
    def test_limit_bal_validation(self, sample_data):
        """Тест валидации кредитного лимита"""
        target_col = 'default.payment.next.month'
        cleaned_df = clean_data(sample_data, target_col)
        
        assert all(cleaned_df['LIMIT_BAL'] >= 0)
    
    def test_categorical_features_validation(self, sample_data):
        """Тест валидации категориальных признаков"""
        target_col = 'default.payment.next.month'
        cleaned_df = clean_data(sample_data, target_col)
        
        assert all(cleaned_df['SEX'].isin([1, 2]))
        assert all(cleaned_df['EDUCATION'].isin([1, 2, 3, 4]))
        assert all(cleaned_df['MARRIAGE'].isin([1, 2, 3]))


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
