"""
ML Pipeline module
Создание sklearn pipeline для предобработки и обучения модели
"""
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np


class FeatureSelector(BaseEstimator, TransformerMixin):
    """
    Трансформер для выбора признаков
    """
    def __init__(self, feature_names):
        self.feature_names = feature_names
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        return X[self.feature_names]


def get_feature_groups():
    """
    Определение групп признаков для обработки
    
    Returns:
        dict: Словарь с группами признаков
    """
    # Численные признаки
    numeric_features = [
        'LIMIT_BAL', 'AGE',
        'PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6',
        'BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6',
        'PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6'
    ]
    
    # Категориальные признаки
    categorical_features = [
        'SEX', 'EDUCATION', 'MARRIAGE'
    ]
    
    return {
        'numeric': numeric_features,
        'categorical': categorical_features
    }


def create_preprocessing_pipeline(numeric_features, categorical_features):
    """
    Создание pipeline для предобработки данных
    
    Args:
        numeric_features: Список численных признаков
        categorical_features: Список категориальных признаков
        
    Returns:
        ColumnTransformer: Pipeline для предобработки
    """
    # Pipeline для численных признаков
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    # Pipeline для категориальных признаков
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value=-1)),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    # Объединение в ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ],
        remainder='passthrough'  # Остальные признаки (если есть) пропускаются
    )
    
    return preprocessor


def create_model_pipeline(
    model_type='logistic_regression',
    numeric_features=None,
    categorical_features=None,
    model_params=None
):
    """
    Создание полного pipeline: предобработка + модель
    
    Args:
        model_type: Тип модели ('logistic_regression', 'random_forest', 'gradient_boosting')
        numeric_features: Список численных признаков
        categorical_features: Список категориальных признаков
        model_params: Параметры модели
        
    Returns:
        Pipeline: Полный pipeline
    """
    # Получаем группы признаков если не указаны
    if numeric_features is None or categorical_features is None:
        feature_groups = get_feature_groups()
        numeric_features = feature_groups['numeric']
        categorical_features = feature_groups['categorical']
    
    # Создаём preprocessor
    preprocessor = create_preprocessing_pipeline(numeric_features, categorical_features)
    
    # Выбираем модель
    if model_params is None:
        model_params = {}
    
    if model_type == 'logistic_regression':
        model = LogisticRegression(
            max_iter=1000,
            random_state=42,
            **model_params
        )
    elif model_type == 'random_forest':
        model = RandomForestClassifier(
            random_state=42,
            **model_params
        )
    elif model_type == 'gradient_boosting':
        model = GradientBoostingClassifier(
            random_state=42,
            **model_params
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Создаём полный pipeline
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', model)
    ])
    
    return pipeline


def get_model_params_grid(model_type):
    """
    Получить сетку параметров для GridSearchCV/RandomizedSearchCV
    
    Args:
        model_type: Тип модели
        
    Returns:
        dict: Сетка параметров
    """
    if model_type == 'logistic_regression':
        return {
            'classifier__C': [0.001, 0.01, 0.1, 1, 10, 100],
            'classifier__penalty': ['l1', 'l2'],
            'classifier__solver': ['liblinear', 'saga'],
            'classifier__class_weight': [None, 'balanced']
        }
    
    elif model_type == 'random_forest':
        return {
            'classifier__n_estimators': [50, 100, 200],
            'classifier__max_depth': [5, 10, 15, None],
            'classifier__min_samples_split': [2, 5, 10],
            'classifier__min_samples_leaf': [1, 2, 4],
            'classifier__class_weight': [None, 'balanced']
        }
    
    elif model_type == 'gradient_boosting':
        return {
            'classifier__n_estimators': [50, 100, 200],
            'classifier__learning_rate': [0.01, 0.05, 0.1],
            'classifier__max_depth': [3, 5, 7],
            'classifier__min_samples_split': [2, 5, 10],
            'classifier__subsample': [0.8, 1.0]
        }
    
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def get_model_params_distribution(model_type):
    """
    Получить распределения параметров для RandomizedSearchCV
    
    Args:
        model_type: Тип модели
        
    Returns:
        dict: Распределения параметров
    """
    from scipy.stats import uniform, randint
    
    if model_type == 'logistic_regression':
        return {
            'classifier__C': uniform(0.001, 100),
            'classifier__penalty': ['l1', 'l2'],
            'classifier__solver': ['liblinear', 'saga'],
            'classifier__class_weight': [None, 'balanced']
        }
    
    elif model_type == 'random_forest':
        return {
            'classifier__n_estimators': randint(50, 300),
            'classifier__max_depth': [5, 10, 15, 20, None],
            'classifier__min_samples_split': randint(2, 20),
            'classifier__min_samples_leaf': randint(1, 10),
            'classifier__class_weight': [None, 'balanced']
        }
    
    elif model_type == 'gradient_boosting':
        return {
            'classifier__n_estimators': randint(50, 300),
            'classifier__learning_rate': uniform(0.01, 0.2),
            'classifier__max_depth': randint(3, 10),
            'classifier__min_samples_split': randint(2, 20),
            'classifier__subsample': uniform(0.6, 0.4)
        }
    
    else:
        raise ValueError(f"Unknown model type: {model_type}")


if __name__ == "__main__":
    # Пример использования
    print("ML Pipeline Module")
    print("="*60)
    
    # Создание pipeline
    pipeline = create_model_pipeline(model_type='logistic_regression')
    print(f"\nCreated pipeline:")
    print(pipeline)
    
    print("\nAvailable model types:")
    print("  - logistic_regression")
    print("  - random_forest")
    print("  - gradient_boosting")
    
    print("\nUsage:")
    print("  from src.models.pipeline import create_model_pipeline")
    print("  pipeline = create_model_pipeline('logistic_regression')")
    print("  pipeline.fit(X_train, y_train)")
    print("  predictions = pipeline.predict(X_test)")
