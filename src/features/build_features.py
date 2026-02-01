"""
Feature Engineering module
Создание новых признаков из исходных данных
"""
import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)


class CreditFeatureEngineer:
    """
    Класс для создания признаков для кредитного скоринга
    """
    
    def __init__(self):
        self.feature_names = []
    
    def fit(self, X, y=None):
        """Fit method (для совместимости с sklearn Pipeline)"""
        return self
    
    def transform(self, X):
        """
        Создание новых признаков
        
        Args:
            X: DataFrame с исходными признаками
            
        Returns:
            DataFrame с исходными и новыми признаками
        """
        logger.info("Starting feature engineering...")
        df = X.copy()
        
        # 1. Биннинг возраста
        df = self._create_age_bins(df)
        
        # 2. Агрегированные признаки из истории платежей
        df = self._create_payment_features(df)
        
        # 3. Признаки из сумм счетов
        df = self._create_bill_features(df)
        
        # 4. Признаки из сумм платежей
        df = self._create_payment_amount_features(df)
        
        # 5. Отношения между признаками
        df = self._create_ratio_features(df)
        
        # 6. Тренды платежей
        df = self._create_trend_features(df)
        
        # 7. Финансовая нагрузка
        df = self._create_utilization_features(df)
        
        logger.info(f"Feature engineering completed. Total features: {df.shape[1]}")
        logger.info(f"New features created: {len(self.feature_names)}")
        
        return df
    
    def fit_transform(self, X, y=None):
        """Fit and transform"""
        return self.fit(X, y).transform(X)
    
    def _create_age_bins(self, df):
        """Создание категорий возраста"""
        if 'AGE' not in df.columns:
            return df
        
        # Биннинг возраста
        df['AGE_GROUP'] = pd.cut(
            df['AGE'],
            bins=[0, 25, 35, 45, 55, 100],
            labels=[1, 2, 3, 4, 5],  # Numeric labels
            include_lowest=True
        ).astype(int)
        
        # Молодой клиент (до 30 лет)
        df['IS_YOUNG'] = (df['AGE'] < 30).astype(int)
        
        # Пожилой клиент (старше 50 лет)
        df['IS_SENIOR'] = (df['AGE'] > 50).astype(int)
        
        self.feature_names.extend(['AGE_GROUP', 'IS_YOUNG', 'IS_SENIOR'])
        
        return df
    
    def _create_payment_features(self, df):
        """Агрегированные признаки из истории платежей (PAY_0 to PAY_6)"""
        pay_cols = [col for col in df.columns if col.startswith('PAY_') and col.replace('PAY_', '').isdigit()]
        
        if not pay_cols:
            return df
        
        # Максимальная задержка платежа
        df['PAY_MAX'] = df[pay_cols].max(axis=1)
        
        # Средняя задержка платежа
        df['PAY_MEAN'] = df[pay_cols].mean(axis=1)
        
        # Количество месяцев с задержкой (PAY > 0)
        df['PAY_DELAY_COUNT'] = (df[pay_cols] > 0).sum(axis=1)
        
        # Количество месяцев с серьезной задержкой (PAY >= 2)
        df['PAY_SERIOUS_DELAY_COUNT'] = (df[pay_cols] >= 2).sum(axis=1)
        
        # Есть ли хоть одна задержка
        df['HAS_PAYMENT_DELAY'] = (df['PAY_MAX'] > 0).astype(int)
        
        # Стандартное отклонение платежей (стабильность)
        df['PAY_STD'] = df[pay_cols].std(axis=1)
        
        # Последний статус платежа (самый актуальный)
        if 'PAY_0' in df.columns:
            df['LAST_PAYMENT_STATUS'] = df['PAY_0']
        
        self.feature_names.extend([
            'PAY_MAX', 'PAY_MEAN', 'PAY_DELAY_COUNT', 
            'PAY_SERIOUS_DELAY_COUNT', 'HAS_PAYMENT_DELAY', 
            'PAY_STD', 'LAST_PAYMENT_STATUS'
        ])
        
        return df
    
    def _create_bill_features(self, df):
        """Признаки из сумм счетов (BILL_AMT1 to BILL_AMT6)"""
        bill_cols = [col for col in df.columns if col.startswith('BILL_AMT')]
        
        if not bill_cols:
            return df
        
        # Средняя сумма счета
        df['BILL_MEAN'] = df[bill_cols].mean(axis=1)
        
        # Максимальная сумма счета
        df['BILL_MAX'] = df[bill_cols].max(axis=1)
        
        # Минимальная сумма счета
        df['BILL_MIN'] = df[bill_cols].min(axis=1)
        
        # Стандартное отклонение (изменчивость счетов)
        df['BILL_STD'] = df[bill_cols].std(axis=1)
        
        # Сумма всех счетов
        df['BILL_SUM'] = df[bill_cols].sum(axis=1)
        
        # Последний счет (самый актуальный)
        if 'BILL_AMT1' in df.columns:
            df['LAST_BILL'] = df['BILL_AMT1']
        
        self.feature_names.extend([
            'BILL_MEAN', 'BILL_MAX', 'BILL_MIN', 
            'BILL_STD', 'BILL_SUM', 'LAST_BILL'
        ])
        
        return df
    
    def _create_payment_amount_features(self, df):
        """Признаки из сумм платежей (PAY_AMT1 to PAY_AMT6)"""
        pay_amt_cols = [col for col in df.columns if col.startswith('PAY_AMT')]
        
        if not pay_amt_cols:
            return df
        
        # Средняя сумма платежа
        df['PAY_AMT_MEAN'] = df[pay_amt_cols].mean(axis=1)
        
        # Максимальная сумма платежа
        df['PAY_AMT_MAX'] = df[pay_amt_cols].max(axis=1)
        
        # Минимальная сумма платежа
        df['PAY_AMT_MIN'] = df[pay_amt_cols].min(axis=1)
        
        # Стандартное отклонение платежей
        df['PAY_AMT_STD'] = df[pay_amt_cols].std(axis=1)
        
        # Сумма всех платежей
        df['PAY_AMT_SUM'] = df[pay_amt_cols].sum(axis=1)
        
        # Последний платеж (самый актуальный)
        if 'PAY_AMT1' in df.columns:
            df['LAST_PAYMENT'] = df['PAY_AMT1']
        
        # Количество нулевых платежей (месяцев без платежа)
        df['ZERO_PAYMENT_COUNT'] = (df[pay_amt_cols] == 0).sum(axis=1)
        
        self.feature_names.extend([
            'PAY_AMT_MEAN', 'PAY_AMT_MAX', 'PAY_AMT_MIN',
            'PAY_AMT_STD', 'PAY_AMT_SUM', 'LAST_PAYMENT',
            'ZERO_PAYMENT_COUNT'
        ])
        
        return df
    
    def _create_ratio_features(self, df):
        """Создание отношений между признаками"""
        
        # Отношение среднего платежа к среднему счету
        if 'PAY_AMT_MEAN' in df.columns and 'BILL_MEAN' in df.columns:
            df['PAYMENT_TO_BILL_RATIO'] = np.where(
                df['BILL_MEAN'] > 0,
                df['PAY_AMT_MEAN'] / df['BILL_MEAN'],
                0
            )
            self.feature_names.append('PAYMENT_TO_BILL_RATIO')
        
        # Отношение последнего платежа к последнему счету
        if 'LAST_PAYMENT' in df.columns and 'LAST_BILL' in df.columns:
            df['LAST_PAYMENT_TO_BILL_RATIO'] = np.where(
                df['LAST_BILL'] > 0,
                df['LAST_PAYMENT'] / df['LAST_BILL'],
                0
            )
            self.feature_names.append('LAST_PAYMENT_TO_BILL_RATIO')
        
        # Отношение среднего счета к кредитному лимиту (утилизация)
        if 'BILL_MEAN' in df.columns and 'LIMIT_BAL' in df.columns:
            df['BILL_TO_LIMIT_RATIO'] = np.where(
                df['LIMIT_BAL'] > 0,
                df['BILL_MEAN'] / df['LIMIT_BAL'],
                0
            )
            self.feature_names.append('BILL_TO_LIMIT_RATIO')
        
        return df
    
    def _create_trend_features(self, df):
        """Создание признаков тренда"""
        
        # Тренд в суммах счетов (растет/падает)
        bill_cols = [col for col in df.columns if col.startswith('BILL_AMT')]
        if len(bill_cols) >= 2:
            # Разница между последним и предпоследним счетом
            if 'BILL_AMT1' in df.columns and 'BILL_AMT2' in df.columns:
                df['BILL_TREND'] = df['BILL_AMT1'] - df['BILL_AMT2']
                df['BILL_INCREASING'] = (df['BILL_TREND'] > 0).astype(int)
                self.feature_names.extend(['BILL_TREND', 'BILL_INCREASING'])
        
        # Тренд в платежах
        pay_amt_cols = [col for col in df.columns if col.startswith('PAY_AMT')]
        if len(pay_amt_cols) >= 2:
            if 'PAY_AMT1' in df.columns and 'PAY_AMT2' in df.columns:
                df['PAYMENT_TREND'] = df['PAY_AMT1'] - df['PAY_AMT2']
                df['PAYMENT_INCREASING'] = (df['PAYMENT_TREND'] > 0).astype(int)
                self.feature_names.extend(['PAYMENT_TREND', 'PAYMENT_INCREASING'])
        
        # Тренд в статусе платежей
        pay_cols = [col for col in df.columns if col.startswith('PAY_') and col.replace('PAY_', '').isdigit()]
        if len(pay_cols) >= 2:
            if 'PAY_0' in df.columns and 'PAY_2' in df.columns:
                df['PAY_STATUS_IMPROVING'] = (df['PAY_0'] < df['PAY_2']).astype(int)
                df['PAY_STATUS_WORSENING'] = (df['PAY_0'] > df['PAY_2']).astype(int)
                self.feature_names.extend(['PAY_STATUS_IMPROVING', 'PAY_STATUS_WORSENING'])
        
        return df
    
    def _create_utilization_features(self, df):
        """Признаки утилизации кредита"""
        
        if 'LIMIT_BAL' not in df.columns:
            return df
        
        # Утилизация по последнему счету
        if 'LAST_BILL' in df.columns:
            df['CREDIT_UTILIZATION'] = np.where(
                df['LIMIT_BAL'] > 0,
                df['LAST_BILL'] / df['LIMIT_BAL'],
                0
            )
            # Высокая утилизация (>80%)
            df['HIGH_UTILIZATION'] = (df['CREDIT_UTILIZATION'] > 0.8).astype(int)
            self.feature_names.extend(['CREDIT_UTILIZATION', 'HIGH_UTILIZATION'])
        
        # Средняя утилизация
        if 'BILL_MEAN' in df.columns:
            df['AVG_CREDIT_UTILIZATION'] = np.where(
                df['LIMIT_BAL'] > 0,
                df['BILL_MEAN'] / df['LIMIT_BAL'],
                0
            )
            self.feature_names.append('AVG_CREDIT_UTILIZATION')
        
        return df
    
    def get_feature_names(self):
        """Получить список созданных признаков"""
        return self.feature_names


def create_features(df):
    """
    Удобная функция для создания признаков
    
    Args:
        df: DataFrame с исходными данными
        
    Returns:
        DataFrame с новыми признаками
    """
    engineer = CreditFeatureEngineer()
    return engineer.fit_transform(df)


if __name__ == "__main__":
    # Пример использования
    print("Feature Engineering Module")
    print("Usage:")
    print("  from src.features.build_features import CreditFeatureEngineer")
    print("  engineer = CreditFeatureEngineer()")
    print("  df_with_features = engineer.fit_transform(df)")
