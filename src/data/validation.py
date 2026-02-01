"""
Data validation using Great Expectations
Валидация данных для кредитного скоринга
"""
import argparse
import logging
from pathlib import Path
import pandas as pd
import great_expectations as gx
from great_expectations.core import ExpectationSuite
from great_expectations.expectations.expectation_configuration import (
    ExpectationConfiguration,
)

logger = logging.getLogger(__name__)


class CreditDataValidator:
    """
    Класс для валидации данных кредитного скоринга
    """
    
    def __init__(self, context_root_dir=None):
        """
        Инициализация валидатора
        
        Args:
            context_root_dir: Корневая директория для Great Expectations context
        """
        if context_root_dir is None:
            context_root_dir = Path(__file__).resolve().parents[2] / "great_expectations"
        
        self.context_root_dir = Path(context_root_dir)
        self.context = None
        self.suite_name = "credit_data_validation_suite"
    
    def initialize_context(self):
        """Инициализация Great Expectations context"""
        logger.info("Initializing Great Expectations context...")
        
        if not self.context_root_dir.exists():
            self.context_root_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Created GE directory: {self.context_root_dir}")
        
        try:
            # Попытка загрузить существующий context
            self.context = gx.get_context(context_root_dir=str(self.context_root_dir))
            logger.info("Loaded existing Great Expectations context")
        except Exception:
            # Создание нового context
            self.context = gx.get_context(
                context_root_dir=str(self.context_root_dir),
                mode="file"
            )
            logger.info("Created new Great Expectations context")
        
        return self.context
    
    def create_expectation_suite(self, columns=None):
        """
        Создание набора ожиданий (expectations) для валидации
        """
        logger.info(f"Creating expectation suite: {self.suite_name}")
        
        if self.context is None:
            self.initialize_context()
        
        expectations = self._get_expectations(columns)
        
        # GE v0.x/1.x совместимость
        if hasattr(self.context, "create_expectation_suite"):
            try:
                self.context.delete_expectation_suite(self.suite_name)
                logger.info("Deleted existing expectation suite")
            except Exception:
                pass
            
            suite = self.context.create_expectation_suite(
                expectation_suite_name=self.suite_name,
                overwrite_existing=True
            )
            
            for exp_config in expectations:
                suite.add_expectation(expectation_configuration=exp_config)
            
            self.context.save_expectation_suite(suite, self.suite_name)
        else:
            suite = ExpectationSuite(name=self.suite_name)
            for exp_config in expectations:
                suite.add_expectation_configuration(exp_config)
            self.context.suites.add_or_update(suite)
        
        logger.info(f"Created expectation suite with {len(expectations)} expectations")
        return suite
    
    def _get_expectations(self, columns=None):
        """
        Определение набора правил валидации
        
        Returns:
            list: Список ExpectationConfiguration
        """
        expectations = []
        
        # 1. Проверка существования ключевых колонок
        required_columns = [
            'LIMIT_BAL', 'SEX', 'EDUCATION', 'MARRIAGE', 'AGE',
            'PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6',
            'BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6',
            'PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6'
        ]
        
        for col in required_columns:
            expectations.append(
                ExpectationConfiguration(
                    type="expect_column_to_exist",
                    kwargs={"column": col}
                )
            )
        
        # 2. Проверка на null значения (не должно быть пропусков)
        for col in required_columns:
            expectations.append(
                ExpectationConfiguration(
                    type="expect_column_values_to_not_be_null",
                    kwargs={"column": col}
                )
            )
        
        # 3. Проверка диапазонов значений
        
        # LIMIT_BAL: положительный кредитный лимит
        expectations.append(
            ExpectationConfiguration(
                type="expect_column_values_to_be_between",
                kwargs={"column": "LIMIT_BAL", "min_value": 0, "max_value": 10000000}
            )
        )
        
        # AGE: разумный возраст клиента
        expectations.append(
            ExpectationConfiguration(
                type="expect_column_values_to_be_between",
                kwargs={"column": "AGE", "min_value": 18, "max_value": 100}
            )
        )
        
        # SEX: 1 или 2
        expectations.append(
            ExpectationConfiguration(
                type="expect_column_values_to_be_in_set",
                kwargs={"column": "SEX", "value_set": [1, 2]}
            )
        )
        
        # EDUCATION: 1, 2, 3, или 4
        expectations.append(
            ExpectationConfiguration(
                type="expect_column_values_to_be_in_set",
                kwargs={"column": "EDUCATION", "value_set": [1, 2, 3, 4]}
            )
        )
        
        # MARRIAGE: 1, 2, или 3
        expectations.append(
            ExpectationConfiguration(
                type="expect_column_values_to_be_in_set",
                kwargs={"column": "MARRIAGE", "value_set": [1, 2, 3]}
            )
        )
        
        # 4. Проверка типов данных (разрешаем int32/int64)
        numeric_columns = required_columns
        for col in numeric_columns:
            expectations.append(
                ExpectationConfiguration(
                    type="expect_column_values_to_be_in_type_list",
                    kwargs={"column": col, "type_list": ["int64", "int32", "int"]}
                )
            )
        
        # 5. Проверка целевой переменной (если есть)
        target_candidates = [
            "default.payment.next.month",
            "default payment next month",
            "default",
        ]
        if columns is not None:
            for target_col in target_candidates:
                if target_col in columns:
                    expectations.append(
                        ExpectationConfiguration(
                            type="expect_column_values_to_be_in_set",
                            kwargs={
                                "column": target_col,
                                "value_set": [0, 1]
                            }
                        )
                    )
                    break
        
        return expectations
    
    def validate_dataframe(self, df, raise_on_error=False):
        """
        Валидация DataFrame
        
        Args:
            df: DataFrame для валидации
            raise_on_error: Если True, выбрасывает исключение при ошибке валидации
            
        Returns:
            dict: Результаты валидации
        """
        logger.info("Validating dataframe...")
        
        if self.context is None:
            self.initialize_context()
        
        # Создаём suite на основе текущих колонок
        suite = self.create_expectation_suite(columns=df.columns)
        
        # Создаём Validator (GE v0.x/1.x совместимость)
        if hasattr(self.context, "data_sources"):
            validator = self.context.data_sources.pandas_default.read_dataframe(df)
            results = validator.validate(suite)
        elif hasattr(self.context, "sources"):
            validator = self.context.sources.pandas_default.read_dataframe(df)
            results = validator.validate(expectation_suite=suite)
        else:
            validator = self.context.get_validator(batch_data=df, expectation_suite=suite)
            results = validator.validate()
        
        # Анализ результатов
        success = results.success
        n_total = len(results.results)
        n_success = sum(1 for r in results.results if r.success)
        n_failed = n_total - n_success
        
        logger.info(f"Validation results: {n_success}/{n_total} passed")
        
        if not success:
            logger.warning(f"Validation failed: {n_failed} expectations not met")
            
            # Выводим детали ошибок
            for result in results.results:
                if not result.success:
                    expectation_type = getattr(
                        result.expectation_config,
                        "expectation_type",
                        getattr(result.expectation_config, "type", "unknown")
                    )
                    logger.error(f"Failed: {expectation_type}")
                    logger.error(f"  Column: {result.expectation_config.kwargs.get('column', 'N/A')}")
            
            if raise_on_error:
                raise ValueError(f"Data validation failed: {n_failed} expectations not met")
        
        return {
            'success': success,
            'total_expectations': n_total,
            'successful': n_success,
            'failed': n_failed,
            'results': results
        }
    
    def validate_file(self, file_path, raise_on_error=False):
        """
        Валидация CSV файла
        
        Args:
            file_path: Путь к CSV файлу
            raise_on_error: Если True, выбрасывает исключение при ошибке
            
        Returns:
            dict: Результаты валидации
        """
        logger.info(f"Validating file: {file_path}")
        df = pd.read_csv(file_path)
        return self.validate_dataframe(df, raise_on_error=raise_on_error)


def validate_credit_data(data, raise_on_error=False):
    """
    Удобная функция для валидации данных
    
    Args:
        data: DataFrame или путь к CSV файлу
        raise_on_error: Если True, выбрасывает исключение при ошибке
        
    Returns:
        dict: Результаты валидации
    """
    validator = CreditDataValidator()
    validator.initialize_context()
    validator.create_expectation_suite()
    
    if isinstance(data, pd.DataFrame):
        return validator.validate_dataframe(data, raise_on_error=raise_on_error)
    else:
        return validator.validate_file(data, raise_on_error=raise_on_error)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    parser = argparse.ArgumentParser(
        description="Validate credit data with Great Expectations"
    )
    parser.add_argument(
        "data_file",
        type=str,
        help="Path to CSV file for validation"
    )
    parser.add_argument(
        "--raise-on-error",
        action="store_true",
        help="Fail with non-zero exit code if validation fails"
    )
    
    args = parser.parse_args()
    
    print("Data Validation Module (Great Expectations)")
    print("=" * 60)
    print(f"Validating file: {args.data_file}")
    
    results = validate_credit_data(
        args.data_file,
        raise_on_error=args.raise_on_error
    )
    
    print(f"\nValidation {'PASSED' if results['success'] else 'FAILED'}")
    print(f"Successful: {results['successful']}/{results['total_expectations']}")
