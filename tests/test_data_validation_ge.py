"""
Tests for Great Expectations data validation
"""
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.validation import CreditDataValidator


def make_valid_df(n_rows=50):
    """Создание валидного набора данных для GE"""
    rng = np.random.default_rng(42)
    data = {
        'LIMIT_BAL': rng.integers(10000, 500000, n_rows, dtype=np.int64),
        'SEX': rng.choice([1, 2], n_rows),
        'EDUCATION': rng.choice([1, 2, 3, 4], n_rows),
        'MARRIAGE': rng.choice([1, 2, 3], n_rows),
        'AGE': rng.integers(18, 90, n_rows, dtype=np.int64),
        'PAY_0': rng.integers(-2, 9, n_rows, dtype=np.int64),
        'PAY_2': rng.integers(-2, 9, n_rows, dtype=np.int64),
        'PAY_3': rng.integers(-2, 9, n_rows, dtype=np.int64),
        'PAY_4': rng.integers(-2, 9, n_rows, dtype=np.int64),
        'PAY_5': rng.integers(-2, 9, n_rows, dtype=np.int64),
        'PAY_6': rng.integers(-2, 9, n_rows, dtype=np.int64),
        'BILL_AMT1': rng.integers(0, 100000, n_rows, dtype=np.int64),
        'BILL_AMT2': rng.integers(0, 100000, n_rows, dtype=np.int64),
        'BILL_AMT3': rng.integers(0, 100000, n_rows, dtype=np.int64),
        'BILL_AMT4': rng.integers(0, 100000, n_rows, dtype=np.int64),
        'BILL_AMT5': rng.integers(0, 100000, n_rows, dtype=np.int64),
        'BILL_AMT6': rng.integers(0, 100000, n_rows, dtype=np.int64),
        'PAY_AMT1': rng.integers(0, 50000, n_rows, dtype=np.int64),
        'PAY_AMT2': rng.integers(0, 50000, n_rows, dtype=np.int64),
        'PAY_AMT3': rng.integers(0, 50000, n_rows, dtype=np.int64),
        'PAY_AMT4': rng.integers(0, 50000, n_rows, dtype=np.int64),
        'PAY_AMT5': rng.integers(0, 50000, n_rows, dtype=np.int64),
        'PAY_AMT6': rng.integers(0, 50000, n_rows, dtype=np.int64),
        'default.payment.next.month': rng.choice([0, 1], n_rows),
    }
    return pd.DataFrame(data)


def test_ge_validation_passes_for_valid_data(tmp_path):
    """Валидные данные должны проходить GE-проверки"""
    df = make_valid_df()
    validator = CreditDataValidator(context_root_dir=tmp_path / "ge")
    validator.initialize_context()
    validator.create_expectation_suite()

    results = validator.validate_dataframe(df, raise_on_error=True)
    assert results['success'] is True


def test_ge_validation_fails_on_anomaly(tmp_path):
    """Невалидные данные должны падать на GE-проверке"""
    df = make_valid_df()
    df.loc[0, 'AGE'] = 200  # невалидный возраст

    validator = CreditDataValidator(context_root_dir=tmp_path / "ge")
    validator.initialize_context()
    validator.create_expectation_suite()

    with pytest.raises(ValueError):
        validator.validate_dataframe(df, raise_on_error=True)
