"""
Data drift monitoring script
Мониторинг дрифта данных с использованием Population Stability Index (PSI)
"""
import pandas as pd
import numpy as np
import logging
from pathlib import Path
import json
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def calculate_psi(expected, actual, buckets=10):
    """
    Calculate Population Stability Index (PSI)
    
    PSI показывает насколько распределение данных изменилось.
    PSI < 0.1: нет значительного изменения
    0.1 <= PSI < 0.2: небольшое изменение
    PSI >= 0.2: значительное изменение, требуется внимание
    
    Args:
        expected: Базовое распределение (train data)
        actual: Актуальное распределение (new data)
        buckets: Количество бакетов для дискретизации
        
    Returns:
        float: PSI value
    """
    def create_buckets(data, bins):
        """Создание бакетов"""
        if len(np.unique(data)) <= buckets:
            # Для категориальных или малого количества уникальных значений
            breakpoints = np.unique(data)
        else:
            # Для непрерывных значений
            breakpoints = np.percentile(data, np.linspace(0, 100, bins + 1))
        return breakpoints
    
    # Создаём бакеты на основе expected
    breakpoints = create_buckets(expected, buckets)
    
    # Дискретизация
    expected_percents = np.histogram(expected, bins=breakpoints)[0] / len(expected)
    actual_percents = np.histogram(actual, bins=breakpoints)[0] / len(actual)
    
    # Добавляем малое значение чтобы избежать деления на 0
    expected_percents = np.where(expected_percents == 0, 0.0001, expected_percents)
    actual_percents = np.where(actual_percents == 0, 0.0001, actual_percents)
    
    # Расчет PSI
    psi_values = (actual_percents - expected_percents) * np.log(actual_percents / expected_percents)
    psi = np.sum(psi_values)
    
    return psi


def calculate_feature_psi(train_df, test_df, feature):
    """
    Расчет PSI для одного признака
    
    Args:
        train_df: Training DataFrame
        test_df: Test DataFrame
        feature: Название признака
        
    Returns:
        float: PSI value
    """
    try:
        expected = train_df[feature].dropna()
        actual = test_df[feature].dropna()
        
        if len(expected) == 0 or len(actual) == 0:
            logger.warning(f"Empty data for feature {feature}")
            return None
        
        psi = calculate_psi(expected.values, actual.values)
        return psi
    
    except Exception as e:
        logger.error(f"Error calculating PSI for {feature}: {e}")
        return None


def monitor_data_drift(train_path, new_data_path, output_dir='reports/monitoring'):
    """
    Мониторинг дрифта данных
    
    Args:
        train_path: Путь к training data (baseline)
        new_data_path: Путь к новым данным
        output_dir: Директория для сохранения отчетов
        
    Returns:
        dict: Результаты мониторинга
    """
    logger.info("="*60)
    logger.info("Starting data drift monitoring")
    logger.info("="*60)
    
    # Загрузка данных
    logger.info(f"Loading baseline data from {train_path}")
    train_df = pd.read_csv(train_path)
    
    logger.info(f"Loading new data from {new_data_path}")
    new_df = pd.read_csv(new_data_path)
    
    # Получаем список признаков (исключаем целевую переменную)
    target_cols = ['default.payment.next.month', 'default payment next month', 'default']
    features = [col for col in train_df.columns if col not in target_cols and col in new_df.columns]
    
    logger.info(f"Analyzing {len(features)} features")
    
    # Расчет PSI для каждого признака
    psi_results = {}
    for feature in features:
        psi = calculate_feature_psi(train_df, new_df, feature)
        if psi is not None:
            psi_results[feature] = psi
            
            # Интерпретация
            if psi < 0.1:
                status = "✓ OK"
            elif psi < 0.2:
                status = "⚠ WARNING"
            else:
                status = "✗ CRITICAL"
            
            logger.info(f"{feature:.<40} PSI: {psi:.4f} {status}")
    
    # Сортировка по PSI
    sorted_psi = dict(sorted(psi_results.items(), key=lambda x: x[1], reverse=True))
    
    # Статистика
    critical_features = [f for f, psi in psi_results.items() if psi >= 0.2]
    warning_features = [f for f, psi in psi_results.items() if 0.1 <= psi < 0.2]
    stable_features = [f for f, psi in psi_results.items() if psi < 0.1]
    
    # Создание отчета
    report = {
        'timestamp': datetime.now().isoformat(),
        'baseline_data': str(train_path),
        'new_data': str(new_data_path),
        'baseline_size': len(train_df),
        'new_data_size': len(new_df),
        'n_features_analyzed': len(features),
        'psi_results': sorted_psi,
        'summary': {
            'n_critical': len(critical_features),
            'n_warning': len(warning_features),
            'n_stable': len(stable_features),
            'critical_features': critical_features,
            'warning_features': warning_features,
            'average_psi': np.mean(list(psi_results.values())),
            'max_psi': max(psi_results.values()) if psi_results else 0,
            'max_psi_feature': max(psi_results, key=psi_results.get) if psi_results else None
        }
    }
    
    # Сохранение отчета
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    report_path = output_path / f"drift_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    logger.info(f"Report saved to {report_path}")
    
    # Визуализация
    plot_psi_results(sorted_psi, output_path / "psi_summary.png")
    
    # Вывод итогов
    logger.info("\n" + "="*60)
    logger.info("DRIFT MONITORING SUMMARY")
    logger.info("="*60)
    logger.info(f"Critical features (PSI >= 0.2): {len(critical_features)}")
    logger.info(f"Warning features (0.1 <= PSI < 0.2): {len(warning_features)}")
    logger.info(f"Stable features (PSI < 0.1): {len(stable_features)}")
    logger.info(f"Average PSI: {report['summary']['average_psi']:.4f}")
    logger.info(f"Max PSI: {report['summary']['max_psi']:.4f} ({report['summary']['max_psi_feature']})")
    
    if critical_features:
        logger.warning("\n⚠ ATTENTION: Critical drift detected in features:")
        for feature in critical_features:
            logger.warning(f"  - {feature}: PSI = {psi_results[feature]:.4f}")
        logger.warning("\nRecommendation: Consider retraining the model")
    
    logger.info("="*60)
    
    return report


def plot_psi_results(psi_results, save_path):
    """
    Визуализация результатов PSI
    
    Args:
        psi_results: Словарь с PSI значениями
        save_path: Путь для сохранения графика
    """
    if not psi_results:
        logger.warning("No PSI results to plot")
        return
    
    # Берем топ 20 признаков по PSI
    top_features = dict(list(psi_results.items())[:20])
    
    # Создание графика
    plt.figure(figsize=(12, 8))
    
    features = list(top_features.keys())
    psi_values = list(top_features.values())
    
    # Цвета в зависимости от уровня PSI
    colors = ['green' if psi < 0.1 else 'orange' if psi < 0.2 else 'red' for psi in psi_values]
    
    plt.barh(features, psi_values, color=colors, alpha=0.7)
    
    # Пороговые линии
    plt.axvline(x=0.1, color='orange', linestyle='--', label='Warning threshold (0.1)', alpha=0.5)
    plt.axvline(x=0.2, color='red', linestyle='--', label='Critical threshold (0.2)', alpha=0.5)
    
    plt.xlabel('PSI Value', fontsize=12)
    plt.ylabel('Feature', fontsize=12)
    plt.title('Population Stability Index (PSI) by Feature\n(Top 20)', fontsize=14)
    plt.legend()
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    logger.info(f"PSI plot saved to {save_path}")
    plt.close()


def simulate_new_data(test_path, drift_factor=0.1):
    """
    Симуляция новых данных с дрифтом для тестирования
    
    Args:
        test_path: Путь к test data
        drift_factor: Фактор дрифта (0-1)
        
    Returns:
        DataFrame: Симулированные данные
    """
    logger.info(f"Simulating new data with drift factor {drift_factor}")
    
    df = pd.read_csv(test_path)
    df_simulated = df.copy()
    
    # Добавляем шум к численным признакам
    numeric_cols = df_simulated.select_dtypes(include=[np.number]).columns
    target_cols = ['default.payment.next.month', 'default payment next month', 'default']
    numeric_cols = [col for col in numeric_cols if col not in target_cols]
    
    for col in numeric_cols:
        if df_simulated[col].std() > 0:
            noise = np.random.normal(0, df_simulated[col].std() * drift_factor, len(df_simulated))
            df_simulated[col] = df_simulated[col] + noise
    
    return df_simulated


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Monitor data drift using PSI')
    parser.add_argument(
        '--baseline',
        type=str,
        default='data/processed/train.csv',
        help='Path to baseline (training) data'
    )
    parser.add_argument(
        '--new-data',
        type=str,
        default='data/processed/test.csv',
        help='Path to new data to compare'
    )
    parser.add_argument(
        '--simulate',
        action='store_true',
        help='Simulate drift in test data'
    )
    parser.add_argument(
        '--drift-factor',
        type=float,
        default=0.3,
        help='Drift factor for simulation (0-1)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='reports/monitoring',
        help='Output directory for reports'
    )
    
    args = parser.parse_args()
    
    # Симуляция новых данных если указан флаг
    if args.simulate:
        logger.info("Simulating new data with drift...")
        simulated_df = simulate_new_data(args.new_data, args.drift_factor)
        simulated_path = Path(args.output_dir) / 'simulated_data.csv'
        simulated_path.parent.mkdir(parents=True, exist_ok=True)
        simulated_df.to_csv(simulated_path, index=False)
        logger.info(f"Simulated data saved to {simulated_path}")
        new_data_path = simulated_path
    else:
        new_data_path = args.new_data
    
    # Запуск мониторинга
    report = monitor_data_drift(
        train_path=args.baseline,
        new_data_path=new_data_path,
        output_dir=args.output_dir
    )
