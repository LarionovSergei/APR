"""
ONNX conversion and validation script
Конвертация модели в ONNX формат и валидация корректности
"""
import argparse
import logging
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
import torch
import onnx
import onnxruntime as ort
from sklearn.metrics import roc_auc_score, mean_absolute_error
import joblib
import json

# Добавляем корень проекта в путь
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.models.neural_network import NeuralNetworkClassifier

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def convert_pytorch_to_onnx(
    pytorch_model: NeuralNetworkClassifier,
    onnx_path: str,
    input_dim: int,
    opset_version: int = 14
):
    """
    Конвертация PyTorch модели в ONNX
    
    Args:
        pytorch_model: Обученная PyTorch модель
        onnx_path: Путь для сохранения ONNX модели
        input_dim: Размерность входных данных
        opset_version: Версия ONNX opset
    """
    logger.info("="*60)
    logger.info("Converting PyTorch model to ONNX")
    logger.info("="*60)
    
    # Переводим модель в режим eval
    pytorch_model.model.eval()
    
    # Создаем dummy input
    dummy_input = torch.randn(1, input_dim).to(pytorch_model.device)
    
    # Конвертация
    Path(onnx_path).parent.mkdir(parents=True, exist_ok=True)
    
    torch.onnx.export(
        pytorch_model.model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )
    
    logger.info(f"ONNX model saved to: {onnx_path}")
    
    # Проверка корректности ONNX модели
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    logger.info("ONNX model validation: OK")
    
    # Информация о модели
    logger.info(f"ONNX opset version: {opset_version}")
    logger.info(f"Model inputs: {[inp.name for inp in onnx_model.graph.input]}")
    logger.info(f"Model outputs: {[out.name for out in onnx_model.graph.output]}")
    
    logger.info("="*60)


def validate_onnx_conversion(
    pytorch_model: NeuralNetworkClassifier,
    onnx_path: str,
    X_test: np.ndarray,
    y_test: np.ndarray = None,
    n_samples: int = 1000,
    tolerance: float = 1e-5
):
    """
    Валидация корректности ONNX конвертации
    
    Args:
        pytorch_model: Исходная PyTorch модель
        onnx_path: Путь к ONNX модели
        X_test: Тестовые данные
        y_test: Тестовые метки (опционально)
        n_samples: Количество сэмплов для проверки
        tolerance: Допустимая погрешность
        
    Returns:
        dict: Результаты валидации
    """
    logger.info("="*60)
    logger.info("Validating ONNX conversion")
    logger.info("="*60)
    
    # Ограничиваем количество сэмплов
    if len(X_test) > n_samples:
        indices = np.random.choice(len(X_test), n_samples, replace=False)
        X_sample = X_test[indices]
        y_sample = y_test[indices] if y_test is not None else None
    else:
        X_sample = X_test
        y_sample = y_test
    
    # Предсказания PyTorch модели
    logger.info("Running PyTorch inference...")
    pytorch_proba = pytorch_model.predict_proba(X_sample)[:, 1]
    
    # Предсказания ONNX модели
    logger.info("Running ONNX inference...")
    ort_session = ort.InferenceSession(onnx_path)
    
    # Подготовка входных данных для ONNX
    X_scaled = pytorch_model.scaler.transform(X_sample)
    ort_inputs = {ort_session.get_inputs()[0].name: X_scaled.astype(np.float32)}
    ort_outputs = ort_session.run(None, ort_inputs)
    onnx_proba = ort_outputs[0].flatten()
    
    # Сравнение результатов
    mae = mean_absolute_error(pytorch_proba, onnx_proba)
    max_diff = np.max(np.abs(pytorch_proba - onnx_proba))
    
    logger.info(f"Samples compared: {len(X_sample)}")
    logger.info(f"Mean Absolute Error: {mae:.8f}")
    logger.info(f"Max Difference: {max_diff:.8f}")
    logger.info(f"Tolerance: {tolerance}")
    
    # Проверка метрик
    results = {
        'n_samples': len(X_sample),
        'mae': float(mae),
        'max_diff': float(max_diff),
        'tolerance': tolerance,
        'validation_passed': max_diff < tolerance
    }
    
    if y_sample is not None:
        pytorch_auc = roc_auc_score(y_sample, pytorch_proba)
        onnx_auc = roc_auc_score(y_sample, onnx_proba)
        auc_diff = abs(pytorch_auc - onnx_auc)
        
        logger.info(f"PyTorch ROC-AUC: {pytorch_auc:.6f}")
        logger.info(f"ONNX ROC-AUC: {onnx_auc:.6f}")
        logger.info(f"AUC Difference: {auc_diff:.6f}")
        
        results.update({
            'pytorch_auc': float(pytorch_auc),
            'onnx_auc': float(onnx_auc),
            'auc_diff': float(auc_diff)
        })
    
    if results['validation_passed']:
        logger.info("✓ Validation PASSED: ONNX model predictions match PyTorch")
    else:
        logger.warning("✗ Validation FAILED: Differences exceed tolerance")
    
    logger.info("="*60)
    
    return results


def benchmark_inference(
    pytorch_model: NeuralNetworkClassifier,
    onnx_path: str,
    X_test: np.ndarray,
    n_runs: int = 100,
    batch_sizes: list = [1, 10, 100, 1000]
):
    """
    Бенчмарк производительности PyTorch vs ONNX
    
    Args:
        pytorch_model: PyTorch модель
        onnx_path: Путь к ONNX модели
        X_test: Тестовые данные
        n_runs: Количество прогонов для усреднения
        batch_sizes: Размеры батчей для тестирования
        
    Returns:
        dict: Результаты бенчмарка
    """
    logger.info("="*60)
    logger.info("Benchmarking inference performance")
    logger.info("="*60)
    
    # ONNX session
    ort_session = ort.InferenceSession(onnx_path)
    
    results = []
    
    for batch_size in batch_sizes:
        if batch_size > len(X_test):
            continue
        
        logger.info(f"\nBatch size: {batch_size}")
        
        # Подготовка данных
        X_batch = X_test[:batch_size]
        X_scaled = pytorch_model.scaler.transform(X_batch)
        
        # PyTorch benchmark
        pytorch_times = []
        for _ in range(n_runs):
            start = time.perf_counter()
            _ = pytorch_model.predict_proba(X_batch)
            end = time.perf_counter()
            pytorch_times.append(end - start)
        
        pytorch_avg = np.mean(pytorch_times) * 1000  # в миллисекундах
        pytorch_std = np.std(pytorch_times) * 1000
        
        # ONNX benchmark
        onnx_times = []
        ort_inputs = {ort_session.get_inputs()[0].name: X_scaled.astype(np.float32)}
        
        for _ in range(n_runs):
            start = time.perf_counter()
            _ = ort_session.run(None, ort_inputs)
            end = time.perf_counter()
            onnx_times.append(end - start)
        
        onnx_avg = np.mean(onnx_times) * 1000
        onnx_std = np.std(onnx_times) * 1000
        
        speedup = pytorch_avg / onnx_avg
        
        logger.info(f"  PyTorch: {pytorch_avg:.3f} ± {pytorch_std:.3f} ms")
        logger.info(f"  ONNX:    {onnx_avg:.3f} ± {onnx_std:.3f} ms")
        logger.info(f"  Speedup: {speedup:.2f}x")
        
        results.append({
            'batch_size': batch_size,
            'pytorch_mean_ms': float(pytorch_avg),
            'pytorch_std_ms': float(pytorch_std),
            'onnx_mean_ms': float(onnx_avg),
            'onnx_std_ms': float(onnx_std),
            'speedup': float(speedup)
        })
    
    logger.info("="*60)
    
    return results


def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description='Convert PyTorch model to ONNX and validate'
    )
    
    parser.add_argument(
        '--pytorch-model',
        type=str,
        required=True,
        help='Path to PyTorch model (.pth)'
    )
    parser.add_argument(
        '--onnx-model',
        type=str,
        default='models/neural_network_model.onnx',
        help='Path to save ONNX model'
    )
    parser.add_argument(
        '--test-data',
        type=str,
        default='data/processed/test.csv',
        help='Path to test data for validation'
    )
    parser.add_argument(
        '--n-runs',
        type=int,
        default=100,
        help='Number of runs for benchmarking'
    )
    parser.add_argument(
        '--output-report',
        type=str,
        default='reports/onnx_validation_report.json',
        help='Path to save validation report'
    )
    
    args = parser.parse_args()
    
    # Загрузка PyTorch модели
    logger.info(f"Loading PyTorch model from {args.pytorch_model}")
    pytorch_model = NeuralNetworkClassifier.load(args.pytorch_model, device='cpu')
    
    # Загрузка тестовых данных
    logger.info(f"Loading test data from {args.test_data}")
    test_df = pd.read_csv(args.test_data)
    
    # Определяем целевую переменную
    target_cols = ['default.payment.next.month', 'default payment next month', 'default']
    target_col = None
    for col in target_cols:
        if col in test_df.columns:
            target_col = col
            break
    
    if target_col is None:
        raise ValueError("Target column not found")
    
    X_test = test_df.drop(columns=[target_col]).values
    y_test = test_df[target_col].values
    
    input_dim = X_test.shape[1]
    
    # 1. Конвертация в ONNX
    convert_pytorch_to_onnx(
        pytorch_model=pytorch_model,
        onnx_path=args.onnx_model,
        input_dim=input_dim
    )
    
    # 2. Валидация корректности
    validation_results = validate_onnx_conversion(
        pytorch_model=pytorch_model,
        onnx_path=args.onnx_model,
        X_test=X_test,
        y_test=y_test
    )
    
    # 3. Бенчмарк производительности
    benchmark_results = benchmark_inference(
        pytorch_model=pytorch_model,
        onnx_path=args.onnx_model,
        X_test=X_test,
        n_runs=args.n_runs
    )
    
    # Сохранение отчета
    report = {
        'pytorch_model': args.pytorch_model,
        'onnx_model': args.onnx_model,
        'validation': validation_results,
        'benchmark': benchmark_results
    }
    
    Path(args.output_report).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_report, 'w') as f:
        json.dump(report, f, indent=2)
    
    logger.info(f"\nValidation report saved to: {args.output_report}")


if __name__ == '__main__':
    main()
