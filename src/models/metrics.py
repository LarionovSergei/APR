"""
Metrics calculation module
Расчет метрик качества модели
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_auc_score, roc_curve, auc,
    precision_score, recall_score, f1_score,
    accuracy_score, confusion_matrix,
    classification_report, precision_recall_curve,
    average_precision_score
)
import logging

logger = logging.getLogger(__name__)


def calculate_classification_metrics(y_true, y_pred, y_pred_proba=None):
    """
    Расчет всех метрик классификации
    
    Args:
        y_true: Истинные метки
        y_pred: Предсказанные метки
        y_pred_proba: Вероятности класса 1 (опционально)
        
    Returns:
        dict: Словарь с метриками
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1_score': f1_score(y_true, y_pred, zero_division=0)
    }
    
    # Метрики на основе вероятностей
    if y_pred_proba is not None:
        metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
        metrics['average_precision'] = average_precision_score(y_true, y_pred_proba)
    
    return metrics


def print_metrics(metrics, title="Model Performance Metrics"):
    """
    Красивый вывод метрик
    
    Args:
        metrics: Словарь с метриками
        title: Заголовок
    """
    print("\n" + "="*60)
    print(title)
    print("="*60)
    
    for metric_name, value in metrics.items():
        print(f"{metric_name:.<30} {value:.4f}")
    
    print("="*60 + "\n")


def plot_roc_curve(y_true, y_pred_proba, save_path=None):
    """
    Построение ROC-кривой
    
    Args:
        y_true: Истинные метки
        y_pred_proba: Вероятности класса 1
        save_path: Путь для сохранения графика (опционально)
        
    Returns:
        tuple: (fpr, tpr, thresholds, auc_score)
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(10, 8))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=14)
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"ROC curve saved to {save_path}")
    
    return fpr, tpr, thresholds, roc_auc


def plot_precision_recall_curve(y_true, y_pred_proba, save_path=None):
    """
    Построение Precision-Recall кривой
    
    Args:
        y_true: Истинные метки
        y_pred_proba: Вероятности класса 1
        save_path: Путь для сохранения графика (опционально)
        
    Returns:
        tuple: (precision, recall, thresholds, avg_precision)
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
    avg_precision = average_precision_score(y_true, y_pred_proba)
    
    plt.figure(figsize=(10, 8))
    plt.plot(recall, precision, color='blue', lw=2, label=f'PR curve (AP = {avg_precision:.4f})')
    plt.axhline(y=y_true.mean(), color='red', linestyle='--', label=f'Baseline (Default Rate = {y_true.mean():.4f})')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Recall Curve', fontsize=14)
    plt.legend(loc="lower left", fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Precision-Recall curve saved to {save_path}")
    
    return precision, recall, thresholds, avg_precision


def plot_confusion_matrix(y_true, y_pred, save_path=None):
    """
    Построение матрицы ошибок
    
    Args:
        y_true: Истинные метки
        y_pred: Предсказанные метки
        save_path: Путь для сохранения графика (опционально)
        
    Returns:
        np.ndarray: Матрица ошибок
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                xticklabels=['No Default', 'Default'],
                yticklabels=['No Default', 'Default'])
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('Actual', fontsize=12)
    plt.title('Confusion Matrix', fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Confusion matrix saved to {save_path}")
    
    return cm


def plot_feature_importance(model, feature_names, top_n=20, save_path=None):
    """
    Построение важности признаков
    
    Args:
        model: Обученная модель (должна иметь feature_importances_ или coef_)
        feature_names: Названия признаков
        top_n: Количество топ признаков для отображения
        save_path: Путь для сохранения графика (опционально)
    """
    # Получаем важность признаков
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importances = np.abs(model.coef_[0])
    else:
        logger.warning("Model doesn't have feature importances")
        return
    
    # Сортируем по важности
    indices = np.argsort(importances)[::-1][:top_n]
    
    plt.figure(figsize=(10, 8))
    plt.barh(range(len(indices)), importances[indices])
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.xlabel('Feature Importance', fontsize=12)
    plt.title(f'Top {top_n} Feature Importances', fontsize=14)
    plt.gca().invert_yaxis()
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Feature importance plot saved to {save_path}")


def generate_classification_report(y_true, y_pred, y_pred_proba=None):
    """
    Генерация полного отчета по классификации
    
    Args:
        y_true: Истинные метки
        y_pred: Предсказанные метки
        y_pred_proba: Вероятности класса 1 (опционально)
        
    Returns:
        dict: Полный отчет с метриками
    """
    report = {
        'metrics': calculate_classification_metrics(y_true, y_pred, y_pred_proba),
        'classification_report': classification_report(y_true, y_pred, output_dict=True),
        'confusion_matrix': confusion_matrix(y_true, y_pred).tolist()
    }
    
    return report


def evaluate_model(model, X_test, y_test, output_dir=None):
    """
    Полная оценка модели с генерацией всех метрик и графиков
    
    Args:
        model: Обученная модель
        X_test: Тестовые признаки
        y_test: Тестовые метки
        output_dir: Директория для сохранения графиков
        
    Returns:
        dict: Словарь с метриками
    """
    logger.info("Evaluating model...")
    
    # Предсказания
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Расчет метрик
    metrics = calculate_classification_metrics(y_test, y_pred, y_pred_proba)
    
    # Вывод метрик
    print_metrics(metrics, title="Test Set Performance")
    
    # Построение графиков
    if output_dir:
        from pathlib import Path
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        plot_roc_curve(y_test, y_pred_proba, save_path=output_path / "roc_curve.png")
        plot_precision_recall_curve(y_test, y_pred_proba, save_path=output_path / "precision_recall_curve.png")
        plot_confusion_matrix(y_test, y_pred, save_path=output_path / "confusion_matrix.png")
        
        plt.close('all')  # Закрыть все графики
    
    return metrics


if __name__ == "__main__":
    print("Metrics Module")
    print("Usage:")
    print("  from src.models.metrics import evaluate_model")
    print("  metrics = evaluate_model(model, X_test, y_test, output_dir='reports/figures')")
