"""
Run multiple experiments script
Скрипт для запуска нескольких экспериментов с разными моделями и параметрами
"""
import logging
from pathlib import Path
from src.models.train import run_experiment

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def run_all_experiments(train_path='data/processed/train.csv', test_path='data/processed/test.csv'):
    """
    Запуск всех экспериментов
    
    Args:
        train_path: Путь к train.csv
        test_path: Путь к test.csv
    """
    
    experiments = [
        {
            'name': 'Experiment 1: Logistic Regression (базовая)',
            'model_type': 'logistic_regression',
            'use_feature_engineering': False,
            'use_hyperparameter_tuning': False
        },
        {
            'name': 'Experiment 2: Logistic Regression + Feature Engineering',
            'model_type': 'logistic_regression',
            'use_feature_engineering': True,
            'use_hyperparameter_tuning': False
        },
        {
            'name': 'Experiment 3: Logistic Regression + FE + Hyperparameter Tuning',
            'model_type': 'logistic_regression',
            'use_feature_engineering': True,
            'use_hyperparameter_tuning': True
        },
        {
            'name': 'Experiment 4: Random Forest + Feature Engineering',
            'model_type': 'random_forest',
            'use_feature_engineering': True,
            'use_hyperparameter_tuning': False
        },
        {
            'name': 'Experiment 5: Gradient Boosting + Feature Engineering',
            'model_type': 'gradient_boosting',
            'use_feature_engineering': True,
            'use_hyperparameter_tuning': False
        },
        {
            'name': 'Experiment 6: Random Forest + FE + Hyperparameter Tuning',
            'model_type': 'random_forest',
            'use_feature_engineering': True,
            'use_hyperparameter_tuning': True
        }
    ]
    
    results = []
    
    for i, exp in enumerate(experiments, 1):
        logger.info("\n" + "="*80)
        logger.info(f"Running {exp['name']}")
        logger.info("="*80)
        
        try:
            model, metrics = run_experiment(
                train_path=train_path,
                test_path=test_path,
                model_type=exp['model_type'],
                use_feature_engineering=exp['use_feature_engineering'],
                use_hyperparameter_tuning=exp['use_hyperparameter_tuning'],
                experiment_name="Credit_Default_Prediction",
                run_name=f"exp_{i}_{exp['model_type']}"
            )
            
            results.append({
                'experiment': exp['name'],
                'metrics': metrics
            })
            
            logger.info(f"✓ {exp['name']} completed successfully")
            
        except Exception as e:
            logger.error(f"✗ {exp['name']} failed: {str(e)}")
            results.append({
                'experiment': exp['name'],
                'error': str(e)
            })
    
    # Сводка результатов
    logger.info("\n" + "="*80)
    logger.info("EXPERIMENTS SUMMARY")
    logger.info("="*80)
    
    for result in results:
        print(f"\n{result['experiment']}")
        if 'metrics' in result:
            print(f"  ROC-AUC: {result['metrics'].get('roc_auc', 'N/A'):.4f}")
            print(f"  F1-Score: {result['metrics'].get('f1_score', 'N/A'):.4f}")
        else:
            print(f"  Error: {result.get('error', 'Unknown')}")
    
    logger.info("\n" + "="*80)
    logger.info("All experiments completed!")
    logger.info("Run 'mlflow ui' to view results in MLflow UI")
    logger.info("="*80)
    
    return results


if __name__ == '__main__':
    run_all_experiments()
