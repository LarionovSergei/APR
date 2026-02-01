# 💳 Credit Default Prediction - PD Model Pipeline

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

Автоматизированный end-to-end ML-пайплайн для предсказания вероятности дефолта клиента кредитной карты (PD-модель) с использованием современных практик MLOps.

## 📋 Описание проекта

Проект реализует сквозной автоматизированный пайплайн разработки, тестирования, развёртывания и мониторинга модели машинного обучения для предсказания вероятности дефолта клиента в финансовой сфере.

**Датасет:** [Default of Credit Card Clients Dataset](https://archive.ics.uci.edu/ml/datasets/default+of+credit+card+clients) (UCI Machine Learning Repository)
- 30,000 клиентов с данными о кредитных картах
- 23 признака (демографические, история платежей, суммы счетов)
- Бинарная классификация: дефолт (1) или нет дефолта (0)

## 🏗️ Структура проекта

```
📦 APR/
├── 📂 data/
│   ├── 📂 raw/                      # Исходные данные (версионируются DVC)
│   ├── 📂 interim/                  # Промежуточные данные
│   ├── 📂 processed/                # Обработанные данные для обучения
│   └── 📄 DATASET_INSTRUCTIONS.md  # Инструкции по загрузке данных
│
├── 📂 models/                       # Обученные модели (версионируются DVC)
│   └── logistic_regression_model.pkl
│
├── 📂 notebooks/                    # Jupyter notebooks
│   ├── 01_exploratory_data_analysis.ipynb
│   └── README.md
│
├── 📂 reports/                      # Отчёты и визуализации
│   ├── 📂 figures/                 # Графики (ROC, confusion matrix, и др.)
│   └── 📂 monitoring/              # Отчёты мониторинга дрифта
│
├── 📂 airflow/                      # Airflow DAGs
│   ├── 📂 dags/
│   └── 📄 README.md
│
├── 📂 infra/
│   └── 📂 terraform/               # Terraform IaC (VPC/K8S/Storage/Monitoring)
│
├── 📂 monitoring/                   # Prometheus/Grafana/Loki configs and runbook
│
├── 📂 src/                          # Исходный код проекта
│   ├── 📂 data/                    # Обработка данных
│   │   ├── __init__.py
│   │   ├── download_data.py        # Загрузка датасета
│   │   ├── make_dataset.py         # Очистка и разделение данных
│   │   ├── utils.py                # Вспомогательные функции
│   │   └── validation.py           # Валидация данных (Great Expectations)
│   │
│   ├── 📂 features/                # Feature engineering
│   │   ├── __init__.py
│   │   └── build_features.py       # Создание признаков
│   │
│   ├── 📂 models/                  # Обучение моделей
│   │   ├── __init__.py
│   │   ├── pipeline.py             # Sklearn Pipeline
│   │   ├── train.py                # Обучение с MLflow
│   │   ├── run_experiments.py      # Запуск экспериментов
│   │   └── metrics.py              # Расчёт метрик
│   │
│   ├── 📂 api/                     # FastAPI приложение
│   │   ├── __init__.py
│   │   └── app.py                  # REST API
│   │
│   └── 📂 monitoring/              # Мониторинг
│       ├── __init__.py
│       └── drift_monitor.py        # Мониторинг дрифта (PSI)
│
├── 📂 tests/                        # Unit-тесты (pytest)
│   ├── __init__.py
│   ├── test_data_processing.py
│   ├── test_features.py
│   └── test_models.py
│
├── 📂 .github/workflows/            # CI/CD
│   └── ci-cd.yml                   # GitHub Actions
│
├── 📂 .dvc/                         # DVC конфигурация
│   └── config
│
├── 📄 dvc.yaml                     # DVC pipeline
├── 📄 Dockerfile                   # Docker образ
├── 📄 .dockerignore
├── 📄 requirements.txt             # Python зависимости
├── 📄 setup.py                     # Установка пакета
├── 📄 pyproject.toml               # Конфигурация инструментов
├── 📄 pytest.ini                   # Конфигурация pytest
├── 📄 .gitignore
├── 📄 DVC_INSTRUCTIONS.md          # Инструкции по DVC
├── 📄 DOCKER_INSTRUCTIONS.md       # Инструкции по Docker
└── 📄 README.md                    # Этот файл
```

## 🚀 Быстрый старт

### Требования

- Python 3.9+
- Git
- DVC (опционально, для версионирования данных)
- Docker (опционально, для контейнеризации)

### Установка

1. **Клонируйте репозиторий:**
```bash
git clone <repository-url>
cd APR
```

2. **Создайте виртуальное окружение:**
```bash
python -m venv venv

# Linux/Mac
source venv/bin/activate

# Windows
venv\Scripts\activate
```

3. **Установите зависимости:**
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

4. **Загрузите датасет:**
```bash
# Автоматическая загрузка
python src/data/download_data.py

# Или следуйте инструкциям в data/DATASET_INSTRUCTIONS.md для ручной загрузки
```

5. **Подготовьте данные:**
```bash
python src/data/make_dataset.py data/raw/UCI_Credit_Card.csv data/processed/
```

### Быстрый запуск обучения

```bash
# Обучение базовой модели
python src/models/train.py --model-type logistic_regression

# Обучение с подбором гиперпараметров
python src/models/train.py --model-type gradient_boosting --hyperparameter-tuning

# Запуск всех экспериментов
python src/models/run_experiments.py
```

### Запуск API

```bash
# Запуск FastAPI сервера
uvicorn src.api.app:app --reload

# API будет доступен по адресу http://localhost:8000
# Документация: http://localhost:8000/docs
```

### Просмотр экспериментов MLflow

```bash
mlflow ui

# Откройте http://localhost:5000 в браузере
```

## 📚 Основные компоненты

### 1️⃣ Обработка данных

**Загрузка и очистка:**
```bash
# Загрузка датасета
python src/data/download_data.py

# Подготовка данных (очистка, разделение на train/test)
python src/data/make_dataset.py data/raw/UCI_Credit_Card.csv data/processed/
```

**Валидация данных (Great Expectations):**
```bash
# Валидация данных
python src/data/validation.py data/processed/train.csv
```

### 2️⃣ Feature Engineering

Автоматическое создание признаков:
- Биннинг возраста (AGE_GROUP, IS_YOUNG, IS_SENIOR)
- Агрегированные признаки из истории платежей (PAY_MAX, PAY_MEAN, PAY_DELAY_COUNT)
- Признаки из счетов (BILL_MEAN, BILL_MAX, BILL_STD)
- Отношения признаков (PAYMENT_TO_BILL_RATIO, CREDIT_UTILIZATION)
- Тренды платежей (BILL_TREND, PAYMENT_INCREASING)

```python
from src.features.build_features import CreditFeatureEngineer

engineer = CreditFeatureEngineer()
X_with_features = engineer.fit_transform(X)
```

### 3️⃣ Обучение моделей

**Доступные модели:**
- Logistic Regression
- Random Forest
- Gradient Boosting

**Обучение с разными параметрами:**
```bash
# Базовая модель
python src/models/train.py --model-type logistic_regression

# С feature engineering
python src/models/train.py --model-type random_forest --feature-engineering

# С подбором гиперпараметров
python src/models/train.py --model-type gradient_boosting --feature-engineering --hyperparameter-tuning
```

**Запуск всех экспериментов (6 экспериментов):**
```bash
python src/models/run_experiments.py
```

### 4️⃣ MLflow Tracking

Все эксперименты автоматически логируются в MLflow:
- Параметры модели
- Метрики (ROC-AUC, F1, Precision, Recall)
- Артефакты (графики, модели)

```bash
# Запуск MLflow UI
mlflow ui

# Просмотр в браузере
open http://localhost:5000
```

### 5️⃣ DVC Pipeline

**Запуск полного пайплайна:**
```bash
# Выполнить все стадии
dvc repro

# Показать граф пайплайна
dvc dag

# Просмотр метрик
dvc metrics show
```

**Версионирование данных и моделей:**
```bash
# Добавить данные под версионный контроль
dvc add data/raw/UCI_Credit_Card.csv

# Отправить в remote storage
dvc push

# Скачать данные
dvc pull
```

См. подробнее: [DVC_INSTRUCTIONS.md](DVC_INSTRUCTIONS.md)

### 6️⃣ REST API (FastAPI)

**Запуск API:**
```bash
uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```

**Endpoints:**
- `GET /` - информация об API
- `GET /health` - health check
- `GET /model_info` - информация о модели
- `GET /metrics` - Prometheus метрики
- `POST /predict` - предсказание для одного клиента
- `POST /predict_batch` - batch предсказание

**Пример запроса:**
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "LIMIT_BAL": 20000,
    "SEX": 2,
    "EDUCATION": 2,
    "MARRIAGE": 1,
    "AGE": 24,
    "PAY_0": 2,
    "PAY_2": 2,
    "PAY_3": -1,
    "PAY_4": -1,
    "PAY_5": -2,
    "PAY_6": -2,
    "BILL_AMT1": 3913,
    "BILL_AMT2": 3102,
    "BILL_AMT3": 689,
    "BILL_AMT4": 0,
    "BILL_AMT5": 0,
    "BILL_AMT6": 0,
    "PAY_AMT1": 0,
    "PAY_AMT2": 689,
    "PAY_AMT3": 0,
    "PAY_AMT4": 0,
    "PAY_AMT5": 0,
    "PAY_AMT6": 0
  }'
```

**Интерактивная документация:**
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

### 7️⃣ Мониторинг дрифта данных (PSI + Evidently)

```bash
# Мониторинг дрифта
python src/monitoring/drift_monitor.py \
  --baseline data/processed/train.csv \
  --new-data data/processed/test.csv

# С симуляцией дрифта
python src/monitoring/drift_monitor.py \
  --baseline data/processed/train.csv \
  --new-data data/processed/test.csv \
  --simulate \
  --drift-factor 0.3
```

**Evidently AI (опционально):**
```bash
# Установить зависимости мониторинга
pip install -r requirements-monitoring.txt

# Создать отчёт Evidently
python src/monitoring/evidently_monitor.py \
  --baseline data/processed/train.csv \
  --current data/processed/test.csv \
  --output-dir reports/monitoring
```

**Интерпретация PSI:**
- PSI < 0.1: нет значительного дрифта ✓
- 0.1 ≤ PSI < 0.2: небольшой дрифт ⚠
- PSI ≥ 0.2: значительный дрифт, рекомендуется переобучение ✗

### 8️⃣ Тестирование

```bash
# Запуск всех тестов
pytest tests/ -v

# С покрытием кода
pytest tests/ --cov=src --cov-report=html

# Запуск конкретного теста
pytest tests/test_data_processing.py -v
```

## 🐳 Docker

### Сборка образа
```bash
docker build -t credit-default-api:latest .
```

### Запуск контейнера
```bash
docker run -d -p 8000:8000 --name credit-api credit-default-api:latest
```

### Проверка работы
```bash
# Проверка статуса
docker ps

# Логи
docker logs -f credit-api

# Health check
curl http://localhost:8000/health

# Остановка
docker stop credit-api

# Удаление
docker rm credit-api
```

См. подробнее: [DOCKER_INSTRUCTIONS.md](DOCKER_INSTRUCTIONS.md)

## 🧱 Infrastructure as Code (Terraform)

Terraform-конфигурации находятся в `infra/terraform/` и включают модульную
структуру (VPC, Kubernetes, Storage, Monitoring) и backend для remote state.

Быстрый старт:
```bash
cd infra/terraform
terraform init
terraform plan -var-file=envs/staging/terraform.tfvars
```

## 📈 Мониторинг и observability

- Метрики: `/metrics` (Prometheus)
- Дашборды: `monitoring/grafana/dashboards/credit-api.json`
- Конфиги Prometheus/Loki/Promtail: `monitoring/`
- Kubernetes manifests для мониторинга: `k8s/monitoring/`

## 🔁 Airflow переобучение

Airflow DAG находится в `airflow/dags/retrain_credit_default.py`.
Триггер переобучения: появление новых данных + обнаружение дрифта.

## 🔄 CI/CD (GitHub Actions)

Автоматизированный pipeline запускается при каждом push/PR:

**Этапы:**
1. **Code Quality** - flake8, black, isort
2. **Tests** - pytest с coverage
3. **Data Validation** - Great Expectations
4. **Security Scan** - pip-audit + Trivy
5. **Build** - сборка и публикация Docker образа (main)
6. **Deploy** - авторазвертывание в staging/production (main)
7. **Monitor** - post-deploy проверки и дрейф-скан

Конфигурация: [.github/workflows/ci-cd.yml](.github/workflows/ci-cd.yml)

Для авто-деплоя в Kubernetes настройте secrets:
`KUBE_CONFIG_DATA_STAGING` и `KUBE_CONFIG_DATA_PRODUCTION`
(base64-encoded kubeconfig).

## 🛠️ Технологический стек

### Machine Learning
- **Framework:** scikit-learn 1.3+
- **Models:** Logistic Regression, Random Forest, Gradient Boosting
- **Additional:** XGBoost, LightGBM, imbalanced-learn

### MLOps Tools
- **Experiment Tracking:** MLflow 2.5+
- **Data Validation:** Great Expectations 0.18+
- **Version Control:** DVC 3.0+
- **Pipeline Orchestration:** DVC pipelines

### API & Deployment
- **API Framework:** FastAPI 0.100+
- **Server:** Uvicorn
- **Containerization:** Docker
- **CI/CD:** GitHub Actions

### Data Processing
- **Core:** pandas 2.0+, NumPy 1.24+
- **Visualization:** matplotlib, seaborn, plotly

### Code Quality
- **Testing:** pytest, pytest-cov
- **Linting:** flake8, pylint
- **Formatting:** black, isort

### Development
- **Notebooks:** Jupyter, IPython
- **Environment:** Python 3.9+

## 📊 Метрики качества модели

Модель оценивается по следующим метрикам:

- **ROC-AUC** - площадь под ROC-кривой (основная метрика)
- **Precision** - точность предсказаний дефолта
- **Recall** - полнота (чувствительность)
- **F1-Score** - гармоническое среднее Precision и Recall
- **Confusion Matrix** - матрица ошибок

**Дополнительно:**
- ROC-кривая
- Precision-Recall кривая
- Feature importance
- Population Stability Index (PSI) для мониторинга дрифта

## 🎯 Примеры использования

### Python API

```python
# Загрузка и обучение модели
from src.data.make_dataset import load_data, clean_data, split_data
from src.features.build_features import CreditFeatureEngineer
from src.models.pipeline import create_model_pipeline
from src.models.metrics import evaluate_model

# Загрузка данных
X_train, X_test, y_train, y_test = load_data('data/processed/train.csv', 'data/processed/test.csv')

# Feature engineering
engineer = CreditFeatureEngineer()
X_train_fe = engineer.fit_transform(X_train)
X_test_fe = engineer.transform(X_test)

# Обучение
pipeline = create_model_pipeline('gradient_boosting')
pipeline.fit(X_train_fe, y_train)

# Оценка
metrics = evaluate_model(pipeline, X_test_fe, y_test, output_dir='reports/figures')
print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
```

### REST API

```python
import requests

# Данные клиента
client_data = {
    "LIMIT_BAL": 50000,
    "SEX": 1,
    "EDUCATION": 1,
    "MARRIAGE": 2,
    "AGE": 35,
    "PAY_0": 0,
    "PAY_2": 0,
    "PAY_3": 0,
    "PAY_4": 0,
    "PAY_5": -1,
    "PAY_6": -1,
    "BILL_AMT1": 12000,
    "BILL_AMT2": 11000,
    "BILL_AMT3": 10500,
    "BILL_AMT4": 10000,
    "BILL_AMT5": 9500,
    "BILL_AMT6": 9000,
    "PAY_AMT1": 2000,
    "PAY_AMT2": 2000,
    "PAY_AMT3": 1500,
    "PAY_AMT4": 1500,
    "PAY_AMT5": 1000,
    "PAY_AMT6": 1000
}

# Предсказание
response = requests.post("http://localhost:8000/predict", json=client_data)
result = response.json()

print(f"Prediction: {result['default_prediction']}")
print(f"Probability: {result['default_probability']:.2%}")
print(f"Risk Level: {result['risk_level']}")
```

## 📈 Workflow проекта

```mermaid
graph LR
    A[Raw Data] -->|make_dataset| B[Processed Data]
    B -->|Feature Engineering| C[Enhanced Features]
    C -->|Train Model| D[Trained Model]
    D -->|Evaluate| E[Metrics & Reports]
    D -->|Deploy| F[FastAPI Service]
    F -->|Monitor| G[Drift Detection]
    G -->|Alert| C
    
    B -.->|Validate| H[Great Expectations]
    D -.->|Track| I[MLflow]
    D -.->|Version| J[DVC]
    F -.->|Test| K[CI/CD]
```

## 🔍 Troubleshooting

### Проблема: Модуль не найден

```bash
# Убедитесь что вы в правильной директории и виртуальное окружение активировано
pip install -e .
```

### Проблема: Датасет не загружается

Следуйте инструкциям в [data/DATASET_INSTRUCTIONS.md](data/DATASET_INSTRUCTIONS.md) для ручной загрузки.

### Проблема: MLflow UI не запускается

```bash
# Убедитесь что порт 5000 свободен
mlflow ui --port 5001
```

### Проблема: Docker образ не собирается

```bash
# Убедитесь что модель существует
ls -la models/

# Пересоберите с нуля
docker build --no-cache -t credit-default-api:latest .
```

### Проблема: Тесты падают

```bash
# Установите тестовые зависимости
pip install pytest pytest-cov pytest-mock

# Запустите конкретный тест для диагностики
pytest tests/test_data_processing.py::TestDataCleaning::test_clean_data_preserves_valid_data -v
```
