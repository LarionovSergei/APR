# Credit Default Prediction - PD Model Pipeline

Автоматизированный ML-пайплайн для предсказания вероятности дефолта клиента (PD-модель).

## Описание проекта

Проект реализует сквозной (end-to-end) автоматизированный пайплайн разработки, тестирования, развёртывания и мониторинга модели машинного обучения для предсказания вероятности дефолта клиента в финансовой сфере.

**Датасет:** Default of Credit Card Clients Dataset (UCI Machine Learning Repository)

## Структура проекта

```
.
├── data/
│   ├── raw/              # Исходные данные
│   ├── interim/          # Промежуточные данные
│   └── processed/        # Обработанные данные для обучения
├── models/               # Обученные модели (версионируются DVC)
├── notebooks/            # Jupyter notebooks для EDA и экспериментов
├── reports/              # Отчёты и визуализации
│   └── figures/          # Графики
├── src/
│   ├── data/            # Скрипты загрузки и обработки данных
│   ├── features/        # Feature engineering
│   ├── models/          # Обучение и предсказание
│   └── api/             # FastAPI приложение
├── tests/               # Unit-тесты
├── .github/
│   └── workflows/       # GitHub Actions CI/CD
├── requirements.txt     # Зависимости Python
├── setup.py            # Установка пакета
├── pyproject.toml      # Конфигурация инструментов
├── dvc.yaml            # DVC pipeline
└── Dockerfile          # Docker контейнер

```

## Установка

### Требования
- Python 3.9+
- Git
- DVC
- Docker (опционально)

### Шаги установки

1. Клонируйте репозиторий:
```bash
git clone <repository-url>
cd APR
```

2. Создайте виртуальное окружение:
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# или
venv\Scripts\activate  # Windows
```

3. Установите зависимости:
```bash
pip install -r requirements.txt
```

4. Инициализируйте DVC:
```bash
dvc init
```

## Использование

### 1. Загрузка и подготовка данных
```bash
python src/data/make_dataset.py
```

### 2. Запуск DVC пайплайна
```bash
dvc repro
```

### 3. Обучение модели с MLflow
```bash
python src/models/train.py
```

### 4. Просмотр экспериментов в MLflow
```bash
mlflow ui
```

### 5. Запуск API
```bash
uvicorn src.api.app:app --reload
```

API будет доступен по адресу: http://localhost:8000

### 6. Тестирование
```bash
pytest tests/
```

## Docker

### Сборка образа
```bash
docker build -t credit-default-api .
```

### Запуск контейнера
```bash
docker run -p 8000:8000 credit-default-api
```

## CI/CD

Проект использует GitHub Actions для автоматического:
- Запуска тестов
- Проверки качества кода (flake8, black)
- Валидации данных (Great Expectations)

## Мониторинг

Скрипт мониторинга дрифта данных:
```bash
python src/monitoring/drift_monitor.py
```

## Технологический стек

- **ML Framework:** scikit-learn, XGBoost, LightGBM
- **Experiment Tracking:** MLflow
- **Data Validation:** Great Expectations
- **Version Control:** Git, DVC
- **API:** FastAPI
- **Testing:** pytest
- **CI/CD:** GitHub Actions
- **Containerization:** Docker

## Метрики качества

Модель оценивается по следующим метрикам:
- ROC-AUC
- Precision
- Recall
- F1-Score

## Авторы

[Ваше имя]

## Лицензия

MIT License
