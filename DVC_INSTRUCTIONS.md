# DVC Setup Instructions

## Инициализация DVC

DVC уже инициализирован в проекте. Если вам нужно переинициализировать:

```bash
dvc init
```

## Настройка удаленного хранилища

### Локальное хранилище (для тестирования)

```bash
# Создать локальную директорию для хранилища
mkdir -p /tmp/dvc-storage

# Настроить remote
dvc remote add -d local /tmp/dvc-storage
```

### S3 (Amazon Web Services)

```bash
# Установить зависимости
pip install dvc[s3]

# Настроить remote
dvc remote add -d s3remote s3://my-bucket/dvc-storage
dvc remote modify s3remote region us-east-1

# Настроить credentials
export AWS_ACCESS_KEY_ID="your-access-key"
export AWS_SECRET_ACCESS_KEY="your-secret-key"
```

### Google Cloud Storage

```bash
# Установить зависимости
pip install dvc[gs]

# Настроить remote
dvc remote add -d gcs gs://my-bucket/dvc-storage

# Настроить credentials
export GOOGLE_APPLICATION_CREDENTIALS="/path/to/credentials.json"
```

## Работа с DVC

### Добавление данных под контроль версий

```bash
# Добавить датасет
dvc add data/raw/UCI_Credit_Card.csv

# Закоммитить .dvc файл
git add data/raw/UCI_Credit_Card.csv.dvc data/raw/.gitignore
git commit -m "Add raw dataset to DVC"

# Отправить данные в remote storage
dvc push
```

### Запуск пайплайна

```bash
# Запустить все стадии
dvc repro

# Запустить конкретную стадию
dvc repro train
```

### Загрузка данных

```bash
# Скачать данные из remote storage
dvc pull

# Скачать конкретный файл
dvc pull data/raw/UCI_Credit_Card.csv.dvc
```

### Просмотр метрик

```bash
# Показать метрики
dvc metrics show

# Сравнить метрики между версиями
dvc metrics diff
```

### Визуализация пайплайна

```bash
# Показать DAG (Directed Acyclic Graph) пайплайна
dvc dag
```

## Структура DVC пайплайна

Наш пайплайн состоит из двух стадий:

1. **prepare**: Подготовка данных
   - Вход: `data/raw/UCI_Credit_Card.csv`
   - Выход: `data/processed/train.csv`, `data/processed/test.csv`
   - Скрипт: `src/data/make_dataset.py`

2. **train**: Обучение модели
   - Вход: обработанные данные, скрипты обучения
   - Выход: `models/logistic_regression_model.pkl`
   - Метрики: `metrics.json`
   - Скрипт: `src/models/train.py`

## Версионирование экспериментов

```bash
# После изменения кода или параметров
dvc repro

# Закоммитить изменения
git add dvc.lock metrics.json
git commit -m "Update model training with new parameters"

# Создать тег для версии
git tag -a "v1.0" -m "Model version 1.0"

# Отправить данные и код
dvc push
git push --tags
```

## Воспроизведение эксперимента

```bash
# Переключиться на нужную версию
git checkout v1.0

# Загрузить соответствующие данные и модели
dvc pull

# При необходимости переобучить
dvc repro
```

## Полезные команды

```bash
# Статус DVC
dvc status

# Информация о файле
dvc list . data/processed/

# Проверка пайплайна
dvc dag

# Удаление кеша
dvc gc

# Импорт данных из URL
dvc import-url https://example.com/data.csv data/external/data.csv
```

## Troubleshooting

### Проблема: "file already tracked by Git"
```bash
git rm --cached <file>
git commit -m "Remove file from Git"
dvc add <file>
```

### Проблема: "corrupted cache"
```bash
dvc cache clear
dvc pull
```

### Проблема: конфликты при слиянии .dvc файлов
```bash
# Принять вашу версию
git checkout --ours file.dvc
git add file.dvc

# Или принять их версию
git checkout --theirs file.dvc
git add file.dvc
```

## Дополнительная информация

- Документация: https://dvc.org/doc
- Примеры: https://dvc.org/doc/use-cases
- Best practices: https://dvc.org/doc/user-guide/best-practices
