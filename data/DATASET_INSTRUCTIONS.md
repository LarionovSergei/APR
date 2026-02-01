# Инструкция по загрузке датасета

## Автоматическая загрузка

Запустите скрипт:
```bash
python src/data/download_data.py
```

## Ручная загрузка

Если автоматическая загрузка не работает, выполните следующие шаги:

1. Перейдите на страницу датасета:
   https://archive.ics.uci.edu/ml/datasets/default+of+credit+card+clients

2. Скачайте файл: **default of credit card clients.xls**

3. Переименуйте файл в `UCI_Credit_Card.xls`

4. Поместите файл в папку: `data/raw/UCI_Credit_Card.xls`

5. Запустите конвертацию в CSV:
```python
import pandas as pd

# Загрузка Excel файла (header в строке 1)
df = pd.read_excel('data/raw/UCI_Credit_Card.xls', header=1)

# Сохранение в CSV
df.to_csv('data/raw/UCI_Credit_Card.csv', index=False)

print(f"Dataset saved! Shape: {df.shape}")
```

## Альтернативный источник

Датасет также доступен на Kaggle:
https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset

## Описание датасета

**Название:** Default of Credit Card Clients Dataset

**Источник:** UCI Machine Learning Repository

**Размер:** 30,000 записей, 24 признака

**Целевая переменная:** `default.payment.next.month` (1 = дефолт, 0 = нет дефолта)

**Признаки:**
- LIMIT_BAL: Кредитный лимит
- SEX: Пол (1=мужской, 2=женский)
- EDUCATION: Образование (1=graduate school, 2=university, 3=high school, 4=others)
- MARRIAGE: Семейное положение (1=married, 2=single, 3=others)
- AGE: Возраст
- PAY_0 to PAY_6: История платежей за последние 6 месяцев
- BILL_AMT1 to BILL_AMT6: Суммы счетов за последние 6 месяцев
- PAY_AMT1 to PAY_AMT6: Суммы платежей за последние 6 месяцев
