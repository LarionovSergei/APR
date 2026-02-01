# Airflow DAG

The DAG lives in `airflow/dags/retrain_credit_default.py` and implements:

- Trigger by new data file (`data/processed/new_data.csv`)
- Drift monitoring with PSI
- Conditional retraining
- Basic model test step

## Usage

1. Copy the DAG to your Airflow instance (or mount the `airflow/dags` directory).
2. Ensure project dependencies are available in the Airflow environment.
3. Place a new data file at `data/processed/new_data.csv` to trigger retraining.

If you use a different data path, update `NEW_DATA_PATH` in the DAG.
