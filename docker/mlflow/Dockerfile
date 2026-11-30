# La imagen oficial de MLflow no incluye el controlador de PostgreSQL necesario para el backend store.
FROM ghcr.io/mlflow/mlflow:v3.18.0

RUN python -m pip install --no-cache-dir "psycopg2-binary==2.9.*"

EXPOSE 5000
