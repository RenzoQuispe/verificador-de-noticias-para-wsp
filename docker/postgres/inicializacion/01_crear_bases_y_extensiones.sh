#!/usr/bin/env bash
# Se ejecuta una sola vez, cuando el volumen de datos de PostgreSQL está vacío.
# Crea roles sin privilegios de superusuario para la aplicación y para MLflow, y habilita
# las extensiones con el superusuario, de modo que la aplicación no necesite permisos elevados.
set -euo pipefail

# Los valores se leen con \getenv dentro de psql (PostgreSQL 15+) en lugar de pasarse con -v, para
# que las contraseñas no aparezcan en la línea de comandos. Las formas :"variable" y :'variable'
# citan identificadores y literales, lo que evita inyección SQL desde las variables de entorno.
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname postgres <<'SQL'
\getenv aplicacion_bd APLICACION_BD_NOMBRE
\getenv aplicacion_usuario APLICACION_BD_USUARIO
\getenv aplicacion_contrasena APLICACION_BD_CONTRASENA
\getenv mlflow_bd MLFLOW_BD_NOMBRE
\getenv mlflow_usuario MLFLOW_BD_USUARIO
\getenv mlflow_contrasena MLFLOW_BD_CONTRASENA

CREATE ROLE :"aplicacion_usuario" WITH LOGIN PASSWORD :'aplicacion_contrasena';
CREATE DATABASE :"aplicacion_bd" OWNER :"aplicacion_usuario" ENCODING 'UTF8' TEMPLATE template0;

CREATE ROLE :"mlflow_usuario" WITH LOGIN PASSWORD :'mlflow_contrasena';
CREATE DATABASE :"mlflow_bd" OWNER :"mlflow_usuario" ENCODING 'UTF8' TEMPLATE template0;

\connect :"aplicacion_bd"
-- vector: búsqueda por similitud (caché de cadenas repetidas); pg_trgm: coincidencia aproximada de texto.
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
GRANT ALL ON SCHEMA public TO :"aplicacion_usuario";
SQL

echo "Inicialización completada: bases '$APLICACION_BD_NOMBRE' y '$MLFLOW_BD_NOMBRE' creadas con extensiones vector y pg_trgm."
