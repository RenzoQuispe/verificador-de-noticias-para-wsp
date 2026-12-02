# Atajos de desarrollo. Ejecute "make ayuda" para ver los objetivos disponibles.
.PHONY: ayuda instalar infraestructura migraciones detener pruebas pruebas-integracion calidad requisitos \
	datos tokenizadores gatekeeper modelos evaluacion pipeline bot detener-bot demo

ayuda:
	@echo "Entorno"
	@echo "  instalar             Instala dependencias con uv"
	@echo "  infraestructura      Levanta PostgreSQL, Redis y MLflow"
	@echo "  migraciones          Aplica las migraciones de la base de datos (Alembic)"
	@echo "  detener              Detiene los servicios sin borrar volúmenes"
	@echo "Calidad"
	@echo "  pruebas              Ejecuta las pruebas unitarias"
	@echo "  pruebas-integracion  Ejecuta las pruebas contra los servicios de Docker"
	@echo "  calidad              Ejecuta ruff y mypy"
	@echo "  requisitos           Regenera requirements.txt desde uv.lock"
	@echo "Pipeline experimental (requiere 'make infraestructura' para registrar en MLflow)"
	@echo "  datos                Descarga y prepara los datasets (1 min)"
	@echo "  tokenizadores        Entrena los tokenizadores desde cero (30 s)"
	@echo "  gatekeeper           Entrena y evalúa el Gatekeeper (1 min)"
	@echo "  modelos              Líneas base, Rama A y Rama B (alrededor de 1 h 30 min en CPU)"
	@echo "  evaluacion           Tablas, figuras y diagnóstico de transferencia"
	@echo "  pipeline             Todo lo anterior, en orden"
	@echo "Bot (Fase 5)"
	@echo "  bot                  API y trabajador en Docker (requiere credenciales de Meta en .env)"
	@echo "  detener-bot          Detiene la API y el trabajador"
	@echo "  demo                 Demo web en Gradio en http://127.0.0.1:7860"

instalar:
	uv sync

infraestructura:
	docker compose up -d --build --wait

migraciones:
	uv run alembic upgrade head

detener:
	docker compose stop

pruebas:
	uv run pytest -m "not integracion"

pruebas-integracion:
	uv run pytest -m integracion

calidad:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy src

# El índice CPU de PyTorch se antepone para que "pip install -r requirements.txt" encuentre torch+cpu.
requisitos:
	uv export --no-hashes --no-dev --no-emit-project -o requirements.txt
	sed -i '1i --extra-index-url https://download.pytorch.org/whl/cpu' requirements.txt

datos:
	uv run verificador descargar-datos
	uv run verificador preparar-datos

tokenizadores:
	uv run verificador entrenar-tokenizadores

gatekeeper:
	uv run verificador entrenar-gatekeeper

modelos:
	uv run verificador entrenar-lineas-base
	uv run verificador entrenar-rama-a
	uv run verificador preentrenar-rama-b
	uv run verificador entrenar-rama-b

evaluacion:
	uv run verificador evaluar-comparacion
	uv run verificador diagnosticar-transferencia

pipeline: datos tokenizadores gatekeeper modelos evaluacion

bot:
	docker compose --profile aplicacion up -d --build

detener-bot:
	docker compose --profile aplicacion stop api trabajador

demo:
	uv sync --extra demo
	uv run verificador demo
