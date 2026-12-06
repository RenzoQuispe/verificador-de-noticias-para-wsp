.PHONY: ayuda instalar pruebas calidad requisitos simulador

ayuda:
	@echo "Comandos disponibles"
	@echo "  instalar   Instala dependencias con uv"
	@echo "  pruebas    Ejecuta las pruebas unitarias"
	@echo "  calidad    Ejecuta ruff y mypy"
	@echo "  requisitos Regenera requirements.txt desde uv.lock"
	@echo "  simulador  Levanta el simulador web tipo WhatsApp en http://127.0.0.1:8080"

instalar:
	uv sync

pruebas:
	uv run pytest -m "not integracion"

calidad:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy src

requisitos:
	uv export --no-hashes --no-dev --no-emit-project -o requirements.txt
	sed -i '1i --extra-index-url https://download.pytorch.org/whl/cpu' requirements.txt

simulador:
	uv run verificador simulador
