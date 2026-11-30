# Techo de referencia XLM-R en Google Colab

XLM-RoBERTa es el **único** modelo preentrenado del proyecto y se usa solo como techo de
comparación (opción C). Se entrena en Colab porque necesita GPU; las predicciones vuelven al
entorno local y se evalúan con el mismo código que las ramas desde cero.

## 1. Preparar el entorno (Colab con GPU T4)

`Entorno de ejecución → Cambiar tipo de entorno de ejecución → T4 GPU`.

```python
# Clonar el repositorio del equipo (si es privado, usar un token de acceso personal de GitHub).
!git clone <url-del-repositorio> /content/proyecto
%cd /content/proyecto

# Colab ya trae PyTorch con CUDA: se instala el proyecto sin dependencias para no reemplazarlo.
!pip install -q "transformers>=4.50" pydantic-settings pyyaml httpx pandas pyarrow openpyxl scikit-learn scipy matplotlib tokenizers joblib
!pip install -q --no-deps -e .
```

## 2. Reproducir exactamente los mismos datos

La preparación es determinista con la semilla 42, así que Colab genera las mismas particiones
que el entorno local. Comparar las sumas SHA-256 confirma que los identificadores coinciden.

```python
!verificador descargar-datos
!verificador preparar-datos
!python -c "import json; r=json.load(open('datos/procesados/resumen_preparacion.json')); print({k: v['sha256'][:12] for k, v in r.items() if isinstance(v, dict)})"
```

Las sumas deben coincidir con las de `datos/procesados/resumen_preparacion.json` local.

## 3. Ajustar XLM-R en ambos modos (unos 15 a 25 minutos en total)

```python
!verificador entrenar-referencia-xlmr --modos espanol cero_disparo
```

- `espanol`: ajuste con las 692 noticias de entrenamiento; umbral y parada con la validación en español.
- `cero_disparo`: ajuste con LIAR en inglés; umbral y parada con LIAR valid; sin datos españoles.

## 4. Traer las predicciones al entorno local

```python
!cd artefactos/predicciones && zip -qr /content/predicciones_xlmr.zip xlmr_espanol xlmr_cero_disparo
from google.colab import files
files.download("/content/predicciones_xlmr.zip")
```

En el entorno local:

```bash
unzip predicciones_xlmr.zip -d artefactos/predicciones/
uv run verificador evaluar-comparacion
```

La latencia registrada para XLM-R corresponde a la GPU de Colab; la de las ramas desde cero, a la
CPU local. El informe debe indicarlo al comparar tiempos de inferencia.
