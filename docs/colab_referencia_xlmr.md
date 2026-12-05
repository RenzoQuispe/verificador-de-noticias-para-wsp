# Techo de referencia XLM-R en Google Colab

XLM-RoBERTa es el **único** modelo preentrenado del proyecto y se usa solo como techo de
comparación (opción C). Se entrena en Colab porque necesita GPU; las predicciones vuelven al
entorno local y se evalúan con el mismo código que las ramas desde cero.

Tiempo total: entre 20 y 30 minutos (unos 15 a 20 de entrenamiento en una GPU T4).

## 0. En la máquina local: empaquetar los datos procesados

Se suben a Colab los mismos datos procesados del entorno local, para que las particiones y los
identificadores de cada noticia coincidan exactamente. Regenerarlos en Colab con otras versiones
de pandas o scikit-learn podría producir particiones distintas.

```bash
make datos                                   # solo si aún no existen datos/procesados/
cd datos && zip -qr procesados.zip procesados && cd ..   # unos 13 MB
```

**¿No tienes el proyecto instalado?** Pide `procesados.zip` a quien ya generó los datos, por el
canal privado del equipo. No se publica en GitHub porque los datasets tienen sus propias
licencias (LIAR, por ejemplo, es de uso académico). Otra opción es regenerarlos en Colab y
comprobar las sumas (ver "Alternativa" al final).

## 1. Abrir Colab con GPU

1. Ir a <https://colab.research.google.com/> y crear un **cuaderno nuevo**.
2. **Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU T4 → Guardar.**

## 2. Celdas del cuaderno

**Celda 1: clonar e instalar** (Colab ya trae PyTorch con CUDA; se instala el proyecto sin
dependencias para no reemplazarlo).

```python
!nvidia-smi --query-gpu=name,memory.total --format=csv
!git clone -q https://github.com/RenzoQuispe/verificador-de-noticias-para-wsp.git /content/proyecto
%cd /content/proyecto
!pip install -q "transformers>=4.50" pydantic-settings pyyaml httpx pandas pyarrow openpyxl scikit-learn scipy matplotlib tokenizers joblib
!pip install -q --no-deps -e .
!verificador --help | head -3
```

**Celda 2: subir los datos procesados** (se abre un selector de archivos: elegir `procesados.zip`).

```python
from google.colab import files
files.upload()
!mkdir -p datos && unzip -qo procesados.zip -d datos && ls datos/procesados/espanol
```

**Celda 3: ajustar XLM-R en los dos modos** (unos 15 a 20 minutos).

```python
!verificador entrenar-referencia-xlmr --modos espanol cero_disparo
```

- `espanol`: ajuste con las 692 noticias de entrenamiento; umbral y parada con la validación en español.
- `cero_disparo`: ajuste con LIAR en inglés; umbral y parada con LIAR valid; ningún dato español.

**Celda 4: descargar las predicciones.**

```python
!cd artefactos/predicciones && zip -qr /content/predicciones_xlmr.zip xlmr_espanol xlmr_cero_disparo
files.download("/content/predicciones_xlmr.zip")
```

## 3. De vuelta en la máquina local

```bash
unzip -o predicciones_xlmr.zip -d artefactos/predicciones/
make evaluacion        # regenera tablas, brechas de transferencia y figuras con XLM-R incluido
```

Los resultados quedan en `artefactos/evaluacion/` (versionados en git). Las predicciones
(`artefactos/predicciones/`) no se versionan: guardar el zip por si hay que regenerar las tablas.

## Alternativa: regenerar los datos en Colab

Si no hay datos procesados locales, en lugar de la celda 2:

```python
!verificador descargar-datos && verificador preparar-datos
!python -c "import json; r=json.load(open('datos/procesados/resumen_preparacion.json')); print({k: v['sha256'][:12] for k, v in r.items() if isinstance(v, dict)})"
```

Las sumas deben coincidir con las de la versión de referencia (semilla 42):

| Archivo | Registros | SHA-256 (inicio) |
| --- | --- | --- |
| `espanol/entrenamiento.parquet` | 692 | `3414eb63a9d7` |
| `espanol/validacion.parquet` | 139 | `4f5b5c773e8e` |
| `espanol/prueba_interna.parquet` | 139 | `b8bde03e1834` |
| `espanol/prueba_fakedes.parquet` | 568 | `198433921580` |
| `liar/entrenamiento.parquet` | 8132 | `ea524b6c51b0` |
| `liar/validacion.parquet` | 1022 | `d2c2b953fc83` |
| `liar/prueba.parquet` | 1009 | `ccbfe3680793` |
| `paralelo/news_commentary.parquet` | 45489 | `74eddac7dd10` |

Si alguna difiere, las particiones no son las mismas y las métricas de XLM-R no serían
comparables con las de los demás modelos: en ese caso usar el `procesados.zip` del equipo.

## Notas

- La latencia registrada para XLM-R corresponde a la GPU de Colab; la de las ramas desde cero, a
  la CPU local. El informe debe indicarlo al comparar tiempos de inferencia.
- Si Colab no asigna una GPU (cuota agotada en la versión gratuita), esperar o usar otra cuenta:
  en CPU el ajuste tardaría horas.
- La longitud de entrada se ajusta automáticamente al máximo del modelo (512 fichas en XLM-R).
