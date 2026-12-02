# Verificador de noticias para WhatsApp

Proyecto final del curso **CC421 Inteligencia Artificial** (UNI, semestre 2026-I). Bot
experimental, con fines formativos y de investigación aplicada, que detecta y verifica noticias
falsas recibidas por WhatsApp.

El núcleo es un experimento comparativo (diseño híbrido, "opción C"):

| Modelo | Entrenamiento | Papel |
| --- | --- | --- |
| TF-IDF + regresión logística | Desde cero, español | Línea base clásica |
| **Rama A:** BiGRU + atención + estilometría | Desde cero, solo español | Especialista con pocos datos |
| **Rama B:** Transformer Encoder compacto | Desde cero, inglés (LIAR) con alineación bilingüe | Transferencia translingüe sin preentrenamiento |
| XLM-RoBERTa con ajuste fino | Pesos preentrenados | Techo de referencia, aislado en su propio paquete |

Las ramas A y B, sus tokenizadores y el Gatekeeper se entrenan **sin pesos preentrenados**. Una
prueba automática (`tests/unitarios/test_reglas_dependencias.py`) impide que cualquier módulo
fuera de `referencia_preentrenada/` cargue pesos externos.

Documentación:

- [docs/plan_fases.md](docs/plan_fases.md): fases de desarrollo, estado, cronograma hasta el 9/12 y tareas del equipo.
- [docs/arquitectura.md](docs/arquitectura.md): capas, flujo de un mensaje, decisiones y protocolo de evaluación.
- [datos/README.md](datos/README.md): fuentes, licencias y decisiones de preparación de datos.
- [docs/colab_referencia_xlmr.md](docs/colab_referencia_xlmr.md): entrenamiento de XLM-R en Colab.
- [docs/whatsapp_cloud_api.md](docs/whatsapp_cloud_api.md): conectar el bot con WhatsApp (Meta, túnel HTTPS, webhook).
- [CONTRIBUIR.md](CONTRIBUIR.md): flujo de trabajo con git y convenciones del equipo.

## Resultados actuales (Fase 3)

F1 macro con intervalo de confianza del 95 % por bootstrap. Detalle completo, figuras y
diagnóstico en [artefactos/evaluacion/resumen.md](artefactos/evaluacion/resumen.md).

| Modelo | Prueba interna | FakeDeS 2021 (fuera de dominio) | Latencia CPU |
| --- | --- | --- | --- |
| TF-IDF + regresión logística | **0,878** [0,83 – 0,93] | **0,704** [0,66 – 0,74] | 6 ms |
| Rama A | 0,777 | 0,629 | 80 ms |
| Rama B, adaptación en español | 0,659 | 0,545 | 15 ms |
| Rama B, cero disparo (inglés → español) | 0,468 | 0,391 | 15 ms |
| Control: solo longitud del texto | 0,589 | 0,645 | 3 ms |
| XLM-R (ajuste en español y cero disparo) | pendiente (Colab) | pendiente (Colab) | — |

Hallazgos principales:

1. Con unas 700 noticias de entrenamiento, el modelo lineal supera a las redes desde cero.
2. En FakeDeS la longitud del texto por sí sola alcanza un F1 de 0,645: hay atajos en el corpus.
3. La Rama B alinea los idiomas (recupera la traducción correcta en el 76 % de los pares
   reservados), pero lo aprendido en LIAR no transfiere a noticias en español (AUC 0,52): la
   brecha es de dominio, no de idioma. Comando: `uv run verificador diagnosticar-transferencia`.

## Requisitos

- Python 3.12 y [uv](https://docs.astral.sh/uv/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`).
- Docker con Docker Compose v2.
- En WSL2: al menos 6 GB de RAM asignados.
- Opcional, para OCR de capturas: `sudo apt install tesseract-ocr tesseract-ocr-spa`.

## Primeros pasos

```bash
git clone https://github.com/RenzoQuispe/verificador-de-noticias-para-wsp.git
cd verificador-de-noticias-para-wsp

cp .env.example .env          # reemplace TODOS los valores "cambiar_..." (ver abajo)
make instalar                 # uv sync: crea .venv e instala dependencias (PyTorch solo CPU)
make infraestructura          # PostgreSQL + pgvector, Redis y MLflow, esperando a que estén sanos
make migraciones              # crea las tablas (caché de cadenas repetidas) con Alembic
make pruebas                  # comprueba que todo funciona (menos de un minuto)
```

Para generar secretos aleatorios en `.env`:

```bash
python3 -c "import secrets; print(secrets.token_urlsafe(32))"
```

`REDIS_CONTRASENA` y `VERIFICADOR_REDIS__CONTRASENA` deben tener el mismo valor, igual que el
puerto de cada servicio en las secciones de infraestructura y de aplicación.

Servicios locales (todos publicados solo en `127.0.0.1`):

| Servicio | Dirección | Uso |
| --- | --- | --- |
| PostgreSQL 17 + pgvector | `localhost:5432` | historial, caché de cadenas repetidas, *active learning* |
| Redis 8 | `localhost:6379` | cola de mensajes (Redis Streams), idempotencia, límites de frecuencia |
| MLflow 3.18 | <http://localhost:5000> | registro de experimentos, métricas y artefactos |

## Reproducir los experimentos

Todo el pipeline es determinista con la semilla 42 (`VERIFICADOR_APRENDIZAJE__SEMILLA_GLOBAL`).

| Paso | Comando | Tiempo aproximado (CPU) |
| --- | --- | --- |
| Descargar y preparar datos | `make datos` | 1 min |
| Tokenizadores desde cero | `make tokenizadores` | 30 s |
| Gatekeeper | `make gatekeeper` | 1 min |
| Líneas base, Rama A y Rama B | `make modelos` | 1 h 30 min |
| Tablas, figuras y diagnóstico | `make evaluacion` | 1 min |
| Todo en orden | `make pipeline` | 1 h 35 min |

Comandos individuales disponibles con `uv run verificador --help`. Cada entrenamiento admite
`--sin-mlflow` para ejecutarse sin los servicios de Docker.

El techo XLM-R requiere GPU: siga [docs/colab_referencia_xlmr.md](docs/colab_referencia_xlmr.md),
copie las predicciones en `artefactos/predicciones/` y ejecute `make evaluacion`.

## Verificar un mensaje

Requiere los modelos entrenados (`make modelos`) y, para el caché, `make migraciones`.

```bash
uv run verificador verificar "URGENTE: el MINSA confirma toque de queda en Lima. ¡Compártelo!"
uv run verificador verificar --sin-red "texto"     # solo modelos y caché, sin internet
uv run verificador verificar --json "texto"        # resultado completo en JSON
```

La salida incluye el veredicto (probablemente falsa, probablemente verdadera o no concluyente),
el nivel de confianza, la evidencia encontrada con la postura de cada fuente, las alertas de los
enlaces, los términos que más influyeron y si la respuesta viene del caché de cadenas repetidas.

## Bot de WhatsApp y demo web

```text
WhatsApp ─► Meta ─► túnel HTTPS ─► API (webhook firmado) ─► Redis Streams ─► trabajador
                                                                              │
     respuesta + botones (Acertó / Error de análisis / Falta contexto) ◄──────┘
```

```bash
uv run verificador api           # webhook en 127.0.0.1:8000 (valida la firma de Meta)
uv run verificador trabajador    # Gatekeeper, verificación, respuesta y retroalimentación
make bot                         # lo mismo en Docker (perfil "aplicacion")
make demo                        # demo web en Gradio, sin depender de Meta
uv run verificador exportar-aprendizaje-activo   # casos marcados como error para reetiquetar
```

La configuración paso a paso de Meta, el número de prueba y el túnel está en
[docs/whatsapp_cloud_api.md](docs/whatsapp_cloud_api.md).

## Qué se versiona y qué no

| Contenido | En git | Cómo obtenerlo |
| --- | --- | --- |
| Código, pruebas, configuración, documentación | Sí | — |
| `uv.lock` y `requirements.txt` | Sí | `make requisitos` regenera el segundo |
| `artefactos/evaluacion/` (tablas y figuras) | Sí | `make evaluacion` |
| `datos/` | No | `make datos` |
| Modelos y tokenizadores (`artefactos/`) | No | `make tokenizadores gatekeeper modelos` |
| `.env` | **Nunca** | copiar `.env.example` |
| Mensajes reales de WhatsApp y casos de Perú | **Nunca** (datos personales) | se comparten por un canal privado del equipo |

## Calidad

```bash
make calidad               # ruff (estilo y formato) y mypy en modo estricto
make pruebas               # pruebas unitarias, sin Docker
make pruebas-integracion   # pruebas de humo contra PostgreSQL, Redis y MLflow
```

## Estado del proyecto

Detalle de cada fase, criterios de aceptación y cronograma en [docs/plan_fases.md](docs/plan_fases.md).

- [x] Fase 1: arquitectura y entorno base.
- [x] Fase 2: preprocesamiento, estilometría, tokenizadores desde cero y Gatekeeper.
- [x] Fase 3: Rama A, Rama B y evaluación comparativa con MLflow.
- [x] Fase 4: verificación externa, caché semántico y motor de fusión.
- [x] Fase 5: API, trabajadores asíncronos e integración con WhatsApp Cloud API.

Pendientes del equipo (fecha de entrega y exposición: 9 de diciembre de 2026):

- [ ] Entrenar XLM-R en Colab y traer sus predicciones.
- [ ] Unos 200 mensajes reales de WhatsApp etiquetados para evaluar el Gatekeeper
      (plantilla en `docs/plantillas/gatekeeper_mensajes_reales.csv`).
- [ ] Los 150 casos verificados de Perú (plantilla en `docs/plantillas/casos_peru.csv`).
- [ ] Cuenta de desarrollador de Meta y número de prueba de WhatsApp Cloud API
      (guía en `docs/whatsapp_cloud_api.md`).
