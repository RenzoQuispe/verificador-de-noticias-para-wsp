# Plan de fases y cronograma

Plan de desarrollo incremental del verificador. Cada fase termina con un hito verificable
(criterios de aceptación) antes de pasar a la siguiente. Fecha de entrega y exposición:
**martes 9 de diciembre de 2026**.

## Resumen

| Fase | Contenido | Estado | Fechas |
| --- | --- | --- | --- |
| 1 | Arquitectura y entorno base | ✅ Completa | 29/11 |
| 2 | Preprocesamiento, tokenización desde cero y Gatekeeper | ✅ Completa | 29/11 |
| 3 | Modelos PyTorch y evaluación comparativa | ✅ Completa (falta XLM-R en Colab) | 30/11 |
| 4 | Verificación externa, contexto y motor de fusión | ⏳ Siguiente | 2/12 – 3/12 |
| 5 | API, trabajadores asíncronos e integración con WhatsApp | Pendiente | 4/12 – 5/12 |
| Cierre | Pruebas de punta a punta, demo, análisis de errores, informe | Pendiente | 6/12 – 8/12 |

## Fase 1: arquitectura y entorno base ✅

**Objetivo:** estructura del proyecto, configuración e infraestructura local.

Entregado:

- Arquitectura hexagonal con reglas de dependencia verificadas por pruebas
  (`tests/unitarios/test_reglas_dependencias.py`).
- Configuración con pydantic-settings (`configuracion/ajustes.py`) y validación de secretos.
- Registro de eventos en español que oculta números de teléfono (`configuracion/registro.py`).
- `docker-compose.yml`: PostgreSQL 17 + pgvector, Redis 8 (AOF, `noeviction`) y MLflow 3.18.
- Decisiones: Redis Streams en lugar de RabbitMQ; caché semántico independiente de los modelos.

Criterio de aceptación cumplido: `make infraestructura` deja los tres servicios sanos y
`make pruebas-integracion` pasa.

## Fase 2: preprocesamiento, tokenización desde cero y Gatekeeper ✅

**Objetivo:** datos limpios y reproducibles, rasgos estilométricos, tokenizadores propios y
filtro de intención.

Entregado:

- Descarga con sumas SHA-256 (`make datos`) y preparación determinista: partición 70/15/15
  estratificada y agrupada por casi duplicados; ver [datos/README.md](../datos/README.md).
- Limpieza que unifica las convenciones del train (`*NUMBER*`, titular repetido) y del test de
  FakeDeS; eliminación de 4 fugas entre el corpus 2018 y FakeDeS 2021.
- 16 rasgos estilométricos con lexicón curado a mano (`procesamiento_texto/estilometria.py`).
- Tokenizadores desde cero: BPE de 8k para la Rama A y Unigram compartido de 16k para la Rama B.
- Gatekeeper (verificable / no verificable / incierto) con supervisión distante, pesos por
  origen y validación anidada por grupos: F1 0,89 en plantillas no vistas y 0,87 en control.

Criterio de aceptación cumplido: `make datos tokenizadores gatekeeper` reproduce bit a bit los
datos procesados y registra el Gatekeeper en MLflow.

## Fase 3: modelos PyTorch y evaluación comparativa ✅

**Objetivo:** comparar, sobre el mismo test en español, la línea base, la Rama A, la Rama B y el
techo XLM-R.

Entregado:

- Línea base TF-IDF y controles de atajos (solo longitud, solo estilometría).
- Rama A: BiGRU con atención y estilometría, con selección de hiperparámetros por validación.
- Rama B: Transformer de 3 capas con preentrenamiento bilingüe propio (TLM, contrastiva, MLM),
  ajuste cero disparo con LIAR y adaptación supervisada en español.
- XLM-R aislado en `referencia_preentrenada/`, listo para Colab
  ([docs/colab_referencia_xlmr.md](colab_referencia_xlmr.md)).
- Métricas: F1 por clase y macro con IC 95 %, ROC-AUC, ECE, matriz de confusión, latencia,
  brecha de transferencia y diagnóstico de brecha de idioma frente a brecha de dominio.
- Resultados y figuras en [artefactos/evaluacion/resumen.md](../artefactos/evaluacion/resumen.md).

Criterio de aceptación cumplido: `make modelos evaluacion` genera la tabla comparativa y las
figuras; todo queda registrado en MLflow.

Pendiente: entrenar XLM-R en Colab y copiar sus predicciones a `artefactos/predicciones/`.

## Fase 4: verificación externa, contexto y motor de fusión ⏳

**Objetivo:** complementar la señal lingüística con evidencia externa y producir un veredicto
explicable.

Alcance previsto:

1. **Palabras clave y entidades:** extracción por reglas y listas de nombres (instituciones,
   personas públicas, lugares y fechas), sin modelos preentrenados.
2. **Búsqueda externa:** consultas con `ddgs` y lectura de RSS de medios y verificadores
   (OjoPúblico, Andina, RPP, AFP Factual…); extracción de texto con `trafilatura`.
3. **Consenso:** clasificar la evidencia en consenso, contradicción o ausencia de cobertura.
4. **Validación de enlaces:** lista de dominios confiables, detección de suplantación
   (*typosquatting*) y antigüedad del dominio (RDAP; si no existe, primer certificado TLS o
   primera captura del Wayback Machine). Protección contra SSRF al descargar enlaces.
5. **Caché de cadenas repetidas:** hash exacto y vector de n-gramas de caracteres en pgvector,
   con fecha, fuentes y vigencia del veredicto.
6. **Motor de decisión:** fusión de las probabilidades de los modelos y la evidencia externa,
   nivel de confianza, términos más influyentes (atención y gradiente × entrada) y fuentes.

Criterios de aceptación:

- Pruebas unitarias del motor de decisión y del validador de dominios sin red (adaptadores simulados).
- Pruebas de integración del caché contra PostgreSQL con pgvector.
- Un caso de punta a punta produce un veredicto con confianza, evidencia y explicación en español.

## Fase 5: API, trabajadores asíncronos e integración con WhatsApp

**Objetivo:** poner el sistema en funcionamiento como bot.

Alcance previsto:

1. **FastAPI:** webhook de WhatsApp Cloud API (verificación GET y recepción POST con firma
   `X-Hub-Signature-256`), límite de tamaño y endpoints de salud.
2. **Cola:** productor y consumidor de Redis Streams con grupos de consumidores, reintentos con
   `XAUTOCLAIM`, stream de fallidos e idempotencia por identificador de mensaje.
3. **Persistencia:** modelos SQLAlchemy y migraciones de Alembic; números seudonimizados con
   HMAC y retención limitada.
4. **Respuesta explicable** en español con botones `Acertó`, `Error de análisis` y
   `Falta contexto`, más una alternativa numérica (1, 2, 3).
5. **Retroalimentación:** registro de reportes para *active learning* y futuros reentrenamientos.
6. **Demo de respaldo en Gradio**, independiente de Meta y de la conexión a internet.
7. OCR opcional de capturas con Tesseract (fuera del experimento "desde cero").

Criterios de aceptación:

- Un mensaje enviado desde un número registrado recibe respuesta en el número de prueba de Meta.
- Los botones registran la retroalimentación en PostgreSQL.
- La demo de Gradio funciona sin servicios externos.

## Cierre: validación, informe y exposición

| Fecha | Tarea |
| --- | --- |
| 6/12 – 7/12 | Pruebas de punta a punta, ensayo de la demo con el número de prueba, análisis cualitativo de 20 errores (sección 4.3.3 del informe) |
| 8/12 | Informe final, actualización de la declaración de uso de IA (nivel 3) y diapositivas |
| 9/12 | Exposición y entrega |

## Tareas del equipo en paralelo

Asignación sugerida según los roles del informe del curso (I1: ingesta y datos; I2: línea base y
métricas; I3: tokenización; I4: ajuste fino y demo). El equipo puede redistribuirla.

| Tarea | Responsable sugerido | Plazo | Plantilla o guía |
| --- | --- | --- | --- |
| Entrenar XLM-R en Colab y traer las predicciones | I4 | 3/12 | [colab_referencia_xlmr.md](colab_referencia_xlmr.md) |
| Recopilar los 150 casos verificados de Perú | I1 | 3/12 | [plantillas/casos_peru.csv](plantillas/casos_peru.csv) |
| Etiquetar unos 200 mensajes reales de WhatsApp | Todo el equipo | 3/12 | [plantillas/gatekeeper_mensajes_reales.csv](plantillas/gatekeeper_mensajes_reales.csv) |
| Crear la cuenta de Meta y el número de prueba de Cloud API | Por definir | 4/12 | — |
| Análisis cualitativo de errores para el informe | I2 e I3 | 7/12 | `artefactos/predicciones/` |

Los mensajes reales y los casos de Perú contienen datos personales: se comparten por un canal
privado del equipo y nunca se suben al repositorio (ver [CONTRIBUIR.md](../CONTRIBUIR.md)).
