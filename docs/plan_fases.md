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
| 4 | Verificación externa, contexto y motor de fusión | ✅ Completa | 2/12 |
| 5 | API, trabajadores asíncronos e integración con WhatsApp | ✅ Completa | 2/12 |
| Cierre | Conexión con Meta, ensayo de la demo, análisis de errores, informe | ⏳ Siguiente | 3/12 – 8/12 |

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

## Fase 4: verificación externa, contexto y motor de fusión ✅

**Objetivo:** complementar la señal lingüística con evidencia externa y producir un veredicto
explicable. Comando: `uv run verificador verificar "texto"` (`--sin-red`, `--sin-cache`, `--json`).

Entregado:

1. **Entidades y palabras clave** por reglas y listas curadas (`procesamiento_texto/extraccion_entidades.py`,
   `recursos/entidades_es.yaml`): instituciones, lugares, nombres propios, fechas, cifras y enlaces;
   excluye palabras gancho, verbos de reporte y días para formar consultas útiles.
2. **Búsqueda externa:** noticias y web con `ddgs`, 13 RSS de medios y verificadores comprobados el
   2/12, extracción con `trafilatura`.
3. **Consenso** (`dominio/servicios/consenso.py`): relevancia por palabras distintivas y raíces
   aproximadas, postura por marcadores de desmentido (con negación) y una evidencia por dominio.
4. **Enlaces** (`dominio/servicios/validacion_enlaces.py`): catálogo de fuentes, suplantación de
   dominios, sitios satíricos derivados del corpus, acortadores, IP, punycode y antigüedad del
   dominio (RDAP; si no existe, primera captura del Wayback Machine).
5. **Caché de cadenas repetidas** en pgvector (migración `0001`): huella exacta y vector de
   n-gramas confirmado por contención de palabras; solo reutiliza si coinciden la versión del
   verificador y los dominios enlazados. Dimensión y umbrales elegidos con un experimento sobre
   1 400 noticias perturbadas (top-1 = 100 %, recuperación 99,3 %).
6. **Motor de decisión** (`dominio/servicios/motor_decision.py`): fusión en espacio logit con
   reglas documentadas; cada modelo pesa (ROC-AUC de validación − 0,5), por lo que la Rama B cero
   disparo casi no influye. Nivel de confianza, razones y términos influyentes (contribuciones
   exactas de TF-IDF y atención de la Rama A).
7. **Seguridad:** cliente HTTP contra SSRF que fija la conexión a la IP validada (cierra el DNS
   rebinding) conservando Host y SNI, límite de tamaño, redirecciones validadas y entrada truncada
   a 10 000 caracteres.

Criterios de aceptación cumplidos:

- 58 pruebas nuevas sin red (adaptadores simulados) y prueba de integración del caché contra
  PostgreSQL con pgvector.
- Casos de punta a punta con búsqueda real: un titular verdadero del día se corrige de 66 % a 10 %
  de falsedad con el respaldo de Andina, El Peruano y Gestión; un bulo con enlace que imita a
  El Comercio sube a 96 %; una cadena inventada sin cobertura queda en 90 %.

Limitaciones conocidas:

- La búsqueda web de DuckDuckGo responde HTTP 202 (bloqueo antiautomatización) tras varias
  consultas seguidas; la búsqueda de noticias sigue funcionando y el análisis continúa sin ella.
- La República, OjoPúblico, AFP Factual y EFE no ofrecen RSS accesible; Newtral rechaza agentes
  identificados y se respeta.
- La suplantación de nombres muy cortos (rpp, bbc) solo se detecta por igualdad o prefijo, para no
  generar falsas alarmas.
- Los pesos de la fusión son reglas justificadas, no aprendidas: no hay datos etiquetados con
  evidencia web. Calibrarlos con los mensajes reales del equipo es trabajo futuro.

## Fase 5: API, trabajadores asíncronos e integración con WhatsApp ✅

**Objetivo:** poner el sistema en funcionamiento como bot.

Entregado:

1. **API FastAPI** (`puntos_entrada/api/aplicacion.py`): verificación del webhook (GET con token),
   recepción con firma `X-Hub-Signature-256` sobre el cuerpo crudo y comparación en tiempo
   constante, cuerpo leído por fragmentos con límite de tamaño, sondas `/salud` y `/salud/listo`.
2. **Cola Redis Streams** (`infraestructura/cola/`): publicación atómica con un script Lua
   (idempotencia, teléfono con caducidad y encolado en una sola operación), grupos de
   consumidores, reclamo de pendientes con `XAUTOCLAIM`, stream de fallidos sin teléfono y recorte
   solo de entradas ya confirmadas.
3. **Trabajador** (`puntos_entrada/trabajadores/trabajador.py`): Gatekeeper, verificación,
   respuesta explicable en español, botones `Acertó` / `Error de análisis` / `Falta contexto` con
   el identificador del análisis, alternativa numérica 1/2/3, límite de solicitudes por usuario,
   OCR opcional de capturas con Tesseract y retención aplicada una vez al día.
4. **Persistencia** (migración `0002`): análisis y retroalimentación con restricciones únicas
   por mensaje, de modo que las entregas repetidas no duplican análisis, respuestas ni votos.
   El teléfono nunca se guarda: solo un seudónimo HMAC.
5. **Aprendizaje activo:** `verificador exportar-aprendizaje-activo` genera el CSV de casos
   marcados por los usuarios para reetiquetar y reentrenar.
6. **Demo web en Gradio** (`verificador demo`), con la misma lógica que el bot.
7. **Docker:** imagen de la aplicación (2,8 GB, casi todo PyTorch) con Tesseract, y servicios
   `migraciones`, `api` y `trabajador` en el perfil `aplicacion` de `docker-compose.yml`.

Criterios de aceptación:

- ✅ 205 pruebas (unitarias e integración con Redis y PostgreSQL reales).
- ✅ Prueba de punta a punta local con una API Graph simulada: webhook firmado, encolado único
  ante reintentos de Meta, respuesta con análisis y botones, retroalimentación guardada y ningún
  teléfono en PostgreSQL ni en Redis al terminar.
- ✅ La demo de Gradio funciona sin servicios externos (`--sin-red --sin-cache`).
- ⏳ Respuesta real en WhatsApp: requiere la cuenta de Meta del equipo
  ([guía](whatsapp_cloud_api.md)).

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
