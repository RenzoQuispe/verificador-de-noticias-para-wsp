# Arquitectura del verificador de noticias

## Estructura de directorios

```text
proyecto-final-ia-20262/
├── pyproject.toml, uv.lock, requirements.txt   dependencias (uv.lock es la fuente exacta)
├── Makefile                                    atajos: entorno, calidad y pipeline experimental
├── docker-compose.yml                          PostgreSQL + pgvector, Redis, MLflow
├── alembic.ini, migraciones/                   migraciones de la base de datos (tabla del caché)
├── docker/
│   ├── mlflow/Dockerfile                       imagen oficial de MLflow con psycopg2
│   ├── postgres/inicializacion/                roles, bases y extensiones (vector, pg_trgm)
│   └── redis/redis.conf                        AOF y política noeviction
├── datos/                                      crudos, procesados y etiquetado (fuera de git)
├── artefactos/                                 tokenizadores, modelos y predicciones (fuera de git)
│   └── evaluacion/                             tablas y figuras comparativas (versionadas)
├── docs/                                       arquitectura, guía de Colab y plantillas CSV
├── src/verificador_noticias/
│   ├── configuracion/                          ajustes (pydantic-settings) y registro de eventos
│   ├── dominio/
│   │   ├── entidades/                          mensaje, veredicto, evidencia, retroalimentación
│   │   ├── puertos/                            interfaces Protocol (p. ej. registro de experimentos)
│   │   └── servicios/                          motor de decisión, consenso, typosquatting
│   ├── aplicacion/casos_uso/                   orquestación: procesar mensaje, retroalimentación
│   ├── procesamiento_texto/                    limpieza, estilometría, uso de tokenizadores
│   │   └── recursos/                           lexicón estilométrico curado a mano
│   ├── modelos/                                Gatekeeper, línea base, Rama A, Rama B
│   ├── entrenamiento/
│   │   ├── datos/                              descarga, carga, deduplicación y partición
│   │   ├── evaluacion/                         métricas, comparación, latencia, informe, diagnóstico
│   │   ├── recursos/                           plantillas y mensajes de control del Gatekeeper
│   │   └── *.py                                tokenizadores, bucle de entrenamiento, ramas
│   ├── inferencia/                             predictores que cargan artefactos versionados
│   ├── referencia_preentrenada/                XLM-R: único paquete con pesos externos
│   ├── infraestructura/
│   │   ├── whatsapp/                           WhatsApp Cloud API (y Evolution API opcional)
│   │   ├── cola/                               Redis Streams
│   │   ├── persistencia/                       SQLAlchemy asíncrono, repositorio del caché pgvector
│   │   ├── busqueda_web/                       ddgs, RSS, trafilatura, antigüedad, catálogo de fuentes
│   │   ├── seguridad/                          cliente HTTP contra SSRF (IP fijada, Host y SNI)
│   │   ├── ocr/                                Tesseract
│   │   └── seguimiento/                        adaptador de MLflow
│   └── puntos_entrada/                         cli ("verificador"), ensamblaje, api, trabajadores
└── tests/
    ├── unitarios/                              sin servicios externos
    └── integracion/                            contra docker compose (marcador "integracion")
```

## Responsabilidad de cada capa

| Capa | Responsabilidad | Puede depender de |
| --- | --- | --- |
| `dominio` | Reglas del negocio y contratos (puertos). Código puro y determinista. | Biblioteca estándar, Pydantic |
| `aplicacion` | Casos de uso que coordinan el dominio a través de los puertos. | `dominio` |
| `procesamiento_texto` | Transformaciones de texto idénticas en entrenamiento e inferencia. | numpy, tokenizers |
| `modelos` | Definición de arquitecturas, sin lógica de entrenamiento. | torch, `procesamiento_texto` |
| `entrenamiento` | Experimentos fuera de línea y métricas comparativas. | `modelos`, `procesamiento_texto`, MLflow |
| `inferencia` | Predicción en producción a partir de artefactos versionados. | `modelos`, `procesamiento_texto` |
| `referencia_preentrenada` | XLM-RoBERTa con ajuste fino, solo como techo de comparación. | transformers |
| `infraestructura` | Adaptadores concretos que implementan los puertos. | `dominio`, bibliotecas externas |
| `puntos_entrada` | Raíz de composición: instancia adaptadores e inyecta dependencias. | Todas |

La prueba `tests/unitarios/test_reglas_dependencias.py` falla si `dominio`, `aplicacion` o
`inferencia` importan módulos prohibidos, si algún paquete distinto de `referencia_preentrenada`
importa `transformers` o llama `from_pretrained`, o si una rama desde cero depende del modelo de
referencia. Así la restricción "desde cero" se verifica en cada ejecución.

## Flujo de un mensaje

1. El webhook recibe el JSON del proveedor, valida firma y tamaño, descarta duplicados por
   identificador de mensaje (clave con TTL en Redis) y publica el mensaje en el stream
   `mensajes_entrantes`. Responde al proveedor de inmediato.
2. Un trabajador lo consume del grupo `trabajadores_analisis`: OCR si es imagen, Gatekeeper,
   consulta al caché de cadenas repetidas, Rama A, Rama B, verificación externa y motor de decisión.
3. El resultado se persiste en PostgreSQL y solo entonces se confirma con `XACK`; la entrega es
   "al menos una vez", por lo que el trabajador debe ser idempotente.
4. Tras `maximo_reintentos` entregas fallidas el mensaje pasa a `mensajes_fallidos`.
5. La respuesta explicable se envía con botones de retroalimentación (o una alternativa numérica).

## Decisiones de diseño

### Diseño experimental híbrido (opción C)

Se comparan cuatro modelos sobre el mismo conjunto de prueba en español (FakeDeS y casos de Perú):

| Modelo | Entrenamiento | Papel en el experimento |
| --- | --- | --- |
| TF-IDF + regresión logística | Desde cero, español | Línea base clásica del informe |
| Rama A: BiGRU con atención + estilometría | Desde cero, español | Especialista con pocos datos |
| Rama B: Transformer Encoder compacto | Desde cero, inglés (LIAR) con alineación bilingüe | Transferencia translingüe sin preentrenamiento |
| Referencia: XLM-RoBERTa | Ajuste fino de pesos preentrenados | Techo de rendimiento, monolingüe y cero disparo |

La referencia responde la pregunta del informe (¿supera un Transformer multilingüe preentrenado a
los clasificadores clásicos?), y las ramas desde cero miden cuánto de esa ventaja proviene del
preentrenamiento. La brecha de transferencia se reporta para la Rama B y para la referencia.

### Redis Streams en lugar de RabbitMQ

Redis cubre con un solo servicio la cola (grupos de consumidores, `XAUTOCLAIM` para reclamar
mensajes de trabajadores caídos), la idempotencia de webhooks y los límites de frecuencia por
usuario, con menos memoria. Se configura con AOF y `maxmemory-policy noeviction` para que la
presión de memoria nunca elimine mensajes de la cola. RabbitMQ sería preferible si se necesitara
enrutamiento complejo o *dead lettering* nativo.

### Caché de cadenas repetidas independiente de los modelos

La similitud se calcula con un vector determinista (*hashing* de n-gramas de caracteres sobre el
texto normalizado) más un hash SHA-256 exacto, en lugar de los embeddings de la Rama A o B. Así el
índice no se invalida en cada reentrenamiento. Cada fila guarda la versión de la representación,
la fecha, las fuentes usadas y la versión del verificador; un veredicto en caché solo se reutiliza
dentro de su periodo de vigencia. La dimensión del vector se fijará tras medir la precisión de
recuperación en la Fase 4.

### Separación entre entrenamiento e inferencia

`entrenamiento` nunca se importa desde la API ni los trabajadores. `inferencia` carga artefactos
versionados (tokenizador, pesos y configuración con su identificador de ejecución de MLflow), lo
que permite reproducir exactamente qué modelo emitió cada veredicto.

### Privacidad

Los números de teléfono se seudonimizan con HMAC-SHA256 y un secreto propio antes de
persistirse, se enmascaran en todos los registros de eventos y los mensajes se conservan solo
durante `dias_retencion_mensajes`. Un seudónimo sigue siendo un dato personal vinculable, por lo
que el acceso a la base de datos se restringe al rol de la aplicación.

### PyTorch solo CPU

El entorno de desarrollo no dispone de GPU; `uv` instala torch desde el índice CPU oficial. Los
modelos se dimensionan para entrenarse en CPU en minutos u horas, no días.

## Protocolo de evaluación (Fase 3)

| Regla | Motivo |
| --- | --- |
| Todos los modelos se evalúan desde archivos de predicciones con el mismo código | Comparabilidad entre modelos locales y XLM-R entrenado en Colab |
| El umbral de decisión se fija con la validación del **idioma de entrenamiento** | Las ramas en español usan la validación española; las de cero disparo, LIAR valid |
| Cero disparo: ningún dato etiquetado en español interviene en parada, umbral o selección | Evita convertir la transferencia en adaptación encubierta |
| Variantes de entrada de la Rama B (titular e inicio, solo titular) definidas de antemano y reportadas todas | No elegir la ganadora mirando FakeDeS |
| Hiperparámetros de la Rama A elegidos solo por pérdida de validación | La prueba interna y FakeDeS quedan intactas |
| Controles de atajos: regresión logística solo con longitud y solo con estilometría | Un modelo que no supera claramente estos controles puede estar aprendiendo artefactos del corpus |
| F1 macro con IC 95 % por bootstrap (1000 remuestreos) | Con 139 y 568 ejemplos de prueba las diferencias pequeñas no son significativas |
| ECE sobre la clase predicha, 10 intervalos en [0.5, 1] | Calibración de la confianza que se muestra al usuario |
| Latencia por mensaje individual (p50 y p95, lote de tamaño 1) | Es el caso real del bot; XLM-R se mide en GPU de Colab y el resto en CPU local |
| Brecha de transferencia = F1 (adaptación supervisada en español) − F1 (cero disparo) | Se calcula para la Rama B y para XLM-R sobre los mismos conjuntos |

### Optimizaciones de cómputo documentadas

- **BiGRU sin empaquetado:** en CPU, el retroceso de una GRU con secuencias empaquetadas era unas
  13 veces más lento. Se reemplazó por dos GRU unidireccionales e inversión de las posiciones
  reales; la salida es idéntica e invariante al relleno (verificado en pruebas).
- **Cabeza de lenguaje solo en posiciones enmascaradas:** el preentrenamiento de la Rama B pasó
  de unos 13 a 1,8 segundos por paso.
- **8 hilos de PyTorch:** con 16 hilos los modelos pequeños se vuelven más lentos por contención.

## Verificación externa y motor de decisión (Fase 4)

```text
texto ─► caché (huella exacta │ vector + contención, misma versión y mismos dominios) ─► respuesta
   │
   ├─► modelos (TF-IDF, Rama A, Rama B) ─► probabilidad lingüística ponderada por ROC-AUC − 0,5
   ├─► entidades ─► consultas ─► ddgs (noticias + web) y RSS ─► consenso (respalda/contradice)
   └─► enlaces ─► catálogo, suplantación, antigüedad (RDAP → Wayback)
                                   │
                   motor de decisión (espacio logit) ─► veredicto, confianza, razones, fuentes
```

| Decisión | Motivo |
| --- | --- |
| Fusión por reglas en espacio logit, cada modelo centrado en su propio umbral | Sin datos etiquetados con evidencia web no hay con qué aprender la fusión; las reglas quedan explícitas en `ParametrosFusion` |
| Peso de cada modelo = ROC-AUC de validación − 0,5 | Un modelo sin poder discriminante (Rama B cero disparo, AUC 0,56) casi no influye |
| Relevancia por palabras distintivas (sin lugares ni verbos de reporte) y raíces de 5 letras | Evita que cualquier nota de "Lima" cuente como evidencia y une conjugaciones (prohíbe/prohíba) |
| Una evidencia por dominio | Varias notas del mismo medio no son fuentes independientes |
| Postura por marcadores de desmentido, con negación ("no es falso") | Transparente y explicable; un modelo de inferencia textual exigiría pesos preentrenados |
| Caché en dos etapas con compatibilidad de versión y enlaces | Un veredicto ajeno reutilizado es el peor error posible del caché |
| Cliente HTTP con IP fijada, Host y SNI | Cierra el SSRF por DNS rebinding sin perder la validación del certificado |

## Bot de WhatsApp (Fase 5)

| Decisión | Motivo |
| --- | --- |
| El webhook solo autentica y encola; el análisis ocurre en el trabajador | Meta reintenta si no recibe 200 en pocos segundos; la verificación con búsqueda tarda de 10 a 20 s |
| Publicación atómica con script Lua | Un fallo entre "marcar como recibido" y "encolar" no puede perder el mensaje |
| El teléfono viaja aparte, con caducidad de 24 h, y se borra al responder | El stream y los fallidos no acumulan números; PostgreSQL solo guarda el seudónimo HMAC |
| Restricciones únicas por id de mensaje en análisis y retroalimentación | La entrega "al menos una vez" no duplica análisis, respuestas ni votos |
| Id del botón `retro:<tipo>:<uuid>` validado contra el dueño del análisis | Un usuario no puede votar sobre análisis ajenos; más robusto que "el último análisis" |
| "No concluyente" se comunica como "no pude determinarlo" | No presentar una probabilidad cercana a 0,5 como si fuera un veredicto |
| Un mensaje a la vez por trabajador | Modelos, OCR y búsquedas comparten poca memoria (el trabajador usa unos 520 MB) |
| Lista blanca de hosts de Meta para descargar imágenes | El cliente lleva el token de acceso: nunca se envía a otro dominio |
