# Cómo contribuir

Guía de trabajo para los cuatro integrantes del equipo. El objetivo es que cualquiera pueda
reproducir los resultados y que nadie rompa el trabajo de otro antes de la entrega del 9/12.

## Flujo con git

La rama `main` siempre debe pasar `make calidad` y `make pruebas`. Nadie trabaja directo sobre
ella: cada tarea va en su propia rama y entra por *pull request*.

```bash
git switch main && git pull                 # partir siempre de main actualizado
git switch -c fase-4/busqueda-web           # una rama por tarea
# ... cambios, con sus pruebas ...
make calidad pruebas                        # obligatorio antes de subir
git add <archivos> && git commit
git push -u origin fase-4/busqueda-web      # abrir el pull request y pedir revisión
```

Nombres de rama: `fase-<n>/<tema>` para trabajo de una fase, `datos/<tema>` para datos o
etiquetado, `informe/<tema>` para el documento final y `correccion/<tema>` para errores.

## Mensajes de commit

En español, en modo imperativo y explicando el porqué cuando no es obvio:

```text
Agrega el validador de dominios con detección de typosquatting

Compara el dominio del enlace con la lista de medios confiables usando distancia de
edición, para alertar de imitaciones como elcomercio-pe.com.
```

## Convenciones de código

- Todo en español: identificadores, mensajes, registros, docstrings y documentación.
  Identificadores sin tildes ni ñ (`tamano`, `contrasena`).
- Nombres completos y autodocumentados; solo se aceptan abreviaturas universales
  (`id`, `url`, `api`, `ocr`, `bpe`).
- Sin separadores decorativos (líneas de guiones o signos de igual) en comentarios ni salidas.
- Cada módulo nuevo incluye pruebas en `tests/unitarios/` (o `tests/integracion/` si necesita
  Docker, con el marcador `integracion`).
- Experimentos con semilla fija; toda métrica reportada debe poder regenerarse con un comando.
- Respetar las capas de `docs/arquitectura.md`. La prueba de reglas de dependencias falla si,
  por ejemplo, el dominio importa FastAPI o una rama desde cero carga pesos preentrenados.

## Datos y privacidad

- **Nunca** subir `.env`, mensajes reales de WhatsApp ni los casos de Perú: contienen datos
  personales (Ley N.° 29733). El `.gitignore` los excluye; revisar `git status` antes de cada
  commit de todos modos.
- Anonimizar nombres de personas privadas y eliminar teléfonos antes de guardar mensajes reales.
- Los modelos entrenados no se versionan: se regeneran con `make` o se comparten por MLflow.
  Las predicciones de XLM-R se traen desde Colab en un zip (ver `docs/colab_referencia_xlmr.md`).

## Revisión de un pull request

Quien revisa comprueba que:

1. `make calidad pruebas` pasa en su máquina.
2. Los cambios en métricas o resultados vienen con el comando que los reproduce.
3. No se tocaron datos de prueba para elegir modelos, umbrales ni hiperparámetros.
4. La documentación (este archivo, el README o `docs/`) refleja el cambio cuando corresponde.
