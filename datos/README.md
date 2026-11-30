# Datos del proyecto

Los datos no se versionan con git. Se regeneran con:

```bash
uv run verificador descargar-datos   # datos/crudos/, verifica sumas SHA-256 del manifiesto
uv run verificador preparar-datos    # datos/procesados/, reproducible bit a bit con semilla 42
```

## Fuentes públicas

| Fuente | Uso | Licencia |
| --- | --- | --- |
| Spanish Fake News Corpus (Posadas-Durán et al., 2019): train + development, 971 noticias | Entrenamiento, validación y prueba interna en español | CC BY 4.0 |
| FakeDeS 2021 (Gómez-Adorno et al.): test, 572 noticias | Prueba común fuera de dominio | CC BY 4.0 |
| LIAR (Wang, 2017): 12 836 declaraciones | Entrenamiento de la Rama B (inglés) | Uso académico |
| OPUS News-Commentary v16 en-es | Alineación bilingüe de la Rama B y tokenizador compartido | Investigación |
| OPUS Tatoeba en-es | Negativos conversacionales del Gatekeeper | CC BY 2.0 FR |

## Decisiones de preparación

- **Convención de etiquetas:** 1 = falsa, 0 = verídica. En `test.xlsx` la columna `CATEGORY` es
  booleana y `True` significa *verídica*.
- **Marcadores unificados:** el train reemplazó cifras por `*NUMBER*` (solo el 5 % conserva dígitos)
  y el test no (92 % con dígitos). Ambos se llevan a `<numero>`, `<url>`, `<telefono>`, etc.
- **Titular:** el train lo repite como primera línea del texto (97 %) y el test lo separa; se
  elimina la repetición y se compone siempre `titular + salto de línea + cuerpo`.
- **Fuente (`fuente`):** se conserva para análisis, nunca como entrada. En el train las falsas
  provienen sobre todo de sitios satíricos (El Dizque, El Ruinaversal) y las verídicas de medios
  como El País o Excelsior: es un atajo potencial que debe auditarse en el análisis de errores.
- **Partición 70/15/15** estratificada por etiqueta y tema, agrupando casi duplicados (similitud
  coseno de n-gramas de caracteres ≥ 0.85) para que no crucen conjuntos.
- **Fugas eliminadas:** 4 noticias del test de FakeDeS 2021 eran casi idénticas a noticias del
  corpus de 2018 y se descartaron (quedan 568).
- **LIAR:** pants-fire, false y barely-true = falsa; mostly-true y true = verídica; half-true se
  excluye por ambigua.

## Datos que aporta el equipo

| Archivo | Plantilla | Uso |
| --- | --- | --- |
| `datos/crudos/casos_peru/casos_peru.csv` | `docs/plantillas/casos_peru.csv` | Prueba con casos locales verificados |
| `datos/etiquetado/gatekeeper_mensajes_reales.csv` | `docs/plantillas/gatekeeper_mensajes_reales.csv` | Evaluación real del Gatekeeper |

**casos_peru.csv:** `etiqueta` es `falsa` o `verdadera`; `fuente_verificacion` indica quién lo
verificó (OjoPúblico, JNE, Andina…). Los resultados se reportan por separado de FakeDeS.

**gatekeeper_mensajes_reales.csv:** mensajes reales de WhatsApp (unos 200), con `etiqueta`
`verificable` (contiene una afirmación que amerita verificación, aunque sea corta o informal) o
`no_verificable` (charla, logística, opinión sin hechos, spam comercial). Antes de guardarlos,
anonimizar nombres de personas privadas y eliminar números de teléfono (Ley N.° 29733).
