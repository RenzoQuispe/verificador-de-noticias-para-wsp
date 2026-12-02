# Conectar el bot con WhatsApp Cloud API

Guía para poner el bot en funcionamiento con el **número de prueba gratuito de Meta**. Ese número
puede escribir a un máximo de 5 destinatarios registrados (por ejemplo, los 4 integrantes y el
docente). Las respuestas del bot dentro de las 24 horas siguientes al mensaje del usuario no
tienen costo.

## 1. Crear la aplicación en Meta (unos 30 minutos, una sola vez)

1. Entrar a <https://developers.facebook.com/> con una cuenta de Facebook y registrarse como
   desarrollador.
2. **Mis apps → Crear app →** tipo *Empresa* (Business). Si lo pide, crear o elegir un portafolio
   comercial.
3. En el panel de la app, agregar el producto **WhatsApp** y abrir **WhatsApp → Configuración de
   la API**. Ahí aparecen:
   - el **número de prueba** y su **identificador del número de teléfono** (Phone number ID);
   - un **token de acceso temporal** (dura 24 horas; ver la sección 5 para uno permanente).
4. En **Para** (To), agregar los números de los integrantes y verificar cada uno con el código que
   llega por WhatsApp.
5. En **Configuración de la app → Básica**, copiar la **clave secreta de la app** (App Secret).

## 2. Completar el archivo `.env`

```bash
VERIFICADOR_WHATSAPP__CLOUD_API_TOKEN_ACCESO=<token de acceso>
VERIFICADOR_WHATSAPP__CLOUD_API_SECRETO_APLICACION=<clave secreta de la app>
VERIFICADOR_WHATSAPP__CLOUD_API_TOKEN_VERIFICACION=<una cadena aleatoria inventada por ustedes>
VERIFICADOR_WHATSAPP__CLOUD_API_ID_NUMERO_TELEFONO=<identificador del número de teléfono>
```

Para el token de verificación sirve `python3 -c "import secrets; print(secrets.token_urlsafe(24))"`.
Ningún valor se sube al repositorio.

## 3. Levantar el bot y exponerlo por HTTPS

Meta solo envía webhooks a una URL pública con HTTPS. Desde WSL lo más simple es un túnel de
Cloudflare, que no requiere cuenta:

```bash
make infraestructura migraciones          # PostgreSQL, Redis y MLflow, más las tablas
uv run verificador api                    # terminal 1: webhook en 127.0.0.1:8000
uv run verificador trabajador             # terminal 2: verifica y responde
cloudflared tunnel --url http://127.0.0.1:8000   # terminal 3: imprime una URL https://...trycloudflare.com
```

Instalar `cloudflared` en WSL (Debian/Ubuntu):

```bash
curl -L https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64.deb -o cloudflared.deb
sudo dpkg -i cloudflared.deb
```

Alternativa con Docker (API y trabajador en contenedores):

```bash
docker compose --profile aplicacion up -d --build
cloudflared tunnel --url http://127.0.0.1:8000
```

## 4. Registrar el webhook en Meta

En **WhatsApp → Configuración → Webhook → Editar**:

- **URL de devolución de llamada:** `https://<subdominio>.trycloudflare.com/webhook/whatsapp`
- **Token de verificación:** el mismo valor de `VERIFICADOR_WHATSAPP__CLOUD_API_TOKEN_VERIFICACION`

Meta hace una petición GET de verificación; si la API responde con el desafío, el webhook queda
guardado. Luego, en **Campos del webhook**, suscribirse a **messages**.

La URL del túnel gratuito cambia cada vez que se reinicia `cloudflared`; en ese caso hay que
actualizarla en Meta.

## 5. Token permanente (recomendado antes de la exposición)

El token temporal vence a las 24 horas. Para la demo conviene uno de **usuario del sistema**:
**Configuración del negocio → Usuarios → Usuarios del sistema → Agregar** (rol administrador),
asignarle la app y el activo de WhatsApp, y **Generar token** con los permisos
`whatsapp_business_messaging` y `whatsapp_business_management`.

## 6. Probar

Desde un número registrado, enviar al número de prueba un mensaje como:

> URGENTE: el MINSA confirma toque de queda en Lima desde el lunes. ¡Compártelo!

El bot responde con el análisis y luego con los botones **Acertó**, **Error de análisis** y
**Falta contexto** (también acepta 1, 2 o 3 como respuesta). Las respuestas se guardan para el
aprendizaje activo y se exportan con:

```bash
uv run verificador exportar-aprendizaje-activo   # datos/etiquetado/aprendizaje_activo.csv
```

## Solución de problemas

| Síntoma | Causa probable |
| --- | --- |
| Meta no guarda el webhook | El token de verificación no coincide o la API no está accesible por el túnel |
| La API responde 401 en los registros | La clave secreta de la app no coincide (la firma `X-Hub-Signature-256` no valida) |
| El bot no responde y el trabajador registra el código 131030 | El número destino no está agregado como destinatario de prueba |
| Error 190 en el trabajador | El token de acceso venció: generar uno nuevo |
| Las imágenes reciben "no puedo leer imágenes" | Falta Tesseract: `sudo apt install tesseract-ocr tesseract-ocr-spa` |

## Demo de respaldo sin WhatsApp

Si el día de la exposición falla la red o Meta, la misma lógica está disponible en una página web:

```bash
uv sync --extra demo
uv run verificador demo          # http://127.0.0.1:7860
```
