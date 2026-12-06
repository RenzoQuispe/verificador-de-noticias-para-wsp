"""API del bot: webhook de WhatsApp (Cloud API o WAHA) y sondas de salud.

El webhook solo autentica, interpreta y encola: responde 200 en milisegundos para que el
proveedor no reintente, y el análisis pesado ocurre en el trabajador. Solo se registran las rutas
del proveedor configurado.
"""

import hmac
import json
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any

import redis.asyncio as redis_asincrono
from fastapi import FastAPI, Header, HTTPException, Query, Request, status
from fastapi.responses import PlainTextResponse

from verificador_noticias.configuracion.ajustes import Ajustes, obtener_texto_plano
from verificador_noticias.dominio.entidades.mensajeria import MensajeEntrante
from verificador_noticias.dominio.puertos.mensajeria import ColaMensajes
from verificador_noticias.infraestructura.cola.redis_streams import ColaRedisStreams
from verificador_noticias.infraestructura.whatsapp.webhook import (
    interpretar_webhook,
    verificar_firma,
)
from verificador_noticias.infraestructura.whatsapp.webhook_waha import (
    interpretar_evento_waha,
    verificar_firma_waha,
)

registrador = logging.getLogger(__name__)
# El trabajador necesita además las credenciales de envío; la API solo las de autenticación.
CREDENCIALES_REQUERIDAS_API = (
    "cloud_api_secreto_aplicacion",
    "cloud_api_token_verificacion",
    "waha_secreto_webhook",
)


async def _leer_cuerpo_limitado(request: Request, longitud: int | None, maximo: int) -> bytes:
    if longitud is not None and longitud > maximo:
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, "Carga demasiado grande")
    # Lectura por fragmentos: sin Content-Length (o con uno falso), el límite se aplica igual
    # sin cargar en memoria un cuerpo arbitrariamente grande.
    fragmentos: list[bytes] = []
    recibidos = 0
    async for fragmento in request.stream():
        recibidos += len(fragmento)
        if recibidos > maximo:
            raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, "Carga demasiado grande")
        fragmentos.append(fragmento)
    return b"".join(fragmentos)


def _cargar_json(cuerpo: bytes) -> Any:
    try:
        return json.loads(cuerpo)
    except json.JSONDecodeError as error:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "JSON no válido") from error


async def _encolar(request: Request, mensajes: list[tuple[MensajeEntrante, str]]) -> dict[str, int]:
    encolados = 0
    for mensaje, telefono in mensajes:
        if await request.app.state.cola.publicar(mensaje, telefono):
            encolados += 1
    return {"encolados": encolados}


def _registrar_rutas_cloud_api(aplicacion: FastAPI, ajustes: Ajustes) -> None:
    secreto_aplicacion = obtener_texto_plano(ajustes.whatsapp.cloud_api_secreto_aplicacion)
    token_verificacion = obtener_texto_plano(ajustes.whatsapp.cloud_api_token_verificacion)
    secreto_seudonimo = ajustes.privacidad.secreto_seudonimizacion.get_secret_value()
    tamano_maximo = ajustes.whatsapp.tamano_maximo_carga_bytes

    @aplicacion.get(
        "/webhook/whatsapp", response_class=PlainTextResponse, summary="Verificación de Meta"
    )
    async def verificar_webhook(
        modo: Annotated[str, Query(alias="hub.mode")] = "",
        token: Annotated[str, Query(alias="hub.verify_token")] = "",
        desafio: Annotated[str, Query(alias="hub.challenge")] = "",
    ) -> str:
        if modo == "subscribe" and hmac.compare_digest(token.encode(), token_verificacion.encode()):
            return desafio
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Token de verificación no válido")

    @aplicacion.post("/webhook/whatsapp", summary="Eventos de mensajes de WhatsApp Cloud API")
    async def recibir_webhook(
        request: Request,
        firma: Annotated[str | None, Header(alias="X-Hub-Signature-256")] = None,
        longitud: Annotated[int | None, Header(alias="Content-Length")] = None,
    ) -> dict[str, int]:
        cuerpo = await _leer_cuerpo_limitado(request, longitud, tamano_maximo)
        # La firma se calcula sobre los bytes crudos, antes de interpretar el JSON.
        if not verificar_firma(cuerpo, firma, secreto_aplicacion):
            registrador.warning("Webhook con firma no válida rechazado")
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Firma no válida")
        carga = _cargar_json(cuerpo)
        return await _encolar(request, interpretar_webhook(carga, secreto_seudonimo))


def _registrar_rutas_waha(
    aplicacion: FastAPI, ajustes: Ajustes, reloj: Callable[[], datetime]
) -> None:
    secreto_webhook = obtener_texto_plano(ajustes.whatsapp.waha_secreto_webhook)
    secreto_seudonimo = ajustes.privacidad.secreto_seudonimizacion.get_secret_value()
    tamano_maximo = ajustes.whatsapp.tamano_maximo_carga_bytes
    sesion = ajustes.whatsapp.waha_sesion
    antiguedad_maxima = timedelta(seconds=ajustes.bot.segundos_idempotencia)

    @aplicacion.post("/webhook/waha", summary="Eventos de mensajes de WAHA")
    async def recibir_webhook_waha(
        request: Request,
        firma: Annotated[str | None, Header(alias="X-Webhook-Hmac")] = None,
        algoritmo: Annotated[str | None, Header(alias="X-Webhook-Hmac-Algorithm")] = None,
        longitud: Annotated[int | None, Header(alias="Content-Length")] = None,
    ) -> dict[str, int]:
        cuerpo = await _leer_cuerpo_limitado(request, longitud, tamano_maximo)
        if not verificar_firma_waha(cuerpo, firma, algoritmo, secreto_webhook):
            registrador.warning("Webhook de WAHA con firma no válida rechazado")
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Firma no válida")
        carga = _cargar_json(cuerpo)
        mensajes = interpretar_evento_waha(
            carga, secreto_seudonimo, sesion, reloj(), antiguedad_maxima
        )
        return await _encolar(request, mensajes)


def crear_aplicacion(
    ajustes: Ajustes,
    cola: ColaMensajes | None = None,
    reloj: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> FastAPI:
    faltantes = [
        c for c in ajustes.whatsapp.credenciales_faltantes() if c in CREDENCIALES_REQUERIDAS_API
    ]
    if faltantes:
        raise RuntimeError(
            f"Faltan credenciales de WhatsApp ({ajustes.whatsapp.proveedor}): "
            + ", ".join(faltantes)
        )

    @asynccontextmanager
    async def ciclo_de_vida(aplicacion: FastAPI) -> AsyncIterator[None]:
        cliente_redis = None
        if cola is None:
            cliente_redis = redis_asincrono.from_url(
                ajustes.redis.url, decode_responses=True, socket_connect_timeout=5, socket_timeout=5
            )
            aplicacion.state.cliente_redis = cliente_redis
            aplicacion.state.cola = ColaRedisStreams(cliente_redis, ajustes.redis, ajustes.bot)
        else:
            aplicacion.state.cliente_redis = None
            aplicacion.state.cola = cola
        yield
        if cliente_redis is not None:
            await cliente_redis.aclose()

    aplicacion = FastAPI(
        title="Verificador de noticias para WhatsApp",
        description="Webhook del bot experimental de verificación de noticias (UNI, CC421).",
        lifespan=ciclo_de_vida,
        docs_url=None if ajustes.entorno == "produccion" else "/docs",
        redoc_url=None,
    )

    @aplicacion.get("/salud", summary="El proceso está vivo")
    async def salud() -> dict[str, str]:
        return {"estado": "ok"}

    @aplicacion.get("/salud/listo", summary="Las dependencias responden")
    async def listo(request: Request) -> dict[str, str]:
        cliente_redis = request.app.state.cliente_redis
        if cliente_redis is not None:
            try:
                await cliente_redis.ping()
            except Exception as error:
                raise HTTPException(
                    status.HTTP_503_SERVICE_UNAVAILABLE, "Redis no responde"
                ) from error
        return {"estado": "listo"}

    if ajustes.whatsapp.proveedor == "waha":
        _registrar_rutas_waha(aplicacion, ajustes, reloj)
    else:
        _registrar_rutas_cloud_api(aplicacion, ajustes)
    return aplicacion
