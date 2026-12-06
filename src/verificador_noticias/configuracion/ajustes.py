"""Configuración centralizada de la aplicación cargada desde variables de entorno y `.env`.

Cada sección se declara como un modelo Pydantic independiente y se lee con el prefijo
`VERIFICADOR_` y el delimitador `__` para campos anidados, por ejemplo
`VERIFICADOR_POSTGRES__CONTRASENA`.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal, Self
from urllib.parse import quote

from pydantic import BaseModel, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PREFIJO_VALOR_POR_DEFECTO = "cambiar"
LONGITUD_MINIMA_SECRETO_SEUDONIMIZACION = 32


def obtener_texto_plano(valor: SecretStr | str | None) -> str:
    if valor is None:
        return ""
    return valor.get_secret_value() if isinstance(valor, SecretStr) else valor


class AjustesPostgres(BaseModel):
    servidor: str = "localhost"
    puerto: int = Field(default=5432, ge=1, le=65535)
    usuario: str = "verificador"
    contrasena: SecretStr = SecretStr("cambiar_contrasena_aplicacion")
    base_datos: str = "verificador_noticias"
    tamano_pool_conexiones: int = Field(default=5, ge=1)

    @property
    def url_asincrona(self) -> str:
        """URL para SQLAlchemy con asyncpg; cada componente se escapa por separado."""
        usuario = quote(self.usuario, safe="")
        contrasena = quote(self.contrasena.get_secret_value(), safe="")
        servidor = quote(self.servidor, safe="")
        base_datos = quote(self.base_datos, safe="")
        return f"postgresql+asyncpg://{usuario}:{contrasena}@{servidor}:{self.puerto}/{base_datos}"


class AjustesRedis(BaseModel):
    servidor: str = "localhost"
    puerto: int = Field(default=6379, ge=1, le=65535)
    contrasena: SecretStr | None = None
    numero_base_datos: int = Field(default=0, ge=0)
    stream_mensajes_entrantes: str = "mensajes_entrantes"
    stream_mensajes_fallidos: str = "mensajes_fallidos"
    grupo_consumidores: str = "trabajadores_analisis"
    # Tras este número de entregas fallidas el mensaje se mueve al stream de fallidos.
    maximo_reintentos: int = Field(default=3, ge=1)
    # Tiempo tras el cual otro trabajador puede reclamar un mensaje pendiente sin confirmar.
    milisegundos_inactividad_para_reclamar: int = Field(default=60_000, ge=1_000)
    # Límite aproximado de longitud del stream (XADD MAXLEN ~) para acotar el uso de memoria.
    longitud_maxima_stream: int = Field(default=10_000, ge=100)

    @property
    def url(self) -> str:
        credenciales = ""
        if self.contrasena is not None:
            credenciales = f":{quote(self.contrasena.get_secret_value(), safe='')}@"
        return f"redis://{credenciales}{self.servidor}:{self.puerto}/{self.numero_base_datos}"


class AjustesMlflow(BaseModel):
    uri_seguimiento: str = "http://localhost:5000"
    nombre_experimento: str = "comparacion_rama_a_vs_rama_b"


class AjustesWhatsapp(BaseModel):
    """Conexión con WhatsApp: Cloud API de Meta (oficial) o WAHA (no oficial, para la demo).

    Las credenciales solo se exigen al arrancar la API y el trabajador
    (`credenciales_faltantes`): la CLI y el entrenamiento funcionan sin ellas.
    """

    proveedor: Literal["cloud_api", "waha"] = "cloud_api"

    cloud_api_token_acceso: SecretStr | None = None
    # Valida la firma HMAC de la cabecera X-Hub-Signature-256 de cada webhook.
    cloud_api_secreto_aplicacion: SecretStr | None = None
    cloud_api_token_verificacion: SecretStr | None = None
    cloud_api_id_numero_telefono: str | None = None
    # Meta mantiene cada versión unos dos años; revisar el registro de cambios de la API Graph.
    cloud_api_version_graph: str = "v23.0"
    cloud_api_url_base: str = "https://graph.facebook.com"

    # WAHA (WhatsApp HTTP API): contenedor que se vincula a un número como WhatsApp Web.
    waha_url_base: str = "http://localhost:3000"
    # Clave que WAHA exige en la cabecera X-Api-Key (variable WAHA_API_KEY del contenedor).
    waha_clave_api: SecretStr | None = None
    # Clave HMAC-SHA512 con la que WAHA firma cada webhook (WHATSAPP_HOOK_HMAC_KEY).
    waha_secreto_webhook: SecretStr | None = None
    waha_sesion: str = "default"

    # Rechaza cargas de webhook mayores para limitar abusos y consumo de memoria.
    tamano_maximo_carga_bytes: int = Field(default=1_048_576, ge=1_024)

    def credenciales_faltantes(self) -> list[str]:
        """Credenciales del proveedor elegido que faltan o están en blanco."""
        campos_requeridos: dict[str, SecretStr | str | None]
        if self.proveedor == "waha":
            campos_requeridos = {
                "waha_clave_api": self.waha_clave_api,
                "waha_secreto_webhook": self.waha_secreto_webhook,
            }
        else:
            campos_requeridos = {
                "cloud_api_token_acceso": self.cloud_api_token_acceso,
                "cloud_api_secreto_aplicacion": self.cloud_api_secreto_aplicacion,
                "cloud_api_token_verificacion": self.cloud_api_token_verificacion,
                "cloud_api_id_numero_telefono": self.cloud_api_id_numero_telefono,
            }
        return [
            nombre
            for nombre, valor in campos_requeridos.items()
            if not obtener_texto_plano(valor).strip()
        ]


class AjustesBot(BaseModel):
    # Límite de verificaciones por usuario para evitar abuso y costos de búsqueda.
    maximo_solicitudes_por_ventana: int = Field(default=10, ge=1)
    segundos_ventana_solicitudes: int = Field(default=600, ge=10)
    # WhatsApp puede reenviar el mismo webhook; se ignoran repeticiones en este plazo.
    segundos_idempotencia: int = Field(default=86_400, ge=60)
    # Plazo para responder 1, 2 o 3 como retroalimentación del último análisis.
    segundos_ultimo_analisis: int = Field(default=86_400, ge=60)
    nombre_consumidor: str = "trabajador_1"


class AjustesAprendizaje(BaseModel):
    # Semilla fijada en el informe del proyecto (RNF-3).
    semilla_global: int = 42
    # "auto" usa CUDA si está disponible (Google Colab con T4) y CPU en el entorno local.
    dispositivo: Literal["cpu", "cuda", "auto"] = "auto"
    directorio_datos: Path = Path("datos")
    directorio_artefactos: Path = Path("artefactos")
    # Con más de 8 hilos las GRU y Transformers pequeños se vuelven más lentos por contención.
    hilos_torch: int = Field(default=8, ge=1)


class AjustesPrivacidad(BaseModel):
    secreto_seudonimizacion: SecretStr = SecretStr(
        "cambiar_por_un_secreto_aleatorio_de_al_menos_32_caracteres"
    )
    dias_retencion_mensajes: int = Field(default=90, ge=1)

    @model_validator(mode="after")
    def validar_longitud_secreto(self) -> Self:
        longitud = len(self.secreto_seudonimizacion.get_secret_value())
        if longitud < LONGITUD_MINIMA_SECRETO_SEUDONIMIZACION:
            raise ValueError(
                "El secreto de seudonimización debe tener al menos "
                f"{LONGITUD_MINIMA_SECRETO_SEUDONIMIZACION} caracteres."
            )
        return self


class Ajustes(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="VERIFICADOR_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    entorno: Literal["desarrollo", "pruebas", "produccion"] = "desarrollo"
    nivel_registro: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    registro_formato_json: bool = False

    postgres: AjustesPostgres = AjustesPostgres()
    redis: AjustesRedis = AjustesRedis()
    mlflow: AjustesMlflow = AjustesMlflow()
    whatsapp: AjustesWhatsapp = AjustesWhatsapp()
    bot: AjustesBot = AjustesBot()
    aprendizaje: AjustesAprendizaje = AjustesAprendizaje()
    privacidad: AjustesPrivacidad = AjustesPrivacidad()

    @model_validator(mode="after")
    def impedir_secretos_por_defecto_en_produccion(self) -> Self:
        """En producción ningún secreto puede conservar un valor de ejemplo de `.env.example`."""
        if self.entorno != "produccion":
            return self
        secretos = {
            "postgres.contrasena": self.postgres.contrasena,
            "redis.contrasena": self.redis.contrasena,
            "whatsapp.cloud_api_token_acceso": self.whatsapp.cloud_api_token_acceso,
            "whatsapp.cloud_api_secreto_aplicacion": self.whatsapp.cloud_api_secreto_aplicacion,
            "whatsapp.waha_clave_api": self.whatsapp.waha_clave_api,
            "whatsapp.waha_secreto_webhook": self.whatsapp.waha_secreto_webhook,
            "privacidad.secreto_seudonimizacion": self.privacidad.secreto_seudonimizacion,
        }
        inseguros = [
            nombre
            for nombre, valor in secretos.items()
            if valor is not None and valor.get_secret_value().startswith(PREFIJO_VALOR_POR_DEFECTO)
        ]
        if inseguros:
            raise ValueError(
                "Secretos con valores de ejemplo no permitidos en producción: "
                + ", ".join(inseguros)
            )
        return self


@lru_cache(maxsize=1)
def obtener_ajustes() -> Ajustes:
    """Devuelve una instancia única de ajustes; en pruebas use `obtener_ajustes.cache_clear()`."""
    return Ajustes()
