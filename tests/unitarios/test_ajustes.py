import pytest
from pydantic import ValidationError

from verificador_noticias.configuracion.ajustes import Ajustes


def construir_ajustes_sin_archivo_env() -> Ajustes:
    return Ajustes(_env_file=None)  # type: ignore[call-arg]


def test_valores_por_defecto_validos_en_desarrollo(entorno_limpio: pytest.MonkeyPatch) -> None:
    ajustes = construir_ajustes_sin_archivo_env()

    assert ajustes.entorno == "desarrollo"
    assert ajustes.whatsapp.cloud_api_version_graph == "v23.0"
    assert ajustes.bot.maximo_solicitudes_por_ventana == 10
    assert ajustes.aprendizaje.semilla_global == 42


def test_variables_anidadas_se_leen_con_doble_guion_bajo(
    entorno_limpio: pytest.MonkeyPatch,
) -> None:
    entorno_limpio.setenv("VERIFICADOR_POSTGRES__PUERTO", "6543")
    entorno_limpio.setenv("VERIFICADOR_REDIS__MAXIMO_REINTENTOS", "5")

    ajustes = construir_ajustes_sin_archivo_env()

    assert ajustes.postgres.puerto == 6543
    assert ajustes.redis.maximo_reintentos == 5


def test_url_postgres_escapa_caracteres_especiales(entorno_limpio: pytest.MonkeyPatch) -> None:
    entorno_limpio.setenv("VERIFICADOR_POSTGRES__CONTRASENA", "clave@con/simbolos:raros")

    url = construir_ajustes_sin_archivo_env().postgres.url_asincrona

    assert url.startswith("postgresql+asyncpg://verificador:")
    assert "clave%40con%2Fsimbolos%3Araros@localhost:5432/verificador_noticias" in url


def test_url_redis_incluye_contrasena_solo_si_existe(entorno_limpio: pytest.MonkeyPatch) -> None:
    assert construir_ajustes_sin_archivo_env().redis.url == "redis://localhost:6379/0"

    entorno_limpio.setenv("VERIFICADOR_REDIS__CONTRASENA", "secreta")
    assert construir_ajustes_sin_archivo_env().redis.url == "redis://:secreta@localhost:6379/0"


def test_secretos_no_aparecen_en_la_representacion(entorno_limpio: pytest.MonkeyPatch) -> None:
    entorno_limpio.setenv("VERIFICADOR_POSTGRES__CONTRASENA", "no_debe_filtrarse")

    representacion = repr(construir_ajustes_sin_archivo_env())

    assert "no_debe_filtrarse" not in representacion


def test_credenciales_de_cloud_api_se_informan_sin_impedir_la_carga(
    entorno_limpio: pytest.MonkeyPatch,
) -> None:
    entorno_limpio.setenv("VERIFICADOR_WHATSAPP__CLOUD_API_TOKEN_ACCESO", "token")

    ajustes = construir_ajustes_sin_archivo_env()

    assert "cloud_api_token_acceso" not in ajustes.whatsapp.credenciales_faltantes()
    assert "cloud_api_secreto_aplicacion" in ajustes.whatsapp.credenciales_faltantes()


def test_produccion_rechaza_secretos_de_ejemplo(entorno_limpio: pytest.MonkeyPatch) -> None:
    entorno_limpio.setenv("VERIFICADOR_ENTORNO", "produccion")

    with pytest.raises(ValidationError, match=r"postgres\.contrasena"):
        construir_ajustes_sin_archivo_env()


def test_produccion_acepta_secretos_reales(entorno_limpio: pytest.MonkeyPatch) -> None:
    entorno_limpio.setenv("VERIFICADOR_ENTORNO", "produccion")
    entorno_limpio.setenv("VERIFICADOR_POSTGRES__CONTRASENA", "x9QzH7v2Lm")
    entorno_limpio.setenv("VERIFICADOR_PRIVACIDAD__SECRETO_SEUDONIMIZACION", "s" * 48)

    assert construir_ajustes_sin_archivo_env().entorno == "produccion"


def test_secreto_de_seudonimizacion_corto_es_rechazado(
    entorno_limpio: pytest.MonkeyPatch,
) -> None:
    entorno_limpio.setenv("VERIFICADOR_PRIVACIDAD__SECRETO_SEUDONIMIZACION", "corto")

    with pytest.raises(ValidationError, match="al menos 32 caracteres"):
        construir_ajustes_sin_archivo_env()


def test_credenciales_en_blanco_cuentan_como_faltantes(entorno_limpio: pytest.MonkeyPatch) -> None:
    for campo in ("TOKEN_ACCESO", "SECRETO_APLICACION", "TOKEN_VERIFICACION", "ID_NUMERO_TELEFONO"):
        entorno_limpio.setenv(f"VERIFICADOR_WHATSAPP__CLOUD_API_{campo}", "   ")

    assert len(construir_ajustes_sin_archivo_env().whatsapp.credenciales_faltantes()) == 4


def test_url_postgres_escapa_servidor_y_base_de_datos(entorno_limpio: pytest.MonkeyPatch) -> None:
    entorno_limpio.setenv("VERIFICADOR_POSTGRES__BASE_DATOS", "base?con#simbolos")

    url = construir_ajustes_sin_archivo_env().postgres.url_asincrona

    assert url.endswith("@localhost:5432/base%3Fcon%23simbolos")
