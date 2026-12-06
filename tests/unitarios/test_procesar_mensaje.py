import uuid
from datetime import UTC, datetime

import pytest

from verificador_noticias.aplicacion.casos_uso.procesar_mensaje import ProcesadorMensajes
from verificador_noticias.aplicacion.casos_uso.verificar_afirmacion import (
    ClasificadorPonderado,
    VerificadorAfirmaciones,
)
from verificador_noticias.aplicacion.formateo_respuesta import (
    MENSAJE_AYUDA,
    MENSAJE_GRACIAS,
    MENSAJE_LIMITE,
    MENSAJE_NO_VERIFICABLE,
    MENSAJE_SIN_OCR,
    formatear_respuesta_whatsapp,
)
from verificador_noticias.dominio.entidades.mensajeria import (
    MensajeEntrante,
    TipoMensaje,
    TipoRetroalimentacion,
    construir_id_boton,
)
from verificador_noticias.dominio.servicios.validacion_enlaces import CatalogoFuentes

AHORA = datetime(2026, 12, 2, 12, tzinfo=UTC)
CADENA = (
    "URGENTE: el MTC prohíbe circular en mototaxi en todo Lima desde el lunes, multas de 1200 soles"
)


class ProveedorFalso:
    def __init__(self) -> None:
        self.textos: list[tuple[str, str]] = []
        self.botones: list[tuple[str, list[tuple[str, str]]]] = []

    async def enviar_texto(self, telefono: str, texto: str) -> str | None:
        self.textos.append((telefono, texto))
        return f"wamid.respuesta.{len(self.textos)}"

    async def enviar_botones(
        self, telefono: str, texto: str, botones: list[tuple[str, str]]
    ) -> str | None:
        self.botones.append((telefono, botones))
        return "wamid.botones"

    async def descargar_imagen(self, id_imagen: str) -> bytes | None:
        return b"imagen"


class AlmacenFalso:
    def __init__(self, cupo: int = 10) -> None:
        self.telefonos: dict[str, str] = {}
        self.cupo = cupo
        self.ultimo: dict[str, str] = {}

    async def obtener_telefono(self, id_mensaje: str) -> str | None:
        return self.telefonos.get(id_mensaje)

    async def olvidar_telefono(self, id_mensaje: str) -> None:
        self.telefonos.pop(id_mensaje, None)

    async def consumir_cupo(self, seudonimo_usuario: str) -> bool:
        self.cupo -= 1
        return self.cupo >= 0

    async def guardar_ultimo_analisis(self, seudonimo_usuario: str, identificador: str) -> None:
        self.ultimo[seudonimo_usuario] = identificador

    async def obtener_ultimo_analisis(self, seudonimo_usuario: str) -> str | None:
        return self.ultimo.get(seudonimo_usuario)


class RepositorioFalso:
    def __init__(self) -> None:
        self.analisis: dict[str, dict] = {}
        self.retro: dict[str, tuple[str, TipoRetroalimentacion]] = {}

    async def buscar_por_mensaje(self, id_mensaje: str) -> tuple[str, bool] | None:
        for identificador, datos in self.analisis.items():
            if datos["id_mensaje"] == id_mensaje:
                return identificador, datos["enviado"]
        return None

    async def guardar_analisis(
        self, id_mensaje, seudonimo_usuario, texto_normalizado, resultado, creado_en
    ) -> str:
        identificador = str(uuid.uuid4())
        self.analisis[identificador] = {
            "id_mensaje": id_mensaje,
            "usuario": seudonimo_usuario,
            "enviado": False,
        }
        return identificador

    async def marcar_respuesta_enviada(self, identificador: str) -> None:
        self.analisis[identificador]["enviado"] = True

    async def pertenece_a_usuario(self, identificador: str, seudonimo_usuario: str) -> bool:
        return self.analisis.get(identificador, {}).get("usuario") == seudonimo_usuario

    async def registrar_retroalimentacion(
        self, identificador_analisis, id_mensaje, seudonimo_usuario, tipo, creado_en
    ) -> bool:
        if id_mensaje in self.retro:
            return False
        self.retro[id_mensaje] = (identificador_analisis, tipo)
        return True


class GatekeeperFijo:
    def __init__(self, decision: str = "verificable") -> None:
        self.decision = decision

    def clasificar_decision(self, texto: str) -> str:
        return self.decision


class ClasificadorFijo:
    nombre, umbral = "modelo", 0.5

    def predecir(self, textos: list[str]) -> list[float]:
        return [0.9 for _ in textos]


class OcrFijo:
    async def extraer_texto(self, imagen: bytes) -> str | None:
        return CADENA


def crear(**cambios) -> tuple[ProcesadorMensajes, ProveedorFalso, AlmacenFalso, RepositorioFalso]:
    proveedor, almacen, repositorio = (
        ProveedorFalso(),
        cambios.pop("almacen", AlmacenFalso()),
        RepositorioFalso(),
    )
    verificador = VerificadorAfirmaciones(
        [ClasificadorPonderado(ClasificadorFijo(), 0.3)],
        CatalogoFuentes({}, frozenset(), {}, frozenset()),
        reloj=lambda: AHORA,
    )
    procesador = ProcesadorMensajes(
        verificador=verificador,
        gatekeeper=cambios.pop("gatekeeper", GatekeeperFijo()),
        proveedor=proveedor,
        almacen=almacen,
        repositorio=repositorio,
        extractor_imagen=cambios.pop("extractor_imagen", None),
        reloj=lambda: AHORA,
    )
    return procesador, proveedor, almacen, repositorio


def mensaje(
    id_mensaje: str, tipo: TipoMensaje = TipoMensaje.TEXTO, usuario: str = "u1", **datos
) -> MensajeEntrante:
    return MensajeEntrante(
        id_mensaje=id_mensaje, seudonimo_usuario=usuario, tipo=tipo, recibido_en=AHORA, **datos
    )


async def test_verificacion_envia_analisis_y_botones_y_es_idempotente() -> None:
    procesador, proveedor, almacen, repositorio = crear()
    almacen.telefonos["m1"] = "51900000001"

    await procesador.procesar(mensaje("m1", texto=CADENA, reenviado_muchas_veces=True))

    assert (
        "Probablemente FALSA" in proveedor.textos[0][1]
        and "reenviado muchas veces" in proveedor.textos[0][1]
    )
    identificador = next(iter(repositorio.analisis))
    assert next(b[0] for b in proveedor.botones[0][1]) == construir_id_boton(
        TipoRetroalimentacion.ACERTO, identificador
    )
    assert repositorio.analisis[identificador]["enviado"] and almacen.ultimo["u1"] == identificador
    assert "m1" not in almacen.telefonos

    almacen.telefonos["m1"] = "51900000001"
    await procesador.procesar(mensaje("m1", texto=CADENA))
    assert len(proveedor.textos) == 1


@pytest.mark.parametrize("texto", ["hola", "Buenos días!", "   "])
async def test_saludos_reciben_ayuda(texto: str) -> None:
    procesador, proveedor, almacen, _ = crear()
    almacen.telefonos["m1"] = "51900000001"

    await procesador.procesar(mensaje("m1", texto=texto))

    assert proveedor.textos == [("51900000001", MENSAJE_AYUDA)]


async def test_gatekeeper_y_limite_de_frecuencia() -> None:
    procesador, proveedor, almacen, repositorio = crear(gatekeeper=GatekeeperFijo("no_verificable"))
    almacen.telefonos["m1"] = "t"
    await procesador.procesar(mensaje("m1", texto="ya llegué a la casa"))
    assert proveedor.textos[-1][1] == MENSAJE_NO_VERIFICABLE and not repositorio.analisis

    procesador, proveedor, almacen, _ = crear(almacen=AlmacenFalso(cupo=0))
    almacen.telefonos["m2"] = "t"
    await procesador.procesar(mensaje("m2", texto=CADENA))
    assert proveedor.textos[-1][1] == MENSAJE_LIMITE


async def test_botones_y_respuesta_numerica_registran_retroalimentacion_una_vez() -> None:
    procesador, proveedor, almacen, repositorio = crear()
    almacen.telefonos["m1"] = "t"
    await procesador.procesar(mensaje("m1", texto=CADENA))
    identificador = next(iter(repositorio.analisis))

    boton = construir_id_boton(TipoRetroalimentacion.ERROR_ANALISIS, identificador)
    for _ in range(2):
        almacen.telefonos["m2"] = "t"
        await procesador.procesar(mensaje("m2", TipoMensaje.RESPUESTA_BOTON, id_boton=boton))
    almacen.telefonos["m3"] = "t"
    await procesador.procesar(mensaje("m3", texto="3"))

    assert repositorio.retro["m2"] == (identificador, TipoRetroalimentacion.ERROR_ANALISIS)
    assert repositorio.retro["m3"] == (identificador, TipoRetroalimentacion.FALTA_CONTEXTO)
    assert [t for _, t in proveedor.textos].count(MENSAJE_GRACIAS) == 2


async def test_boton_de_otro_usuario_o_malformado_se_ignora() -> None:
    procesador, proveedor, almacen, repositorio = crear()
    almacen.telefonos["m1"] = "t"
    await procesador.procesar(mensaje("m1", texto=CADENA, usuario="dueño"))
    identificador = next(iter(repositorio.analisis))
    enviados = len(proveedor.textos)

    almacen.telefonos["m2"] = "t"
    await procesador.procesar(
        mensaje(
            "m2",
            TipoMensaje.RESPUESTA_BOTON,
            usuario="intruso",
            id_boton=construir_id_boton(TipoRetroalimentacion.ACERTO, identificador),
        )
    )
    almacen.telefonos["m3"] = "t"
    await procesador.procesar(
        mensaje("m3", TipoMensaje.RESPUESTA_BOTON, id_boton="retro:acerto:basura")
    )

    assert repositorio.retro == {} and len(proveedor.textos) == enviados


async def test_imagenes_con_y_sin_ocr_y_mensaje_sin_telefono() -> None:
    procesador, proveedor, almacen, _ = crear()
    almacen.telefonos["m1"] = "t"
    await procesador.procesar(mensaje("m1", TipoMensaje.IMAGEN, id_imagen="img"))
    assert proveedor.textos[-1][1] == MENSAJE_SIN_OCR

    procesador, proveedor, almacen, repositorio = crear(extractor_imagen=OcrFijo())
    almacen.telefonos["m2"] = "t"
    await procesador.procesar(mensaje("m2", TipoMensaje.IMAGEN, id_imagen="img"))
    assert repositorio.analisis and proveedor.botones

    procesador, proveedor, _, _ = crear()
    await procesador.procesar(mensaje("m3", texto=CADENA))
    assert proveedor.textos == []


async def test_formato_no_concluyente_no_presenta_probabilidad() -> None:
    procesador, _proveedor, almacen, _ = crear()
    almacen.telefonos["m1"] = "t"
    await procesador.procesar(mensaje("m1", texto=CADENA))
    from dataclasses import replace

    from verificador_noticias.dominio.entidades.verificacion import CategoriaVeredicto

    resultado = await procesador.verificador.verificar(CADENA)
    texto = formatear_respuesta_whatsapp(
        replace(resultado, categoria=CategoriaVeredicto.NO_CONCLUYENTE)
    )

    assert "No pude determinarlo" in texto and "Probabilidad" not in texto
    assert len(formatear_respuesta_whatsapp(replace(resultado, razones=("x", "y" * 5000)))) <= 4000


async def test_envio_rechazado_no_marca_el_analisis_como_respondido() -> None:
    procesador, proveedor, almacen, repositorio = crear()

    async def rechazar(telefono: str, texto: str) -> None:
        return None

    proveedor.enviar_texto = rechazar  # type: ignore[method-assign]
    almacen.telefonos["m1"] = "t"
    await procesador.procesar(mensaje("m1", texto=CADENA))

    identificador = next(iter(repositorio.analisis))
    assert not repositorio.analisis[identificador]["enviado"]
    assert proveedor.botones == [] and "u1" not in almacen.ultimo


def test_formato_de_whatsapp_se_convierte_a_markdown_sin_romper_urls() -> None:
    from verificador_noticias.aplicacion.formateo_respuesta import (
        convertir_formato_whatsapp_a_markdown,
    )

    texto = "🔴 *Probablemente FALSA*\n• https://x.pe/a_b_c\n_Herramienta experimental_"

    assert convertir_formato_whatsapp_a_markdown(texto) == (
        "🔴 **Probablemente FALSA**  \n• https://x.pe/a_b_c  \n*Herramienta experimental*"
    )


def test_probabilidad_mostrada_nunca_es_cero_ni_cien() -> None:
    from verificador_noticias.aplicacion.formateo_respuesta import acotar_para_mostrar

    assert f"{acotar_para_mostrar(0.9996):.0%}" == "99%"
    assert f"{acotar_para_mostrar(0.0001):.0%}" == "1%"
    assert acotar_para_mostrar(0.42) == 0.42
