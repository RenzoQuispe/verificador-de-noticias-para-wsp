from dataclasses import replace
from datetime import UTC, date, datetime

import numpy as np

from verificador_noticias.aplicacion.casos_uso.verificar_afirmacion import (
    ClasificadorPonderado,
    VerificadorAfirmaciones,
)
from verificador_noticias.dominio.entidades.verificacion import (
    CategoriaVeredicto,
    EstadoConsenso,
    OrigenResultado,
    ResultadoBusqueda,
)
from verificador_noticias.dominio.puertos.verificacion import RegistroCache
from verificador_noticias.dominio.servicios.validacion_enlaces import CatalogoFuentes
from verificador_noticias.infraestructura.persistencia.serializacion import (
    diccionario_a_resultado,
    resultado_a_diccionario,
)

AHORA = datetime(2026, 12, 2, 12, tzinfo=UTC)
CATALOGO = CatalogoFuentes(
    {"chequeado.com": 1.0, "elcomercio.pe": 1.0}, frozenset({"chequeado.com"}), {}, frozenset()
)
CADENA = (
    "URGENTE: el MTC anuncia que desde el lunes se prohíbe circular en mototaxi en todo Lima. "
    "Las multas serán de 1200 soles. Más detalles en https://elcomercio-pe.com/nota"
)


class ClasificadorFijo:
    def __init__(self, nombre: str, probabilidad: float) -> None:
        self.nombre, self.umbral, self.probabilidad = nombre, 0.5, probabilidad

    def predecir(self, textos: list[str]) -> list[float]:
        return [self.probabilidad for _ in textos]


class BuscadorFijo:
    def __init__(self, resultados: list[ResultadoBusqueda]) -> None:
        self.resultados, self.consultas = resultados, []

    async def buscar(self, consulta: str, maximo_resultados: int) -> list[ResultadoBusqueda]:
        self.consultas.append(consulta)
        return self.resultados


class RssFijo:
    def __init__(self, entradas: list[ResultadoBusqueda]) -> None:
        self.entradas = entradas

    async def obtener_entradas(self) -> list[ResultadoBusqueda]:
        return self.entradas


class AntiguedadFija:
    async def consultar(self, dominio: str) -> tuple[date | None, str | None]:
        return date(2026, 11, 25), "rdap"


class RepositorioEnMemoria:
    def __init__(self) -> None:
        self.registros: dict[str, tuple[RegistroCache, list[float]]] = {}

    async def buscar_por_huella(self, huella_texto: str, ahora: datetime) -> RegistroCache | None:
        for registro, _ in self.registros.values():
            if registro.huella_texto == huella_texto and registro.vigente_hasta > ahora:
                return registro
        return None

    async def buscar_similares(self, vector, version_representacion, ahora, cantidad):
        candidatos = [
            (registro, float(np.dot(vector, guardado)))
            for registro, guardado in self.registros.values()
            if registro.vigente_hasta > ahora
        ]
        return sorted(candidatos, key=lambda par: par[1], reverse=True)[:cantidad]

    async def guardar(self, registro: RegistroCache, vector: list[float]) -> None:
        self.registros[registro.identificador] = (registro, vector)

    async def registrar_recurrencia(self, identificador: str, ahora: datetime) -> int:
        registro, vector = self.registros[identificador]
        actualizado = replace(registro, recurrencias=registro.recurrencias + 1)
        self.registros[identificador] = (actualizado, vector)
        return actualizado.recurrencias


def crear_verificador(**dependencias) -> VerificadorAfirmaciones:
    return VerificadorAfirmaciones(
        clasificadores=[ClasificadorPonderado(ClasificadorFijo("modelo", 0.6), 0.3)],
        catalogo=CATALOGO,
        reloj=lambda: AHORA,
        **dependencias,
    )


async def test_flujo_completo_con_desmentido_y_enlace_sospechoso() -> None:
    desmentido = ResultadoBusqueda(
        "Es falso que el MTC prohíba circular en mototaxi en Lima",
        "https://chequeado.com/x",
        "La cadena es falsa.",
        "Chequeado",
        OrigenResultado.BUSCADOR,
    )
    buscador = BuscadorFijo([desmentido])
    verificador = crear_verificador(
        buscador=buscador, lector_rss=RssFijo([]), consultor_antiguedad=AntiguedadFija()
    )

    resultado = await verificador.verificar(CADENA)

    assert resultado.categoria is CategoriaVeredicto.PROBABLEMENTE_FALSA
    assert resultado.resumen_evidencia.estado is EstadoConsenso.CONTRADICHA
    assert resultado.analisis_enlaces[0].suplanta_a == "elcomercio.pe"
    assert any("reciente" in alerta for alerta in resultado.analisis_enlaces[0].alertas)
    assert resultado.fuentes == ("https://chequeado.com/x",)
    assert len(buscador.consultas) == 2


async def test_sin_dependencias_externas_usa_solo_la_senal_linguistica() -> None:
    resultado = await crear_verificador().verificar(
        "Mañana habrá clases normales en todos los colegios"
    )

    assert resultado.resumen_evidencia.estado is EstadoConsenso.SIN_COBERTURA
    assert resultado.analisis_enlaces == ()
    assert 0.0 < resultado.probabilidad_falsa < 1.0


async def test_rss_antiguos_se_descartan_pero_resultados_de_busqueda_no() -> None:
    antiguo_rss = ResultadoBusqueda(
        "Es falso que el MTC prohíba circular en mototaxi",
        "https://chequeado.com/rss",
        "falso",
        "Chequeado",
        OrigenResultado.RSS,
        datetime(2025, 1, 1, tzinfo=UTC),
    )
    verificador = crear_verificador(lector_rss=RssFijo([antiguo_rss]))

    resultado = await verificador.verificar(CADENA)

    assert resultado.resumen_evidencia.estado is EstadoConsenso.SIN_COBERTURA


async def test_cache_reutiliza_cadena_exacta_y_reenviada_pero_no_otra_noticia() -> None:
    repositorio = RepositorioEnMemoria()
    verificador = crear_verificador(repositorio_cache=repositorio)

    primera = await verificador.verificar(CADENA)
    repetida = await verificador.verificar(CADENA)
    reenviada = await verificador.verificar("😡 reenviado: " + CADENA.lower() + " 🙏")
    sin_enlace = await verificador.verificar("😡 reenviado: " + CADENA.lower()[:140])
    distinta = await verificador.verificar(
        "El MTC desmintió que se vaya a prohibir circular en mototaxi en Lima"
    )

    assert not primera.desde_cache
    assert repetida.desde_cache and repetida.similitud_cache == 1.0 and repetida.recurrencias == 1
    assert reenviada.desde_cache and reenviada.recurrencias == 2
    # Sin el enlace sospechoso, las alertas del original no aplican: se analiza de nuevo.
    assert not sin_enlace.desde_cache
    assert not distinta.desde_cache


async def test_serializacion_ida_y_vuelta_conserva_el_resultado() -> None:
    desmentido = ResultadoBusqueda(
        "Es falso que el MTC prohíba circular en mototaxi",
        "https://chequeado.com/x",
        "falso",
        "Chequeado",
        OrigenResultado.BUSCADOR,
        datetime(2026, 12, 1, tzinfo=UTC),
    )
    resultado = await crear_verificador(buscador=BuscadorFijo([desmentido])).verificar(CADENA)

    assert diccionario_a_resultado(resultado_a_diccionario(resultado)) == resultado


async def test_cache_no_reutiliza_si_cambia_el_enlace_o_la_version() -> None:
    repositorio = RepositorioEnMemoria()
    verificador = crear_verificador(repositorio_cache=repositorio)
    await verificador.verificar(CADENA)

    otro_enlace = await verificador.verificar(CADENA.replace("elcomercio-pe.com", "elcomercio.pe"))
    assert not otro_enlace.desde_cache

    for identificador, (registro, vector) in list(repositorio.registros.items()):
        antiguo = replace(
            registro, resultado=replace(registro.resultado, version_verificador="fase3")
        )
        repositorio.registros[identificador] = (antiguo, vector)
    assert not (await verificador.verificar(CADENA)).desde_cache


async def test_texto_enorme_se_trunca() -> None:
    resultado = await crear_verificador().verificar("palabra " * 50_000)

    assert 0.0 < resultado.probabilidad_falsa < 1.0
