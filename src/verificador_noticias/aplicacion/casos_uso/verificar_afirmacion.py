"""Caso de uso: verificar una afirmación o noticia de punta a punta.

Flujo:
    1. Caché de cadenas repetidas: huella exacta y, si no, vecino por vector confirmado por
       contención de secuencias de palabras. Si hay un veredicto vigente, se devuelve al instante.
    2. Señal lingüística: cada clasificador entrenado estima la probabilidad de falsedad.
    3. Contexto: palabras clave y entidades, búsqueda de noticias y lectura de RSS en paralelo.
    4. Enlaces del mensaje: confiabilidad, suplantación y antigüedad del dominio.
    5. Consenso de la evidencia y fusión de todas las señales en un veredicto explicable.
    6. El resultado se guarda en el caché con una vigencia que depende del veredicto.

Todas las dependencias externas son puertos opcionales: sin buscador, RSS o caché, el caso de
uso sigue funcionando con las señales disponibles (útil en pruebas y sin conexión).
"""

import asyncio
import logging
import uuid
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta

from verificador_noticias.dominio.entidades.verificacion import (
    AnalisisEnlace,
    OrigenResultado,
    PosturaEvidencia,
    PrediccionModelo,
    ResultadoAnalisis,
    ResultadoBusqueda,
    TerminoInfluyente,
)
from verificador_noticias.dominio.puertos.verificacion import (
    BuscadorNoticias,
    ClasificadorTexto,
    ConsultorAntiguedadDominio,
    ExplicadorTexto,
    LectorFuentesRss,
    RegistroCache,
    RepositorioCacheVerificaciones,
)
from verificador_noticias.dominio.servicios.consenso import analizar_evidencia, construir_consultas
from verificador_noticias.dominio.servicios.motor_decision import fusionar_senales
from verificador_noticias.dominio.servicios.politica_cache import calcular_vigencia, es_reutilizable
from verificador_noticias.dominio.servicios.validacion_enlaces import (
    CatalogoFuentes,
    analizar_enlace,
    extraer_partes_dominio,
)
from verificador_noticias.procesamiento_texto.extraccion_entidades import (
    cargar_listas_entidades,
    extraer_entidades,
)
from verificador_noticias.procesamiento_texto.representacion_cache import (
    LONGITUD_MAXIMA_CARACTERES,
    UMBRAL_CONTENCION_CONFIRMACION,
    UMBRAL_SIMILITUD_CANDIDATO,
    VERSION_REPRESENTACION,
    vectorizar_para_cache,
)
from verificador_noticias.procesamiento_texto.similitud import (
    calcular_contencion,
    calcular_huella_texto,
    normalizar_para_comparar,
)

registrador = logging.getLogger(__name__)

VERSION_VERIFICADOR = "fase4-v2"
# WhatsApp admite hasta 65 536 caracteres; una noticia o cadena cabe holgadamente en 10 000.
LONGITUD_MAXIMA_ENTRADA = 10_000


@dataclass(frozen=True)
class ConfiguracionVerificador:
    maximo_resultados_por_consulta: int = 8
    maximo_enlaces_analizados: int = 3
    cantidad_terminos_influyentes: int = 6
    cantidad_candidatos_cache: int = 3
    segundos_limite_contexto: float = 25.0
    # Solo se comparan entradas RSS recientes: una nota de hace meses no confirma una cadena nueva.
    dias_antiguedad_maxima_rss: int = 30


def _es_reciente(resultado: ResultadoBusqueda, limite: datetime) -> bool:
    """El límite solo aplica a los RSS (flujo general de noticias). Los resultados del buscador
    responden a la consulta y se conservan aunque sean antiguos: un desmentido de hace un año es
    justo la evidencia que importa ante una cadena que vuelve a circular."""
    fecha = resultado.fecha_publicacion
    if resultado.origen is not OrigenResultado.RSS or fecha is None:
        return True
    # Algunas fuentes publican fechas sin zona horaria: se interpretan como UTC.
    return (fecha if fecha.tzinfo else fecha.replace(tzinfo=UTC)) >= limite


@dataclass(frozen=True)
class ClasificadorPonderado:
    clasificador: ClasificadorTexto
    peso: float


class VerificadorAfirmaciones:
    def __init__(
        self,
        clasificadores: list[ClasificadorPonderado],
        catalogo: CatalogoFuentes,
        explicadores: list[ExplicadorTexto] | None = None,
        buscador: BuscadorNoticias | None = None,
        lector_rss: LectorFuentesRss | None = None,
        consultor_antiguedad: ConsultorAntiguedadDominio | None = None,
        repositorio_cache: RepositorioCacheVerificaciones | None = None,
        configuracion: ConfiguracionVerificador = ConfiguracionVerificador(),
        reloj: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.clasificadores = clasificadores
        self.catalogo = catalogo
        self.explicadores = explicadores or []
        self.buscador = buscador
        self.lector_rss = lector_rss
        self.consultor_antiguedad = consultor_antiguedad
        self.repositorio_cache = repositorio_cache
        self.configuracion = configuracion
        self.reloj = reloj

    def _es_compatible(self, registro: RegistroCache, texto: str) -> bool:
        """Un veredicto en caché solo sirve si lo produjo esta versión del verificador y si el
        mensaje enlaza a los mismos dominios: los enlaces se normalizan a <url> en la comparación
        de texto, así que dos cadenas casi iguales con enlaces distintos no son la misma."""
        if registro.resultado.version_verificador != VERSION_VERIFICADOR:
            return False
        dominios_mensaje = {
            extraer_partes_dominio(url).registrado
            for url in extraer_entidades(texto).urls[: self.configuracion.maximo_enlaces_analizados]
        }
        dominios_registro = {
            enlace.dominio_registrado for enlace in registro.resultado.analisis_enlaces
        }
        return dominios_mensaje == dominios_registro

    async def _buscar_en_cache(self, texto: str, ahora: datetime) -> ResultadoAnalisis | None:
        if self.repositorio_cache is None:
            return None
        registro = await self.repositorio_cache.buscar_por_huella(
            calcular_huella_texto(texto), ahora
        )
        similitud = 1.0
        if registro is not None and not self._es_compatible(registro, texto):
            registro = None
        if registro is None:
            candidatos = await self.repositorio_cache.buscar_similares(
                vectorizar_para_cache(texto).tolist(),
                VERSION_REPRESENTACION,
                ahora,
                self.configuracion.cantidad_candidatos_cache,
            )
            for candidato, similitud_candidato in candidatos:
                if not self._es_compatible(candidato, texto):
                    continue
                contencion = calcular_contencion(texto, candidato.texto_normalizado)
                if es_reutilizable(
                    similitud_candidato,
                    contencion,
                    UMBRAL_SIMILITUD_CANDIDATO,
                    UMBRAL_CONTENCION_CONFIRMACION,
                ):
                    registro, similitud = candidato, similitud_candidato
                    break
        if registro is None:
            return None
        recurrencias = await self.repositorio_cache.registrar_recurrencia(
            registro.identificador, ahora
        )
        registrador.info(
            "Veredicto reutilizado del caché (similitud %.3f, %d recurrencias)",
            similitud,
            recurrencias,
        )
        return replace(
            registro.resultado,
            desde_cache=True,
            similitud_cache=similitud,
            recurrencias=recurrencias,
        )

    async def _predecir(self, texto: str) -> list[PrediccionModelo]:
        def ejecutar() -> list[PrediccionModelo]:
            return [
                PrediccionModelo(
                    nombre=ponderado.clasificador.nombre,
                    probabilidad_falsa=ponderado.clasificador.predecir([texto])[0],
                    umbral=ponderado.clasificador.umbral,
                    peso=ponderado.peso,
                )
                for ponderado in self.clasificadores
            ]

        # La inferencia usa CPU: se ejecuta en un hilo para no bloquear el bucle de eventos.
        return await asyncio.to_thread(ejecutar)

    async def _recopilar_resultados(
        self, consultas: tuple[str, ...], ahora: datetime
    ) -> list[ResultadoBusqueda]:
        tareas = []
        if self.buscador is not None:
            tareas += [
                self.buscador.buscar(consulta, self.configuracion.maximo_resultados_por_consulta)
                for consulta in consultas
            ]
        if self.lector_rss is not None:
            tareas.append(self.lector_rss.obtener_entradas())
        if not tareas:
            return []
        try:
            listas = await asyncio.wait_for(
                asyncio.gather(*tareas, return_exceptions=True),
                self.configuracion.segundos_limite_contexto,
            )
        except TimeoutError:
            registrador.warning("La búsqueda de contexto superó el tiempo límite")
            return []
        limite_rss = ahora - timedelta(days=self.configuracion.dias_antiguedad_maxima_rss)
        resultados: list[ResultadoBusqueda] = []
        for lista in listas:
            if isinstance(lista, BaseException):
                registrador.warning("Una fuente de contexto falló: %s", lista)
                continue
            resultados += [resultado for resultado in lista if _es_reciente(resultado, limite_rss)]
        return resultados

    async def _analizar_enlaces(self, urls: list[str], ahora: datetime) -> list[AnalisisEnlace]:
        analisis = []
        for url in urls[: self.configuracion.maximo_enlaces_analizados]:
            fecha_creacion, fuente = None, None
            if self.consultor_antiguedad is not None:
                dominio = extraer_partes_dominio(url).registrado
                fecha_creacion, fuente = await self.consultor_antiguedad.consultar(dominio)
            analisis.append(
                analizar_enlace(url, self.catalogo, fecha_creacion, fuente, ahora.date())
            )
        return analisis

    def _explicar(self, texto: str) -> list[TerminoInfluyente]:
        terminos: list[TerminoInfluyente] = []
        for explicador in self.explicadores:
            try:
                terminos += explicador.explicar(
                    texto, self.configuracion.cantidad_terminos_influyentes
                )
            except Exception as error:
                registrador.warning("No se pudo generar la explicación: %s", error)
        return terminos

    async def verificar(self, texto: str) -> ResultadoAnalisis:
        if len(texto) > LONGITUD_MAXIMA_ENTRADA:
            # Acota el costo de extracción, búsqueda e inferencia ante mensajes enormes.
            registrador.warning(
                "Texto de %d caracteres truncado a %d", len(texto), LONGITUD_MAXIMA_ENTRADA
            )
            texto = texto[:LONGITUD_MAXIMA_ENTRADA]
        ahora = self.reloj()
        en_cache = await self._buscar_en_cache(texto, ahora)
        if en_cache is not None:
            return en_cache

        entidades = extraer_entidades(texto)
        consultas = construir_consultas(
            entidades.palabras_clave, entidades.personas + entidades.instituciones, texto
        )
        predicciones, resultados, enlaces = await asyncio.gather(
            self._predecir(texto),
            self._recopilar_resultados(consultas, ahora),
            self._analizar_enlaces(entidades.urls, ahora),
        )
        resumen = analizar_evidencia(
            texto,
            resultados,
            entidades.palabras_distintivas,
            self.catalogo,
            consultas,
            palabras_ignoradas=cargar_listas_entidades().palabras_vacias,
        )
        decision = fusionar_senales(predicciones, resumen, enlaces)
        fuentes = tuple(
            evidencia.resultado.url
            for evidencia in resumen.evidencias_relevantes
            if evidencia.postura is not PosturaEvidencia.MENCIONA
        )[:5]
        resultado = ResultadoAnalisis(
            categoria=decision.categoria,
            probabilidad_falsa=decision.probabilidad_falsa,
            nivel_confianza=decision.nivel_confianza,
            probabilidad_linguistica=decision.probabilidad_linguistica,
            predicciones=tuple(predicciones),
            resumen_evidencia=resumen,
            analisis_enlaces=tuple(enlaces),
            terminos_influyentes=tuple(await asyncio.to_thread(self._explicar, texto)),
            razones=decision.razones,
            version_verificador=VERSION_VERIFICADOR,
            generado_en=ahora,
            fuentes=fuentes,
        )
        if self.repositorio_cache is not None:
            await self.repositorio_cache.guardar(
                RegistroCache(
                    identificador=str(uuid.uuid4()),
                    huella_texto=calcular_huella_texto(texto),
                    texto_normalizado=normalizar_para_comparar(texto)[:LONGITUD_MAXIMA_CARACTERES],
                    resultado=resultado,
                    version_representacion=VERSION_REPRESENTACION,
                    creado_en=ahora,
                    vigente_hasta=calcular_vigencia(
                        resultado.categoria,
                        ahora,
                        con_cobertura=resultado.resumen_evidencia.hay_contexto_suficiente,
                    ),
                    recurrencias=0,
                ),
                vectorizar_para_cache(texto).tolist(),
            )
        return resultado
