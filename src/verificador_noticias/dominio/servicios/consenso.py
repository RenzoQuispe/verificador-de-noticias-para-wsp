"""Análisis de la evidencia externa: relevancia, postura de cada fuente y consenso.

La postura se decide con señales léxicas explícitas, no con un modelo de inferencia: un
verificador o medio que usa términos de desmentido ("falso", "bulo", "desmiente") sobre un tema
muy similar contradice la afirmación; un medio confiable que la reporta sin desmentirla la
respalda. Si la propia afirmación es un desmentido, las señales se invierten.
"""

import re
from dataclasses import dataclass

from verificador_noticias.dominio.entidades.verificacion import (
    EstadoConsenso,
    Evidencia,
    PosturaEvidencia,
    ResultadoBusqueda,
    ResumenEvidencia,
)
from verificador_noticias.dominio.servicios.validacion_enlaces import (
    CatalogoFuentes,
    extraer_partes_dominio,
)
from verificador_noticias.procesamiento_texto.similitud import (
    extraer_palabras,
    similitud_coseno_palabras,
)

MARCADORES_DESMENTIDO = (
    "es falso",
    "falso",
    "falsa",
    "bulo",
    "desmiente",
    "desmintio",
    "desmienten",
    "no es cierto",
    "no es verdad",
    "enganoso",
    "enganosa",
    "fake",
    "desinformacion",
    "sin evidencia",
    "no existe",
    "es mentira",
    "estafa",
    "alerta de estafa",
    "no hay pruebas",
    "inexacto",
    "sacado de contexto",
    "montaje",
    "fotomontaje",
    "manipulado",
)
MARCADORES_CONFIRMACION_VERIFICADOR = (
    "es verdadero",
    "verdadero",
    "es cierto",
    "confirmado",
    "es real",
)
# Negaciones de un desmentido: "no es falso" confirma en lugar de desmentir.
MARCADORES_DESMENTIDO_NEGADO = (
    "no es falso",
    "no es falsa",
    "no es mentira",
    "no es un bulo",
    "no es fake",
)
PATRON_PALABRA = re.compile(r"\w+")


@dataclass(frozen=True)
class ParametrosConsenso:
    similitud_minima_relevancia: float = 0.35
    # Fracción mínima de palabras distintivas presentes; evita que términos genéricos como el
    # nombre de la ciudad vuelvan "relevante" cualquier nota del mismo lugar.
    cobertura_minima_distintivas: float = 0.5
    similitud_minima_respaldo: float = 0.45
    multiplicador_verificador: float = 1.5
    umbral_contradiccion: float = 0.5
    umbral_respaldo: float = 0.8
    maximo_evidencias: int = 8


def _normalizar(texto: str) -> str:
    return " ".join(extraer_palabras(texto))


def _contiene_alguno(texto_normalizado: str, marcadores: tuple[str, ...]) -> bool:
    return any(re.search(rf"(?<!\w){re.escape(m)}(?!\w)", texto_normalizado) for m in marcadores)


LONGITUD_RAIZ = 5
MAXIMO_PALABRAS_COBERTURA = 5


def raiz_aproximada(palabra: str) -> str:
    """Truncado a 5 letras: une variantes como prohíbe/prohíba/prohibirá o circular/circulación."""
    return palabra[:LONGITUD_RAIZ] if len(palabra) > LONGITUD_RAIZ else palabra


def calcular_cobertura(resultado: ResultadoBusqueda, palabras: list[str]) -> float:
    """Fracción de las palabras más importantes (las primeras) presentes en la evidencia."""
    principales = palabras[:MAXIMO_PALABRAS_COBERTURA]
    if not principales:
        return 0.0
    raices_resultado = {
        raiz_aproximada(p) for p in extraer_palabras(f"{resultado.titulo} {resultado.fragmento}")
    }
    return sum(raiz_aproximada(palabra) in raices_resultado for palabra in principales) / len(
        principales
    )


def calcular_similitud(
    afirmacion: str,
    resultado: ResultadoBusqueda,
    palabras_distintivas: list[str],
    palabras_ignoradas: frozenset[str] = frozenset(),
) -> float:
    """Mitad coseno de palabras con contenido, mitad cobertura de las palabras distintivas."""
    texto_resultado = f"{resultado.titulo} {resultado.fragmento}"
    coseno = similitud_coseno_palabras(afirmacion, texto_resultado, palabras_ignoradas)
    if not palabras_distintivas:
        return coseno
    return 0.5 * coseno + 0.5 * calcular_cobertura(resultado, palabras_distintivas)


def niega_la_afirmacion(
    texto_resultado_normalizado: str, afirmacion_normalizada: str, palabras_distintivas: list[str]
) -> bool:
    """La fuente niega un término central que la afirmación sostiene: "no cura" frente a "cura"."""
    for palabra in palabras_distintivas:
        raiz = re.escape(raiz_aproximada(palabra))
        negacion = rf"(?<!\w)(?:no|nunca|jamas|tampoco)\s+(?:\w+\s+)?{raiz}\w*"
        if re.search(negacion, texto_resultado_normalizado) and not re.search(
            negacion, afirmacion_normalizada
        ):
            return True
    return False


def determinar_postura(
    afirmacion_es_desmentido: bool,
    texto_resultado_normalizado: str,
    similitud: float,
    confiabilidad: float,
    es_verificador: bool,
    parametros: ParametrosConsenso,
    niega_afirmacion: bool = False,
) -> PosturaEvidencia:
    desmentido_negado = _contiene_alguno(texto_resultado_normalizado, MARCADORES_DESMENTIDO_NEGADO)
    desmiente = not desmentido_negado and (
        niega_afirmacion or _contiene_alguno(texto_resultado_normalizado, MARCADORES_DESMENTIDO)
    )
    confirma_verificador = desmentido_negado or (
        es_verificador
        and _contiene_alguno(texto_resultado_normalizado, MARCADORES_CONFIRMACION_VERIFICADOR)
    )
    if desmiente and not confirma_verificador:
        # Un desmentido que coincide con una afirmación que ya es un desmentido la respalda.
        return (
            PosturaEvidencia.RESPALDA if afirmacion_es_desmentido else PosturaEvidencia.CONTRADICE
        )
    if confirma_verificador:
        return PosturaEvidencia.RESPALDA
    if es_verificador:
        # Los verificadores publican sobre todo desmentidos: si tratan el mismo tema sin calificarlo
        # explícitamente como verdadero, se interpreta como desmentido.
        return (
            PosturaEvidencia.RESPALDA if afirmacion_es_desmentido else PosturaEvidencia.CONTRADICE
        )
    if similitud >= parametros.similitud_minima_respaldo and confiabilidad >= 0.7:
        return PosturaEvidencia.RESPALDA
    return PosturaEvidencia.MENCIONA


def analizar_evidencia(
    afirmacion: str,
    resultados: list[ResultadoBusqueda],
    palabras_distintivas: list[str],
    catalogo: CatalogoFuentes,
    consultas: tuple[str, ...] = (),
    parametros: ParametrosConsenso = ParametrosConsenso(),
    palabras_ignoradas: frozenset[str] = frozenset(),
) -> ResumenEvidencia:
    afirmacion_normalizada = _normalizar(afirmacion)
    afirmacion_es_desmentido = _contiene_alguno(afirmacion_normalizada, MARCADORES_DESMENTIDO)
    exigir_cobertura = len(palabras_distintivas) >= 2
    mejores_por_dominio: dict[str, Evidencia] = {}
    for resultado in resultados:
        if exigir_cobertura and (
            calcular_cobertura(resultado, palabras_distintivas)
            < parametros.cobertura_minima_distintivas
        ):
            continue
        similitud = calcular_similitud(
            afirmacion, resultado, palabras_distintivas, palabras_ignoradas
        )
        if similitud < parametros.similitud_minima_relevancia:
            continue
        dominio = extraer_partes_dominio(resultado.url).registrado
        confiabilidad = catalogo.confiabilidad(dominio)
        es_verificador = catalogo.es_verificador(dominio)
        texto_resultado = _normalizar(f"{resultado.titulo} {resultado.fragmento}")
        postura = determinar_postura(
            afirmacion_es_desmentido,
            texto_resultado,
            similitud,
            confiabilidad,
            es_verificador,
            parametros,
            niega_la_afirmacion(texto_resultado, afirmacion_normalizada, palabras_distintivas),
        )
        evidencia = Evidencia(resultado, dominio, similitud, postura, confiabilidad, es_verificador)
        # Una evidencia por dominio: varias notas del mismo medio no son fuentes independientes.
        actual = mejores_por_dominio.get(dominio)
        if actual is None or evidencia.similitud > actual.similitud:
            mejores_por_dominio[dominio] = evidencia

    evidencias = sorted(mejores_por_dominio.values(), key=lambda e: e.similitud, reverse=True)[
        : parametros.maximo_evidencias
    ]
    respaldo = sum(
        e.confiabilidad_fuente * e.similitud
        for e in evidencias
        if e.postura is PosturaEvidencia.RESPALDA
    )
    contradiccion = sum(
        e.confiabilidad_fuente
        * e.similitud
        * (parametros.multiplicador_verificador if e.es_verificador else 1.0)
        for e in evidencias
        if e.postura is PosturaEvidencia.CONTRADICE
    )
    hay_contradiccion = contradiccion >= parametros.umbral_contradiccion
    hay_respaldo = respaldo >= parametros.umbral_respaldo
    if hay_contradiccion and hay_respaldo:
        estado = EstadoConsenso.EN_DISPUTA
    elif hay_contradiccion:
        estado = EstadoConsenso.CONTRADICHA
    elif hay_respaldo:
        estado = EstadoConsenso.RESPALDADA
    else:
        estado = EstadoConsenso.SIN_COBERTURA
    return ResumenEvidencia(
        estado=estado,
        puntaje_respaldo=respaldo,
        puntaje_contradiccion=contradiccion,
        evidencias_relevantes=tuple(evidencias),
        consultas_realizadas=consultas,
    )


def construir_consultas(
    palabras_clave: list[str], entidades: list[str], texto: str
) -> tuple[str, ...]:
    """Consulta principal (entidades y palabras clave sin repetir) y otra para desmentidos."""
    terminos: list[str] = []
    palabras_usadas: set[str] = set()
    for entidad in entidades[:2]:
        palabras_entidad = set(extraer_palabras(entidad))
        if not palabras_entidad <= palabras_usadas:
            terminos.append(entidad)
            palabras_usadas |= palabras_entidad
    terminos += [palabra for palabra in palabras_clave if palabra not in palabras_usadas][:5]
    if not terminos:
        terminos = PATRON_PALABRA.findall(texto)[:6]
    principal = " ".join(terminos)
    return (principal, f"{principal} falso") if principal else ()
