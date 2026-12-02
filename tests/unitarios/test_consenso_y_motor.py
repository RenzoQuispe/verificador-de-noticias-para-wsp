import pytest

from verificador_noticias.dominio.entidades.verificacion import (
    AnalisisEnlace,
    CategoriaVeredicto,
    EstadoConsenso,
    NivelConfianza,
    OrigenResultado,
    PosturaEvidencia,
    PrediccionModelo,
    ResultadoBusqueda,
    ResumenEvidencia,
)
from verificador_noticias.dominio.servicios.consenso import analizar_evidencia, construir_consultas
from verificador_noticias.dominio.servicios.motor_decision import (
    calcular_peso_por_auc,
    combinar_predicciones,
    fusionar_senales,
)
from verificador_noticias.dominio.servicios.validacion_enlaces import CatalogoFuentes

CATALOGO = CatalogoFuentes(
    confiabilidad_por_dominio={"andina.pe": 1.0, "rpp.pe": 1.0, "chequeado.com": 1.0},
    verificadores=frozenset({"chequeado.com"}),
    no_confiables={},
    acortadores=frozenset(),
)
AFIRMACION = "El MINSA confirma toque de queda en Lima desde el lunes"
DISTINTIVAS = ["minsa", "toque", "queda"]


def resultado(titulo: str, url: str, fragmento: str = "") -> ResultadoBusqueda:
    return ResultadoBusqueda(titulo, url, fragmento, "", OrigenResultado.BUSCADOR)


def test_verificador_que_desmiente_contradice() -> None:
    resumen = analizar_evidencia(
        AFIRMACION,
        [
            resultado(
                "Es falso que el MINSA anunció toque de queda en Lima", "https://chequeado.com/a"
            )
        ],
        DISTINTIVAS,
        CATALOGO,
    )

    assert resumen.estado is EstadoConsenso.CONTRADICHA
    assert resumen.evidencias_relevantes[0].postura is PosturaEvidencia.CONTRADICE


def test_medio_confiable_que_reporta_lo_mismo_respalda_y_uno_por_dominio() -> None:
    resultados = [
        resultado("MINSA confirma toque de queda en Lima desde el lunes", "https://andina.pe/1"),
        resultado("MINSA confirma toque de queda en Lima", "https://andina.pe/2"),
        resultado(
            "Toque de queda en Lima: el MINSA confirma la medida desde el lunes", "https://rpp.pe/3"
        ),
    ]

    resumen = analizar_evidencia(AFIRMACION, resultados, DISTINTIVAS, CATALOGO)

    assert resumen.estado is EstadoConsenso.RESPALDADA
    assert [e.dominio for e in resumen.evidencias_relevantes].count("andina.pe") == 1


def test_notas_del_mismo_lugar_sin_el_hecho_no_son_evidencia() -> None:
    resumen = analizar_evidencia(
        AFIRMACION,
        [resultado("Hoy habrá corte de agua en Lima el lunes", "https://andina.pe/x")],
        DISTINTIVAS,
        CATALOGO,
    )

    assert resumen.estado is EstadoConsenso.SIN_COBERTURA
    assert resumen.evidencias_relevantes == ()


def test_desmentido_que_coincide_con_afirmacion_desmentido_la_respalda() -> None:
    afirmacion = "El MINSA desmiente que habrá toque de queda en Lima"
    resumen = analizar_evidencia(
        afirmacion,
        [resultado("MINSA desmiente toque de queda en Lima", "https://andina.pe/1")],
        DISTINTIVAS,
        CATALOGO,
    )

    assert resumen.evidencias_relevantes[0].postura is PosturaEvidencia.RESPALDA


def test_consultas_sin_palabras_repetidas() -> None:
    consultas = construir_consultas(
        ["observatorio", "turistico", "nacional", "gobierno"],
        ["Observatorio Turístico Nacional"],
        "",
    )

    assert consultas[0] == "Observatorio Turístico Nacional gobierno"
    assert consultas[1].endswith(" falso")


def prediccion(probabilidad: float, umbral: float = 0.5, peso: float = 1.0) -> PrediccionModelo:
    return PrediccionModelo("m", probabilidad, umbral, peso)


def test_combinacion_centrada_en_el_umbral_de_cada_modelo_y_peso_por_auc() -> None:
    assert combinar_predicciones([prediccion(0.4, umbral=0.4)]) == pytest.approx(0.5)
    assert combinar_predicciones([prediccion(0.9, peso=0.0)]) == 0.5
    assert combinar_predicciones([prediccion(0.9), prediccion(0.1, peso=0.0)]) == pytest.approx(0.9)
    assert calcular_peso_por_auc(0.52) == pytest.approx(0.02) and calcular_peso_por_auc(0.4) == 0.0


def resumen(
    estado: EstadoConsenso, respaldo: float = 0.0, contradiccion: float = 0.0
) -> ResumenEvidencia:
    return ResumenEvidencia(estado, respaldo, contradiccion, ())


def test_contradiccion_fuerte_vuelve_falsa_una_senal_neutra() -> None:
    decision = fusionar_senales(
        [prediccion(0.5)], resumen(EstadoConsenso.CONTRADICHA, contradiccion=1.5), []
    )

    assert decision.categoria is CategoriaVeredicto.PROBABLEMENTE_FALSA


def test_respaldo_fuerte_corrige_a_los_modelos() -> None:
    decision = fusionar_senales(
        [prediccion(0.66)], resumen(EstadoConsenso.RESPALDADA, respaldo=1.3), []
    )

    assert decision.categoria is CategoriaVeredicto.PROBABLEMENTE_VERDADERA


def test_suplantacion_de_dominio_empuja_hacia_falsa() -> None:
    enlace = AnalisisEnlace(
        "u", "elcomercio-pe.com", False, False, "elcomercio.pe", False, None, None, ("imita",)
    )
    sin_enlace = fusionar_senales([prediccion(0.5)], resumen(EstadoConsenso.SIN_COBERTURA), [])
    con_enlace = fusionar_senales(
        [prediccion(0.5)], resumen(EstadoConsenso.SIN_COBERTURA), [enlace]
    )

    assert con_enlace.probabilidad_falsa > sin_enlace.probabilidad_falsa
    assert con_enlace.categoria is CategoriaVeredicto.PROBABLEMENTE_FALSA


def test_confianza_alta_requiere_evidencia_y_acuerdo_de_modelos() -> None:
    sin_evidencia = fusionar_senales(
        [prediccion(0.97)] * 3, resumen(EstadoConsenso.SIN_COBERTURA), []
    )
    con_evidencia = fusionar_senales(
        [prediccion(0.97)] * 3, resumen(EstadoConsenso.CONTRADICHA, contradiccion=1.0), []
    )

    assert sin_evidencia.nivel_confianza is not NivelConfianza.ALTA
    assert con_evidencia.nivel_confianza is NivelConfianza.ALTA
    assert any("No se encontró cobertura" in razon for razon in sin_evidencia.razones)


def test_negacion_de_desmentido_no_contradice() -> None:
    resumen_negado = analizar_evidencia(
        AFIRMACION,
        [
            resultado(
                "No es falso: el MINSA confirmó el toque de queda en Lima",
                "https://chequeado.com/a",
            )
        ],
        DISTINTIVAS,
        CATALOGO,
    )

    assert resumen_negado.evidencias_relevantes[0].postura is PosturaEvidencia.RESPALDA


def test_negacion_directa_del_hecho_contradice() -> None:
    afirmacion = "El agua de mar cura el cáncer, lo confirmó la OMS"
    resumen = analizar_evidencia(
        afirmacion,
        [resultado("El agua de mar no cura ni frena el cáncer", "https://andina.pe/a")],
        ["agua", "cura", "cancer", "mar"],
        CATALOGO,
    )

    assert resumen.evidencias_relevantes[0].postura is PosturaEvidencia.CONTRADICE


def test_verificador_sin_calificacion_explicita_se_toma_como_desmentido() -> None:
    resumen = analizar_evidencia(
        AFIRMACION,
        [
            resultado(
                "Lo que sabemos del supuesto toque de queda del MINSA en Lima",
                "https://chequeado.com/b",
            )
        ],
        DISTINTIVAS,
        CATALOGO,
    )

    assert resumen.evidencias_relevantes[0].postura is PosturaEvidencia.CONTRADICE
