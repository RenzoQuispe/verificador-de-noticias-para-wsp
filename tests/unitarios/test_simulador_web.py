"""Pruebas unitarias del simulador web tipo WhatsApp."""

from datetime import UTC, datetime
from pathlib import Path

from fastapi.testclient import TestClient

from verificador_noticias.configuracion.ajustes import Ajustes
from verificador_noticias.dominio.entidades.verificacion import (
    CategoriaVeredicto,
    EstadoConsenso,
    NivelConfianza,
    PrediccionModelo,
    ResultadoAnalisis,
    ResumenEvidencia,
)
from verificador_noticias.inferencia.gatekeeper import DecisionGatekeeper, ResultadoGatekeeper
from verificador_noticias.puntos_entrada.demo.simulador_web import crear_aplicacion_simulador


class _GatekeeperFalso:
    def clasificar(self, texto: str) -> ResultadoGatekeeper:
        if "hola" in texto.lower():
            return ResultadoGatekeeper(
                DecisionGatekeeper.NO_VERIFICABLE, 0.1, "parece charla o mensaje comercial"
            )
        return ResultadoGatekeeper(
            DecisionGatekeeper.VERIFICABLE, 0.9, "contiene una afirmación verificable"
        )


class _VerificadorFalso:
    def __init__(self, modelo_id: str) -> None:
        self.modelo_id = modelo_id

    async def verificar(self, texto: str) -> ResultadoAnalisis:
        return ResultadoAnalisis(
            categoria=CategoriaVeredicto.PROBABLEMENTE_FALSA,
            probabilidad_falsa=0.88,
            probabilidad_linguistica=0.88,
            nivel_confianza=NivelConfianza.ALTA,
            resumen_evidencia=ResumenEvidencia(
                estado=EstadoConsenso.SIN_COBERTURA,
                puntaje_respaldo=0.0,
                puntaje_contradiccion=0.0,
                evidencias_relevantes=(),
            ),
            predicciones=(
                PrediccionModelo(
                    nombre=self.modelo_id,
                    probabilidad_falsa=0.88,
                    umbral=0.5,
                    peso=1.0,
                ),
            ),
            razones=("Señal de prueba unitaria.",),
            analisis_enlaces=(),
            terminos_influyentes=(),
            generado_en=datetime.now(UTC),
            version_verificador="test",
        )


class _MotorSimuladorFalso:
    def __init__(self) -> None:
        self.gatekeeper = _GatekeeperFalso()
        self.predictores = {"linea_base_tfidf": object(), "rama_a_bigru": object()}
        self.extractor_ocr = None

    def construir_verificador_para_modo(self, modelo_id: str, con_red: bool) -> _VerificadorFalso:
        assert isinstance(con_red, bool)
        return _VerificadorFalso(modelo_id)

    async def cerrar(self) -> None:
        return None


def _cliente_prueba(tmp_path: Path) -> TestClient:
    ajustes = Ajustes()
    ajustes.aprendizaje.directorio_artefactos = tmp_path
    app = crear_aplicacion_simulador(ajustes, motor_inyectado=_MotorSimuladorFalso())  # type: ignore[arg-type]
    return TestClient(app)


def test_chats_y_modelos_disponibles(tmp_path: Path) -> None:
    with _cliente_prueba(tmp_path) as cliente:
        resp_chats = cliente.get("/api/chats")
        assert resp_chats.status_code == 200
        chats = resp_chats.json()
        assert any(c["id"] == "bot_verificador" for c in chats)
        assert any(c["id"] == "grupo_familia" for c in chats)

        resp_modelos = cliente.get("/api/modelos")
        assert resp_modelos.status_code == 200
        ids = [m["id"] for m in resp_modelos.json()]
        assert "consenso" in ids
        assert "linea_base_tfidf" in ids


def test_imagen_escenario_disponible(tmp_path: Path) -> None:
    with _cliente_prueba(tmp_path) as cliente:
        resp = cliente.get("/api/imagenes/bono_falso.png")
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("image/png")


def test_verificar_saludo_y_afirmacion_con_modelo(tmp_path: Path) -> None:
    with _cliente_prueba(tmp_path) as cliente:
        saludo = cliente.post(
            "/api/verificar", data={"texto": "Hola buenos días", "con_red": "false"}
        )
        assert saludo.status_code == 200
        assert saludo.json()["verificable"] is False

        noticia = cliente.post(
            "/api/verificar",
            data={"texto": "URGENTE bono falso", "modelo": "linea_base_tfidf", "con_red": "false"},
        )
        assert noticia.status_code == 200
        datos = noticia.json()
        assert datos["verificable"] is True
        assert datos["predicciones"][0]["id"] == "linea_base_tfidf"


def test_verificar_imagen_escenario_y_retroalimentacion(tmp_path: Path) -> None:
    with _cliente_prueba(tmp_path) as cliente:
        resp = cliente.post(
            "/api/verificar",
            data={"texto": "", "imagen_id": "bono_falso.png", "con_red": "false"},
        )
        assert resp.status_code == 200
        assert resp.json()["verificable"] is True
        assert "S/ 900" in (resp.json()["texto_ocr"] or "")

        fb = cliente.post(
            "/api/retroalimentacion",
            json={"mensaje_id": "b_1", "valoracion": "acerto"},
        )
        assert fb.status_code == 200
        assert fb.json()["ok"] is True
