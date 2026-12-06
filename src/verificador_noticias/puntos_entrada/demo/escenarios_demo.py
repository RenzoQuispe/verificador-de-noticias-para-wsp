"""Escenarios y set de noticias de prueba para el simulador web de WhatsApp."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class MensajeEscenario:
    id: str
    autor: str
    hora: str
    texto: str
    tipo: str = "texto"
    imagen_archivo: str | None = None
    texto_ocr_respaldo: str | None = None
    etiqueta_esperada: str = "verificable"


@dataclass(frozen=True)
class ChatEscenario:
    id: str
    nombre: str
    tipo: str  # "bot" | "grupo" | "canal" | "chat"
    descripcion: str
    avatar_iniciales: str
    color_avatar: str
    mensajes: tuple[MensajeEscenario, ...]


CHATS_DEMO: tuple[ChatEscenario, ...] = (
    ChatEscenario(
        id="bot_verificador",
        nombre="Bot Verificador",
        tipo="bot",
        descripcion="Asistente automático de verificación · En línea",
        avatar_iniciales="BV",
        color_avatar="#1B365D",
        mensajes=(),
    ),
    ChatEscenario(
        id="grupo_familia",
        nombre="Familia",
        tipo="grupo",
        descripcion="12 participantes · Cadenas y mensajes cotidianos",
        avatar_iniciales="FM",
        color_avatar="#0F766E",
        mensajes=(
            MensajeEscenario(
                id="fam_1",
                autor="Tía Rosa",
                hora="09:12",
                texto="Hola buenos días familia, ¿cómo amanecieron hoy?",
                etiqueta_esperada="no_verificable",
            ),
            MensajeEscenario(
                id="fam_2",
                autor="Primo Luis",
                hora="09:18",
                texto=(
                    "URGENTE!! Pásalo antes que lo borren!! El Ministerio de Salud confirmó "
                    "toque de queda nacional desde mañana a las 8 pm. ¡Comparte a 10 grupos ya!!"
                ),
                etiqueta_esperada="falsa",
            ),
            MensajeEscenario(
                id="fam_3",
                autor="Tía Rosa",
                hora="09:24",
                texto=(
                    "Me mandaron esto: tomar agua tibia con limón y bicarbonato en ayunas "
                    "cura cualquier infección viral en 24 horas, confirmado por médicos."
                ),
                etiqueta_esperada="falsa",
            ),
            MensajeEscenario(
                id="fam_4",
                autor="Mamá",
                hora="09:30",
                texto="Gracias hijo, nos vemos en el almuerzo a la 1 pm.",
                etiqueta_esperada="no_verificable",
            ),
        ),
    ),
    ChatEscenario(
        id="grupo_alertas",
        nombre="Alertas y Enlaces Perú",
        tipo="grupo",
        descripcion="38 participantes · Enlaces e imágenes reenviadas",
        avatar_iniciales="AE",
        color_avatar="#B85042",
        mensajes=(
            MensajeEscenario(
                id="al_1",
                autor="Contacto reenviado",
                hora="10:05",
                texto=(
                    "Atención: el agua de mar cura el cáncer según nuevo estudio secreto. "
                    "Lee la nota completa en https://elcomercio-pe.com/salud/agua-de-mar"
                ),
                etiqueta_esperada="falsa",
            ),
            MensajeEscenario(
                id="al_2",
                autor="Carlos M.",
                hora="10:14",
                texto=(
                    "Última hora: regalan pasajes y vales de compra por aniversario. "
                    "Regístrate aquí antes que se acaben: https://bit.ly/vale-regalo-hoy"
                ),
                etiqueta_esperada="falsa",
            ),
            MensajeEscenario(
                id="al_3",
                autor="Imagen reenviada",
                hora="10:22",
                texto="Revisa esta captura que está circulando sobre un supuesto bono de S/ 900.",
                tipo="imagen",
                imagen_archivo="bono_falso.png",
                texto_ocr_respaldo=(
                    "AVISO URGENTE DE ÚLTIMO MINUTO. El Estado entregará un bono extraordinario "
                    "de S/ 900 solo hasta hoy a la medianoche. Ingresa tus datos bancarios en el "
                    "enlace adjunto y reenvía esta imagen a 10 contactos para activar."
                ),
                etiqueta_esperada="falsa",
            ),
        ),
    ),
    ChatEscenario(
        id="canal_oficial",
        nombre="Noticias Oficiales",
        tipo="canal",
        descripcion="Canal informativo · Titulares y comunicados",
        avatar_iniciales="NO",
        color_avatar="#1D4ED8",
        mensajes=(
            MensajeEscenario(
                id="of_1",
                autor="Noticias Oficiales",
                hora="11:00",
                texto=(
                    "El Banco Central de Reserva publicó su reporte mensual de inflación, "
                    "indicando una variación anual dentro del rango meta previsto."
                ),
                etiqueta_esperada="verdadera",
            ),
            MensajeEscenario(
                id="of_2",
                autor="Noticias Oficiales",
                hora="11:15",
                texto=(
                    "El Ministerio de Transportes anunció la reprogramación del mantenimiento "
                    "en la Carretera Central para este fin de semana."
                ),
                etiqueta_esperada="verdadera",
            ),
            MensajeEscenario(
                id="of_3",
                autor="Noticias Oficiales",
                hora="11:30",
                texto="Comunicado oficial publicado por el Banco Central de Reserva.",
                tipo="imagen",
                imagen_archivo="aviso_oficial.png",
                texto_ocr_respaldo=(
                    "COMUNICADO OFICIAL DEL BCRP. El Banco Central de Reserva publicó hoy su "
                    "reporte mensual de inflación, señalando estabilidad dentro del rango meta "
                    "previsto para el presente trimestre. Consulte el informe en el portal oficial."
                ),
                etiqueta_esperada="verdadera",
            ),
        ),
    ),
    ChatEscenario(
        id="bandeja_mixta",
        nombre="Bandeja de Casos Mixtos",
        tipo="chat",
        descripcion="Pruebas variadas · Ambiguos y sin cobertura",
        avatar_iniciales="CM",
        color_avatar="#6D28D9",
        mensajes=(
            MensajeEscenario(
                id="mix_1",
                autor="Contacto",
                hora="12:05",
                texto=(
                    "Se habría registrado una reunión extraordinaria entre representantes "
                    "vecinales y funcionarios municipales para evaluar el tránsito local."
                ),
                etiqueta_esperada="ambigua",
            ),
            MensajeEscenario(
                id="mix_2",
                autor="Contacto",
                hora="12:12",
                texto="¿Alguien sabe a qué hora abre la biblioteca hoy?",
                etiqueta_esperada="no_verificable",
            ),
            MensajeEscenario(
                id="mix_3",
                autor="Contacto",
                hora="12:20",
                texto=(
                    "ALERTA MÁXIMA: hackean las cuentas bancarias si abres un mensaje con "
                    "un video llamado baile del papa. ¡No lo abras y reenvía!"
                ),
                etiqueta_esperada="falsa",
            ),
        ),
    ),
)


def serializar_escenarios(url_base_imagenes: str = "/api/imagenes") -> list[dict[str, object]]:
    """Convierte los chats de ejemplo a estructuras JSON para el frontend."""
    resultado: list[dict[str, object]] = []
    for chat in CHATS_DEMO:
        datos = asdict(chat)
        for msg in datos["mensajes"]:
            archivo = msg.get("imagen_archivo")
            msg["imagen_url"] = f"{url_base_imagenes}/{archivo}" if archivo else None
        resultado.append(datos)
    return resultado
