import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Bot,
  CheckCircle2,
  Cpu,
  Forward,
  Globe,
  HelpCircle,
  Image as ImageIcon,
  Info,
  Link2,
  Paperclip,
  PanelRightClose,
  PanelRightOpen,
  Search,
  Send,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  ThumbsDown,
  ThumbsUp,
  X,
} from "lucide-react";

const API_BASE = import.meta.env.VITE_API_URL ?? "";

interface EscenarioMensaje {
  id: string;
  autor: string;
  hora: string;
  texto: string;
  tipo: string;
  imagen_archivo: string | null;
  imagen_url: string | null;
  etiqueta_esperada: string;
}

interface ChatEscenario {
  id: string;
  nombre: string;
  tipo: "bot" | "grupo" | "canal" | "chat";
  descripcion: string;
  avatar_iniciales: string;
  color_avatar: string;
  mensajes: EscenarioMensaje[];
}

interface OpcionModelo {
  id: string;
  nombre: string;
  descripcion: string;
}

interface PrediccionDetalle {
  modelo: string;
  id: string;
  probabilidad_falsa: number;
  umbral: number;
  peso: number;
}

interface EvidenciaDetalle {
  fuente: string;
  dominio: string;
  postura: string;
  titulo: string;
  url: string;
  similitud: number;
}

interface EnlaceDetalle {
  dominio: string;
  confiable: boolean;
  suplanta_a: string | null;
  alertas: string[];
}

interface RespuestaVerificacion {
  verificable: boolean;
  modelo_seleccionado?: string;
  con_red?: boolean;
  gatekeeper: {
    decision: string;
    probabilidad_verificable: number;
    motivo: string;
  };
  veredicto?: string;
  nivel_confianza?: string;
  probabilidad_falsa?: number;
  respuesta_whatsapp: string;
  texto_ocr: string | null;
  latencia_ms: number;
  predicciones: PrediccionDetalle[];
  evidencias: EvidenciaDetalle[];
  enlaces: EnlaceDetalle[];
  terminos_influyentes: { termino: string; aporte: number }[];
  razones: string[];
}

interface MensajeBotChat {
  id: string;
  emisor: "usuario" | "bot";
  hora: string;
  texto: string;
  imagenUrl?: string | null;
  reenviadoDesde?: string;
  analisis?: RespuestaVerificacion;
  retroalimentacion?: string;
}

function horaActual(): string {
  const ahora = new Date();
  return ahora.toLocaleTimeString("es-PE", { hour: "2-digit", minute: "2-digit" });
}

function renderizarTextoWhatsApp(texto: string): React.ReactNode[] {
  return texto.split("\n").map((linea, idx) => {
    const partes = linea.split(/(\*[^*]+\*|_[^_]+_|https?:\/\/[^\s]+)/g);
    return (
      <p key={idx} className={linea.trim() === "" ? "h-2" : "leading-relaxed"}>
        {partes.map((parte, j) => {
          if (parte.startsWith("*") && parte.endsWith("*") && parte.length > 2) {
            return (
              <strong key={j} className="font-semibold text-slate-900">
                {parte.slice(1, -1)}
              </strong>
            );
          }
          if (parte.startsWith("_") && parte.endsWith("_") && parte.length > 2) {
            return (
              <em key={j} className="italic text-slate-500 text-xs">
                {parte.slice(1, -1)}
              </em>
            );
          }
          if (/^https?:\/\//.test(parte)) {
            return (
              <span key={j} className="text-sky-700 underline break-all">
                {parte}
              </span>
            );
          }
          return <span key={j}>{parte}</span>;
        })}
      </p>
    );
  });
}

function badgeTipoChat(tipo: ChatEscenario["tipo"]) {
  switch (tipo) {
    case "bot":
      return { label: "Bot IA", cls: "bg-emerald-100 text-emerald-800" };
    case "grupo":
      return { label: "Grupo", cls: "bg-sky-100 text-sky-800" };
    case "canal":
      return { label: "Canal", cls: "bg-indigo-100 text-indigo-800" };
    default:
      return { label: "Chat", cls: "bg-amber-100 text-amber-800" };
  }
}

export default function App() {
  const [chats, setChats] = useState<ChatEscenario[]>([]);
  const [modelos, setModelos] = useState<OpcionModelo[]>([]);
  const [chatActivoId, setChatActivoId] = useState<string>("bot_verificador");
  const [busqueda, setBusqueda] = useState<string>("");
  const [modeloSeleccionado, setModeloSeleccionado] = useState<string>("consenso");
  const [conRed, setConRed] = useState<boolean>(true);
  const [mostrarInspector, setMostrarInspector] = useState<boolean>(true);

  const [historialBot, setHistorialBot] = useState<MensajeBotChat[]>([
    {
      id: "bienvenida",
      emisor: "bot",
      hora: horaActual(),
      texto:
        "Hola, soy el *Verificador de Noticias*. Escríbeme una afirmación, adjunta una captura o reenvía mensajes desde cualquier grupo o canal de la izquierda para analizarlos.",
    },
  ]);
  const [analisisActivo, setAnalisisActivo] = useState<RespuestaVerificacion | null>(null);
  const [textoEntrada, setTextoEntrada] = useState<string>("");
  const [archivoImagen, setArchivoImagen] = useState<File | null>(null);
  const [previewImagen, setPreviewImagen] = useState<string | null>(null);
  const [cargando, setCargando] = useState<boolean>(false);

  const finMensajesRef = useRef<HTMLDivElement | null>(null);
  const inputArchivoRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    Promise.all([
      fetch(`${API_BASE}/api/chats`).then((r) => r.json()),
      fetch(`${API_BASE}/api/modelos`).then((r) => r.json()),
    ])
      .then(([dataChats, dataModelos]) => {
        setChats(dataChats);
        setModelos(dataModelos);
      })
      .catch(() => {
        /* manejado por estado vacío si la API aún inicia */
      });
  }, []);

  useEffect(() => {
    finMensajesRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [historialBot, chatActivoId, cargando]);

  const chatActivo = useMemo(
    () => chats.find((c) => c.id === chatActivoId) ?? null,
    [chats, chatActivoId]
  );

  const chatsFiltrados = useMemo(() => {
    const q = busqueda.trim().toLowerCase();
    if (!q) return chats;
    return chats.filter(
      (c) => c.nombre.toLowerCase().includes(q) || c.descripcion.toLowerCase().includes(q)
    );
  }, [chats, busqueda]);

  const seleccionarArchivo = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0] ?? null;
    setArchivoImagen(file);
    if (file) {
      setPreviewImagen(URL.createObjectURL(file));
    } else {
      setPreviewImagen(null);
    }
  };

  const limpiarArchivo = () => {
    setArchivoImagen(null);
    setPreviewImagen(null);
    if (inputArchivoRef.current) inputArchivoRef.current.value = "";
  };

  const ejecutarVerificacion = async (params: {
    texto: string;
    imagenFile?: File | null;
    imagenId?: string | null;
    imagenUrlVisual?: string | null;
    reenviadoDesde?: string;
  }) => {
    const textoLimpio = params.texto.trim();
    if (!textoLimpio && !params.imagenFile && !params.imagenId) return;

    setChatActivoId("bot_verificador");
    const msgUsuarioId = `u_${Date.now()}`;
    setHistorialBot((prev) => [
      ...prev,
      {
        id: msgUsuarioId,
        emisor: "usuario",
        hora: horaActual(),
        texto: textoLimpio || "(Imagen enviada para verificación)",
        imagenUrl: params.imagenUrlVisual ?? null,
        reenviadoDesde: params.reenviadoDesde,
      },
    ]);

    setCargando(true);
    try {
      const form = new FormData();
      form.append("texto", textoLimpio);
      form.append("modelo", modeloSeleccionado);
      form.append("con_red", String(conRed));
      if (params.imagenFile) {
        form.append("imagen", params.imagenFile);
      } else if (params.imagenId) {
        form.append("imagen_id", params.imagenId);
      }

      const resp = await fetch(`${API_BASE}/api/verificar`, {
        method: "POST",
        body: form,
      });
      if (!resp.ok) {
        throw new Error(`Error HTTP ${resp.status}`);
      }
      const datos: RespuestaVerificacion = await resp.json();
      setAnalisisActivo(datos);
      setHistorialBot((prev) => [
        ...prev,
        {
          id: `b_${Date.now()}`,
          emisor: "bot",
          hora: horaActual(),
          texto: datos.respuesta_whatsapp,
          analisis: datos,
        },
      ]);
    } catch {
      setHistorialBot((prev) => [
        ...prev,
        {
          id: `err_${Date.now()}`,
          emisor: "bot",
          hora: horaActual(),
          texto: "No se pudo completar el análisis en este momento. Verifica que el servidor esté activo.",
        },
      ]);
    } finally {
      setCargando(false);
    }
  };

  const enviarDesdeInput = (e: React.FormEvent) => {
    e.preventDefault();
    if (cargando) return;
    const file = archivoImagen;
    const url = previewImagen;
    const txt = textoEntrada;
    setTextoEntrada("");
    limpiarArchivo();
    void ejecutarVerificacion({
      texto: txt,
      imagenFile: file,
      imagenUrlVisual: url,
    });
  };

  const reenviarAlBot = (msg: EscenarioMensaje, nombreOrigen: string) => {
    if (cargando) return;
    void ejecutarVerificacion({
      texto: msg.texto,
      imagenId: msg.imagen_archivo,
      imagenUrlVisual: msg.imagen_url ? `${API_BASE}${msg.imagen_url}` : null,
      reenviadoDesde: nombreOrigen,
    });
  };

  const enviarRetroalimentacion = async (mensajeId: string, valoracion: string) => {
    setHistorialBot((prev) =>
      prev.map((m) => (m.id === mensajeId ? { ...m, retroalimentacion: valoracion } : m))
    );
    try {
      await fetch(`${API_BASE}/api/retroalimentacion`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mensaje_id: mensajeId, valoracion }),
      });
    } catch {
      /* no bloqueante */
    }
  };

  return (
    <div className="h-screen w-screen overflow-hidden flex flex-col bg-[#eae6df]">
      {/* Barra superior institucional */}
      <header className="h-12 bg-[#075E54] text-white px-4 flex items-center justify-between shrink-0 shadow-sm">
        <div className="flex items-center gap-2.5">
          <div className="w-7 h-7 rounded-full bg-emerald-400/20 border border-emerald-300/40 flex items-center justify-center">
            <ShieldCheck className="w-4 h-4 text-emerald-200" />
          </div>
          <span className="font-semibold tracking-tight text-sm sm:text-base">
            Verificador de Noticias · Simulador WhatsApp
          </span>
          <span className="hidden md:inline-block text-xs bg-white/15 px-2 py-0.5 rounded-full text-emerald-100">
            UNI · CC421 Inteligencia Artificial
          </span>
        </div>

        <div className="flex items-center gap-3">
          <div className="flex items-center gap-1.5 bg-white/10 rounded-lg px-2.5 py-1">
            <Cpu className="w-3.5 h-3.5 text-emerald-200" />
            <select
              aria-label="Seleccionar modelo"
              value={modeloSeleccionado}
              onChange={(e) => setModeloSeleccionado(e.target.value)}
              className="bg-transparent text-xs font-medium text-white focus:outline-none cursor-pointer"
            >
              {modelos.map((m) => (
                <option key={m.id} value={m.id} className="text-slate-900">
                  {m.nombre}
                </option>
              ))}
            </select>
          </div>

          <button
            type="button"
            onClick={() => setConRed((v) => !v)}
            className={`flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-xs font-medium transition cursor-pointer ${
              conRed
                ? "bg-emerald-500/30 text-emerald-100 border border-emerald-300/40"
                : "bg-white/10 text-slate-200 border border-white/15"
            }`}
            title="Activar o desactivar búsqueda web, RSS y revisión de enlaces"
          >
            <Globe className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">{conRed ? "Con búsqueda web" : "Solo texto"}</span>
          </button>

          <button
            type="button"
            onClick={() => setMostrarInspector((v) => !v)}
            className="p-1.5 rounded-lg bg-white/10 hover:bg-white/20 transition cursor-pointer"
            title={mostrarInspector ? "Ocultar inspector técnico" : "Mostrar inspector técnico"}
          >
            {mostrarInspector ? (
              <PanelRightClose className="w-4 h-4" />
            ) : (
              <PanelRightOpen className="w-4 h-4" />
            )}
          </button>
        </div>
      </header>

      {/* Cuerpo principal de 3 columnas */}
      <div className="flex-1 flex min-h-0">
        {/* Columna izquierda: Chats, grupos y canales */}
        <aside className="w-72 lg:w-80 bg-white border-r border-slate-200 flex flex-col shrink-0">
          <div className="p-2.5 border-b border-slate-100 bg-slate-50/70">
            <div className="relative">
              <Search className="w-4 h-4 text-slate-400 absolute left-3 top-2.5" />
              <input
                type="text"
                value={busqueda}
                onChange={(e) => setBusqueda(e.target.value)}
                placeholder="Buscar chats, grupos o canales..."
                className="w-full pl-9 pr-3 py-1.5 text-sm bg-white border border-slate-200 rounded-lg focus:outline-none focus:border-emerald-600"
              />
            </div>
          </div>

          <div className="flex-1 overflow-y-auto divide-y divide-slate-100">
            {chatsFiltrados.map((chat) => {
              const activo = chat.id === chatActivoId;
              const badge = badgeTipoChat(chat.tipo);
              return (
                <button
                  key={chat.id}
                  type="button"
                  onClick={() => setChatActivoId(chat.id)}
                  className={`w-full text-left px-3.5 py-3 flex items-start gap-3 transition cursor-pointer ${
                    activo ? "bg-[#f0f2f5]" : "hover:bg-slate-50"
                  }`}
                >
                  <div
                    className="w-11 h-11 rounded-full flex items-center justify-center text-white font-semibold text-sm shrink-0 shadow-xs"
                    style={{ backgroundColor: chat.color_avatar }}
                  >
                    {chat.tipo === "bot" ? <Bot className="w-5 h-5" /> : chat.avatar_iniciales}
                  </div>
                  <div className="flex-1 min-w-0">
                    <div className="flex items-center justify-between gap-1">
                      <span className="font-semibold text-sm text-slate-900 truncate">
                        {chat.nombre}
                      </span>
                      <span className={`text-[10px] font-medium px-1.5 py-0.5 rounded ${badge.cls}`}>
                        {badge.label}
                      </span>
                    </div>
                    <p className="text-xs text-slate-500 truncate mt-0.5">{chat.descripcion}</p>
                    {chat.mensajes.length > 0 && (
                      <p className="text-[11px] text-emerald-700 font-medium mt-1">
                        {chat.mensajes.length} mensajes de prueba
                      </p>
                    )}
                  </div>
                </button>
              );
            })}
          </div>
        </aside>

        {/* Columna central: Conversación activa */}
        <main className="flex-1 flex flex-col min-w-0 whatsapp-bg">
          {/* Cabecera del chat activo */}
          {chatActivo && (
            <div className="h-14 bg-[#f0f2f5] border-b border-slate-200 px-4 flex items-center justify-between shrink-0">
              <div className="flex items-center gap-3 min-w-0">
                <div
                  className="w-9 h-9 rounded-full flex items-center justify-center text-white font-semibold text-xs shrink-0"
                  style={{ backgroundColor: chatActivo.color_avatar }}
                >
                  {chatActivo.tipo === "bot" ? (
                    <Bot className="w-4 h-4" />
                  ) : (
                    chatActivo.avatar_iniciales
                  )}
                </div>
                <div className="min-w-0">
                  <h2 className="font-semibold text-sm text-slate-900 truncate">
                    {chatActivo.nombre}
                  </h2>
                  <p className="text-xs text-slate-500 truncate">{chatActivo.descripcion}</p>
                </div>
              </div>

              {chatActivo.id !== "bot_verificador" && (
                <button
                  type="button"
                  onClick={() => setChatActivoId("bot_verificador")}
                  className="text-xs font-medium bg-[#075E54] text-white px-3 py-1.5 rounded-lg hover:bg-[#064e46] transition cursor-pointer"
                >
                  Ir al Bot Verificador
                </button>
              )}
            </div>
          )}

          {/* Lista de mensajes */}
          <div className="flex-1 overflow-y-auto px-4 sm:px-8 py-5 space-y-3">
            {chatActivoId === "bot_verificador" ? (
              <>
                {historialBot.map((msg) => (
                  <div
                    key={msg.id}
                    className={`flex ${msg.emisor === "usuario" ? "justify-end" : "justify-start"}`}
                  >
                    <div
                      className={`max-w-[85%] lg:max-w-[75%] rounded-xl px-3.5 py-2.5 shadow-xs text-sm ${
                        msg.emisor === "usuario"
                          ? "bg-[#d9fdd3] text-slate-900 rounded-tr-none"
                          : "bg-white text-slate-800 rounded-tl-none border border-slate-200/70"
                      }`}
                    >
                      {msg.reenviadoDesde && (
                        <div className="flex items-center gap-1 text-[11px] text-emerald-800/80 italic mb-1">
                          <Forward className="w-3 h-3" />
                          <span>Reenviado desde «{msg.reenviadoDesde}»</span>
                        </div>
                      )}

                      {msg.imagenUrl && (
                        <img
                          src={msg.imagenUrl}
                          alt="Captura enviada"
                          className="rounded-lg max-h-52 w-auto object-contain mb-2 border border-black/10"
                        />
                      )}

                      <div className="space-y-0.5">{renderizarTextoWhatsApp(msg.texto)}</div>

                      <div className="flex items-center justify-between gap-3 mt-1.5">
                        {msg.analisis ? (
                          <button
                            type="button"
                            onClick={() => {
                              setAnalisisActivo(msg.analisis!);
                              setMostrarInspector(true);
                            }}
                            className="text-[11px] font-medium text-[#075E54] hover:underline flex items-center gap-1 cursor-pointer"
                          >
                            <Info className="w-3 h-3" />
                            <span>Ver desglose ({msg.analisis.latencia_ms} ms)</span>
                          </button>
                        ) : (
                          <span />
                        )}
                        <span className="text-[10px] text-slate-400">{msg.hora}</span>
                      </div>

                      {msg.analisis?.verificable && (
                        <div className="mt-2.5 pt-2 border-t border-slate-100 flex flex-wrap gap-1.5">
                          {[
                            { id: "acerto", label: "Acertó", Icon: ThumbsUp },
                            { id: "error", label: "Error de análisis", Icon: ThumbsDown },
                            { id: "falta_contexto", label: "Falta contexto", Icon: HelpCircle },
                          ].map(({ id, label, Icon }) => {
                            const elegido = msg.retroalimentacion === id;
                            return (
                              <button
                                key={id}
                                type="button"
                                onClick={() => void enviarRetroalimentacion(msg.id, id)}
                                className={`flex items-center gap-1 text-xs px-2.5 py-1 rounded-full border transition cursor-pointer ${
                                  elegido
                                    ? "bg-[#075E54] text-white border-[#075E54]"
                                    : "bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100"
                                }`}
                              >
                                <Icon className="w-3 h-3" />
                                <span>{label}</span>
                              </button>
                            );
                          })}
                        </div>
                      )}
                    </div>
                  </div>
                ))}

                {cargando && (
                  <div className="flex justify-start">
                    <div className="bg-white rounded-xl rounded-tl-none px-4 py-2.5 shadow-xs border border-slate-200/70 text-xs text-slate-500 flex items-center gap-2">
                      <Sparkles className="w-4 h-4 text-emerald-600 animate-pulse" />
                      <span>Analizando mensaje con modelos y fuentes...</span>
                    </div>
                  </div>
                )}
              </>
            ) : (
              chatActivo?.mensajes.map((msg) => (
                <div key={msg.id} className="flex justify-start">
                  <div className="max-w-[85%] lg:max-w-[75%] bg-white rounded-xl rounded-tl-none px-3.5 py-2.5 shadow-xs border border-slate-200/70 text-sm">
                    <div className="flex items-center justify-between gap-4 mb-1">
                      <span className="text-xs font-semibold text-[#075E54]">{msg.autor}</span>
                      <span className="text-[10px] uppercase tracking-wide px-1.5 py-0.5 rounded bg-slate-100 text-slate-500">
                        {msg.etiqueta_esperada.replace("_", " ")}
                      </span>
                    </div>

                    {msg.imagen_url && (
                      <img
                        src={`${API_BASE}${msg.imagen_url}`}
                        alt="Imagen de noticia"
                        className="rounded-lg max-h-56 w-auto object-contain mb-2 border border-slate-200"
                      />
                    )}

                    <div className="space-y-0.5 text-slate-800">
                      {renderizarTextoWhatsApp(msg.texto)}
                    </div>

                    <div className="mt-2.5 pt-2 border-t border-slate-100 flex items-center justify-between gap-4">
                      <button
                        type="button"
                        onClick={() => reenviarAlBot(msg, chatActivo.nombre)}
                        className="flex items-center gap-1.5 text-xs font-medium bg-emerald-50 text-[#075E54] hover:bg-emerald-100 px-3 py-1 rounded-lg transition cursor-pointer"
                      >
                        <Forward className="w-3.5 h-3.5" />
                        <span>Reenviar al Bot Verificador</span>
                      </button>
                      <span className="text-[10px] text-slate-400">{msg.hora}</span>
                    </div>
                  </div>
                </div>
              ))
            )}
            <div ref={finMensajesRef} />
          </div>

          {/* Barra inferior */}
          {chatActivoId === "bot_verificador" ? (
            <form
              onSubmit={enviarDesdeInput}
              className="bg-[#f0f2f5] border-t border-slate-200 px-3 py-2.5 shrink-0"
            >
              {previewImagen && (
                <div className="mb-2 flex items-center gap-2 bg-white px-3 py-1.5 rounded-lg border border-slate-200 w-fit">
                  <ImageIcon className="w-4 h-4 text-emerald-700" />
                  <span className="text-xs text-slate-700 max-w-52 truncate">
                    {archivoImagen?.name}
                  </span>
                  <button
                    type="button"
                    onClick={limpiarArchivo}
                    className="text-slate-400 hover:text-slate-700 cursor-pointer"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                </div>
              )}

              <div className="flex items-center gap-2">
                <input
                  ref={inputArchivoRef}
                  type="file"
                  accept="image/*"
                  onChange={seleccionarArchivo}
                  className="hidden"
                />
                <button
                  type="button"
                  onClick={() => inputArchivoRef.current?.click()}
                  className="p-2 rounded-full text-slate-600 hover:bg-slate-200/70 transition cursor-pointer"
                  title="Adjuntar imagen o captura"
                >
                  <Paperclip className="w-5 h-5" />
                </button>
                <input
                  type="text"
                  value={textoEntrada}
                  onChange={(e) => setTextoEntrada(e.target.value)}
                  placeholder="Escribe una noticia, enlace o saludo para verificar..."
                  className="flex-1 bg-white rounded-full px-4 py-2 text-sm border border-slate-200 focus:outline-none focus:border-emerald-600"
                />
                <button
                  type="submit"
                  disabled={cargando || (!textoEntrada.trim() && !archivoImagen)}
                  className="p-2.5 rounded-full bg-[#075E54] text-white hover:bg-[#064e46] disabled:opacity-40 transition cursor-pointer"
                  title="Enviar al bot"
                >
                  <Send className="w-4 h-4" />
                </button>
              </div>
            </form>
          ) : (
            <div className="bg-[#f0f2f5] border-t border-slate-200 px-4 py-2.5 text-center text-xs text-slate-500 shrink-0">
              Pulsa <strong>Reenviar al Bot Verificador</strong> en cualquier mensaje para evaluarlo con el modelo seleccionado.
            </div>
          )}
        </main>

        {/* Columna derecha: Inspector técnico */}
        {mostrarInspector && (
          <aside className="w-80 xl:w-96 bg-white border-l border-slate-200 flex flex-col shrink-0 overflow-y-auto">
            <div className="h-14 px-4 border-b border-slate-200 flex items-center justify-between shrink-0 bg-slate-50">
              <span className="font-semibold text-sm text-slate-800">Desglose técnico del análisis</span>
              {analisisActivo && (
                <span className="text-[11px] bg-slate-200/70 text-slate-700 px-2 py-0.5 rounded-full">
                  {analisisActivo.latencia_ms} ms
                </span>
              )}
            </div>

            {!analisisActivo ? (
              <div className="p-6 text-center text-sm text-slate-400 my-auto">
                Envía o reenvía un mensaje al <strong>Bot Verificador</strong> para inspeccionar aquí el filtro inicial, las probabilidades de cada modelo y las fuentes consultadas.
              </div>
            ) : (
              <div className="p-4 space-y-4 text-xs">
                {/* Filtro inicial */}
                <section className="p-3 rounded-lg bg-slate-50 border border-slate-200">
                  <div className="flex items-center justify-between mb-1">
                    <span className="font-semibold text-slate-700">1. Filtro inicial</span>
                    <span
                      className={`px-2 py-0.5 rounded-full font-medium ${
                        analisisActivo.verificable
                          ? "bg-emerald-100 text-emerald-800"
                          : "bg-amber-100 text-amber-800"
                      }`}
                    >
                      {analisisActivo.gatekeeper.decision}
                    </span>
                  </div>
                  <p className="text-slate-600">{analisisActivo.gatekeeper.motivo}</p>
                  <p className="text-slate-500 mt-1">
                    Probabilidad verificable:{" "}
                    <strong>
                      {Math.round(analisisActivo.gatekeeper.probabilidad_verificable * 100)} %
                    </strong>
                  </p>
                </section>

                {/* Texto extraído por OCR */}
                {analisisActivo.texto_ocr && (
                  <section className="p-3 rounded-lg bg-sky-50 border border-sky-200">
                    <span className="font-semibold text-sky-900 block mb-1">
                      Texto leído de la imagen (OCR)
                    </span>
                    <p className="text-sky-800 leading-relaxed">{analisisActivo.texto_ocr}</p>
                  </section>
                )}

                {/* Modelos de lenguaje */}
                {analisisActivo.predicciones.length > 0 && (
                  <section className="p-3 rounded-lg bg-slate-50 border border-slate-200 space-y-2.5">
                    <div className="flex items-center justify-between">
                      <span className="font-semibold text-slate-700">2. Modelos de lenguaje</span>
                      {analisisActivo.probabilidad_falsa !== undefined && (
                        <span className="font-semibold text-slate-800">
                          Final: {Math.round(analisisActivo.probabilidad_falsa * 100)} % falsa
                        </span>
                      )}
                    </div>
                    {analisisActivo.predicciones.map((p) => (
                      <div key={p.id} className="space-y-1">
                        <div className="flex justify-between text-slate-700">
                          <span className="font-medium truncate pr-2">{p.modelo}</span>
                          <span>
                            {Math.round(p.probabilidad_falsa * 100)} % (peso {p.peso.toFixed(2)})
                          </span>
                        </div>
                        <div className="h-2 bg-slate-200 rounded-full overflow-hidden">
                          <div
                            className={`h-full rounded-full ${
                              p.probabilidad_falsa >= p.umbral ? "bg-rose-500" : "bg-emerald-500"
                            }`}
                            style={{ width: `${Math.round(p.probabilidad_falsa * 100)}%` }}
                          />
                        </div>
                      </div>
                    ))}
                  </section>
                )}

                {/* Evidencia externa */}
                {analisisActivo.verificable && (
                  <section className="p-3 rounded-lg bg-slate-50 border border-slate-200 space-y-2">
                    <span className="font-semibold text-slate-700 block">
                      3. Evidencia en fuentes externas
                    </span>
                    {analisisActivo.evidencias.length === 0 ? (
                      <p className="text-slate-500">
                        Sin coincidencias relevantes en medios o verificadores.
                      </p>
                    ) : (
                      analisisActivo.evidencias.map((ev, i) => (
                        <div key={i} className="p-2 bg-white rounded border border-slate-200">
                          <div className="flex items-center justify-between gap-2 mb-0.5">
                            <span className="font-semibold text-slate-800">{ev.fuente}</span>
                            <span
                              className={`px-1.5 py-0.5 rounded text-[10px] font-medium ${
                                ev.postura === "contradice"
                                  ? "bg-rose-100 text-rose-800"
                                  : ev.postura === "respalda"
                                  ? "bg-emerald-100 text-emerald-800"
                                  : "bg-slate-100 text-slate-700"
                              }`}
                            >
                              {ev.postura}
                            </span>
                          </div>
                          <a
                            href={ev.url}
                            target="_blank"
                            rel="noreferrer"
                            className="text-sky-700 hover:underline line-clamp-2"
                          >
                            {ev.titulo}
                          </a>
                        </div>
                      ))
                    )}
                  </section>
                )}

                {/* Enlaces */}
                {analisisActivo.enlaces.length > 0 && (
                  <section className="p-3 rounded-lg bg-slate-50 border border-slate-200 space-y-2">
                    <span className="font-semibold text-slate-700 flex items-center gap-1">
                      <Link2 className="w-3.5 h-3.5" />
                      <span>4. Enlaces analizados</span>
                    </span>
                    {analisisActivo.enlaces.map((en, i) => (
                      <div key={i} className="p-2 bg-white rounded border border-slate-200">
                        <div className="flex items-center justify-between">
                          <span className="font-medium text-slate-800">{en.dominio}</span>
                          {en.confiable ? (
                            <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600" />
                          ) : en.suplanta_a ? (
                            <ShieldAlert className="w-3.5 h-3.5 text-rose-600" />
                          ) : (
                            <AlertTriangle className="w-3.5 h-3.5 text-amber-600" />
                          )}
                        </div>
                        {en.alertas.length > 0 && (
                          <ul className="mt-1 text-rose-700 list-disc list-inside">
                            {en.alertas.map((a, j) => (
                              <li key={j}>{a}</li>
                            ))}
                          </ul>
                        )}
                      </div>
                    ))}
                  </section>
                )}

                {/* Términos influyentes */}
                {analisisActivo.terminos_influyentes.length > 0 && (
                  <section className="p-3 rounded-lg bg-slate-50 border border-slate-200">
                    <span className="font-semibold text-slate-700 block mb-2">
                      Términos más influyentes
                    </span>
                    <div className="flex flex-wrap gap-1.5">
                      {analisisActivo.terminos_influyentes.map((t, i) => (
                        <span
                          key={i}
                          className="px-2 py-0.5 rounded-full bg-white border border-slate-200 text-slate-700"
                        >
                          {t.termino}
                        </span>
                      ))}
                    </div>
                  </section>
                )}
              </div>
            )}
          </aside>
        )}
      </div>
    </div>
  );
}
