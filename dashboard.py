"""Panel interactivo (Streamlit) del modelo de disponibilidad eléctrica.

Ejecutar:  streamlit run dashboard.py

Novedades de esta versión
-------------------------
* Modo claro / oscuro (interruptor arriba a la derecha) con colores de alto contraste.
* Pestaña «Inicio» con explicación, guía de uso y glosario.
* Cada pestaña lleva «La idea», «Qué mirar» y «Prueba esto», con resúmenes que se
  recalculan según el período y la semilla elegidos.
* Pestaña «Código» (Python real del proyecto) y pestaña «Informe» (todo en una página,
  lista para imprimir, más descarga de Excel y PDF).
"""
from __future__ import annotations

import html
import inspect
from datetime import date
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats

import mejoras
from markov_one import datos, diagnosticos, markov, simulacion, variables

NOMBRES = markov.NOMBRES_ESTADOS
RUTA = Path(__file__).parent
RUTA_DATOS = RUTA / "datos" / "datos.csv"

# --------------------------------------------------------------------------- paletas
# Mismos colores que la versión web (HTML). Todos verificados para daltonismo y contraste
# sobre su fondo; en modo oscuro cada color tiene su propio paso, no es una inversión.
CLARO = dict(bg="#F5F7FB", card="#FFFFFF", card2="#F0F4F9", ink="#26324A", muted="#5E6B80",
             line="#D5DDE8", grid="#E6EBF2", accent="#2A7F95", on_accent="#FFFFFF", soft="#E8F1F6",
             s0="#B84E69", s1="#AE7716", s2="#1A8CA6",
             ok="#1F6B45", ok_bg="#E1F3EA", warn="#8A540A", warn_bg="#FBEBD3", scheme="light")
OSCURO = dict(bg="#111A26", card="#1A2634", card2="#223244", ink="#E6ECF3", muted="#A9B8C7",
              line="#34465A", grid="#2A3A4C", accent="#4FB3C6", on_accent="#06222A", soft="#16323C",
              s0="#DE5F7D", s1="#D39A2A", s2="#2AA3B0",
              ok="#7FE0B8", ok_bg="#123A30", warn="#F2C26B", warn_bg="#43320F", scheme="dark")


FUENTE = "IBM Plex Sans, system-ui, -apple-system, Segoe UI, Roboto, sans-serif"


def paleta() -> dict:
    return OSCURO if st.session_state.get("oscuro", False) else CLARO


# --------------------------------------------------------------------------- estilos
def css(p: dict) -> str:
    return f"""<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');
:root{{--bg:{p['bg']};--card:{p['card']};--card2:{p['card2']};--ink:{p['ink']};--muted:{p['muted']};--line:{p['line']};
--grid:{p['grid']};--accent:{p['accent']};--on-accent:{p['on_accent']};--soft:{p['soft']};--s0:{p['s0']};--s1:{p['s1']};--s2:{p['s2']};
--ok:{p['ok']};--ok-bg:{p['ok_bg']};--warn:{p['warn']};--warn-bg:{p['warn_bg']};color-scheme:{p['scheme']}}}
html,body,.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"],.main{{background:var(--bg)!important;color:var(--ink)}}
.stApp,[data-testid="stMarkdownContainer"],button,input,textarea,[data-baseweb="select"]{{font-family:'IBM Plex Sans',system-ui,-apple-system,'Segoe UI',Roboto,sans-serif}}
.block-container{{padding-top:2.2rem;padding-bottom:3rem;max-width:1120px}}
[data-testid="stHeader"]{{background:transparent!important}}
[data-testid="stHeader"] *{{color:var(--ink)}}
[data-testid="stSidebar"]{{background:var(--card)!important;border-right:1px solid var(--line)}}
[data-testid="stSidebar"] *{{color:var(--ink)}}
h1,h2,h3,h4,h5,h6,[data-testid="stMarkdownContainer"] p,[data-testid="stMarkdownContainer"] li,[data-testid="stWidgetLabel"] *,label,label *{{color:var(--ink)!important}}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] *{{color:var(--muted)!important}}
hr{{border-color:var(--line)!important}}
a{{color:var(--accent)!important}}
/* pestañas */
[role="tablist"]{{gap:2px;border-bottom:1px solid var(--line);flex-wrap:wrap}}
[role="tab"]{{border-radius:8px 8px 0 0;padding:8px 14px!important}}
[role="tab"] p{{color:var(--muted)!important;font-weight:500;font-size:15px}}
[role="tab"][aria-selected="true"] p{{color:var(--accent)!important;font-weight:600}}
[role="tab"]:hover{{background:var(--soft)}}
[data-baseweb="tab-highlight"],[data-testid="stTabsHighlight"]{{background:var(--accent)!important;height:3px}}
[data-baseweb="tab-border"]{{background:var(--line)!important}}
/* campos */
[data-baseweb="input"],[data-baseweb="base-input"],[data-baseweb="select"]>div,[data-baseweb="textarea"]{{background:var(--card2)!important;border-color:var(--line)!important;color:var(--ink)!important}}
input,textarea{{color:var(--ink)!important;-webkit-text-fill-color:var(--ink)!important;background:transparent!important}}
[data-baseweb="select"] svg,[data-testid="stNumberInput"] svg{{fill:var(--muted)!important}}
[data-testid="stNumberInput"] button{{background:var(--card2)!important;color:var(--ink)!important;border-color:var(--line)!important}}
[data-baseweb="popover"],[data-baseweb="popover"] ul,[data-baseweb="menu"],ul[role="listbox"]{{background:var(--card)!important;color:var(--ink)!important}}
[data-baseweb="popover"] li,[data-baseweb="popover"] li *{{color:var(--ink)!important;background:transparent}}
[data-baseweb="popover"] li:hover,[data-baseweb="popover"] li[aria-selected="true"]{{background:var(--soft)!important}}
[data-testid="stSelectbox"] [role="group"],[data-testid="stNumberInputContainer"],[data-testid="stTextInputRootElement"]{{background:var(--card2)!important;border:1px solid var(--line)!important;border-radius:8px}}
[data-testid="stSelectboxVirtualDropdown"],[role="listbox"]{{background:var(--card)!important;color:var(--ink)!important}}
[role="option"],[role="option"] *{{color:var(--ink)!important}}
[role="option"]:hover,[role="option"][aria-selected="true"],[role="option"][data-focused="true"]{{background:var(--soft)!important}}
[data-testid="stSelectbox"] svg{{fill:var(--muted)!important}}
[data-testid="stTooltipIcon"] svg,[data-testid="stTooltipHoverTarget"] button{{color:var(--muted)!important}}
/* deslizadores y radios */
[data-testid="stSlider"] [role="slider"]{{background:var(--accent)!important;box-shadow:none}}
[data-testid="stSliderThumbValue"],[data-testid="stSliderThumbValue"] *{{color:var(--accent)!important;font-weight:600}}
[data-testid="stTickBarMin"],[data-testid="stTickBarMax"]{{color:var(--muted)!important}}
[data-baseweb="radio"] div{{border-color:var(--muted)}}
[data-baseweb="checkbox"] span{{color:var(--ink)}}
/* botones */
[data-testid^="stBaseButton"]{{background:var(--card)!important;color:var(--ink)!important;border:1px solid var(--line)!important;border-radius:8px}}
[data-testid^="stBaseButton"] *{{color:var(--ink)!important}}
[data-testid^="stBaseButton"]:hover{{border-color:var(--accent)!important}}
[data-testid="stBaseButton-primary"]{{background:var(--accent)!important}}
[data-testid="stBaseButton-primary"] *{{color:var(--on-accent)!important}}
/* avisos, expanders, código, subida de archivos */
[data-testid="stAlert"]{{background:var(--soft)!important;border:1px solid var(--line);border-radius:12px}}
[data-testid="stAlert"] *{{color:var(--ink)!important}}
[data-testid="stExpander"] details{{background:var(--card)!important;border:1px solid var(--line)!important;border-radius:12px}}
[data-testid="stExpander"] summary,[data-testid="stExpander"] summary:hover,[data-testid="stExpander"] details[open]>summary{{background:transparent!important;color:var(--ink)!important}}
[data-testid="stExpander"] summary *{{color:var(--ink)!important}}
[data-testid="stCode"],[data-testid="stCode"] pre,[data-testid="stCode"] code{{background:var(--card2)!important;color:var(--ink)!important;font-family:'IBM Plex Mono',ui-monospace,Menlo,Consolas,monospace!important;font-size:12.5px}}
[data-testid="stCode"] button{{background:var(--card)!important}}
[data-testid="stFileUploaderDropzone"]{{background:var(--card2)!important;border:1px dashed var(--line)}}
[data-testid="stFileUploaderDropzone"] *{{color:var(--ink)!important}}
[data-testid="stDataFrame"]{{border:1px solid var(--line);border-radius:10px}}
/* tarjetas (st.container con borde) */
[class*="st-key-card"]{{background:var(--card)!important;border:1px solid var(--line)!important;border-radius:14px!important;padding:14px 18px 22px!important;box-shadow:0 1px 2px rgba(20,30,50,.06)}}
/* piezas propias */
.eyebrow{{font-size:12px;letter-spacing:.05em;color:var(--muted);text-transform:uppercase;margin:0}}
.titulo{{font-size:30px;font-weight:600;letter-spacing:-.01em;margin:4px 0 4px;color:var(--ink)}}
.lead{{color:var(--muted);max-width:70ch;margin:0 0 6px;font-size:16px}}
.hero{{background:linear-gradient(135deg,var(--soft),var(--card) 75%);border:1px solid var(--line);border-radius:16px;padding:26px 28px;margin:6px 0 18px}}
.hero .titulo{{font-size:32px}}.hero .lead{{color:var(--ink);font-size:17px}}
.sec{{font-size:19px;font-weight:600;margin:22px 0 10px;color:var(--ink)}}
.idea{{background:var(--soft);padding:12px 16px;border-radius:12px;margin:6px 0 14px;max-width:80ch;border-left:4px solid var(--accent);color:var(--ink)}}
.idea b{{font-weight:600}}
.guia{{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:12px 16px;margin:0 0 16px}}
.guia .ej{{font-size:11px;letter-spacing:.05em;text-transform:uppercase;color:var(--accent);font-weight:600}}
.guia .res{{margin:4px 0 8px;font-weight:500;color:var(--ink)}}
.guia h4{{margin:8px 0 2px;font-size:12px;color:var(--muted)!important;text-transform:uppercase;letter-spacing:.04em;font-weight:500}}
.guia ul{{margin:0;padding-left:18px}}.guia li{{margin:2px 0;color:var(--ink)}}
.tiles{{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));margin:0 0 14px}}
.tile{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}}
.tile .k{{font-size:12px;color:var(--muted)}}.tile .v{{font:500 23px/1.25 'IBM Plex Mono',ui-monospace,monospace;margin-top:2px;color:var(--ink)}}
.sub{{font-size:13px;color:var(--muted);margin:6px 0 0}}.sub b{{color:var(--ink)}}
.mono{{font-family:'IBM Plex Mono',ui-monospace,monospace;color:var(--ink)}}
.chip{{display:inline-block;padding:1px 10px;border-radius:99px;font-size:12px;font-weight:600}}
.chip.ok{{background:var(--ok-bg);color:var(--ok)}}.chip.warn{{background:var(--warn-bg);color:var(--warn)}}
.sc{{overflow-x:auto;max-height:420px;overflow-y:auto}}
table.dt{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
table.dt th,table.dt td{{padding:6px 10px;text-align:right;border-bottom:1px solid var(--grid);font-size:14px;color:var(--ink)}}
table.dt th:first-child,table.dt td:first-child{{text-align:left}}
table.dt th{{font-weight:500;color:var(--muted);font-size:12px;position:sticky;top:0;background:var(--card)}}
table.dt td.m{{font-family:'IBM Plex Mono',ui-monospace,monospace}}
.acciones{{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr))}}
.acc{{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px 18px}}
.acc b{{display:block;font-size:16px;margin-bottom:3px;color:var(--ink)}}.acc span{{display:block;color:var(--muted);font-size:14px}}
.acc em{{display:block;margin-top:8px;color:var(--accent);font-style:normal;font-weight:600;font-size:13px}}
.pasos{{display:grid;gap:10px;grid-template-columns:repeat(auto-fit,minmax(min(100%,250px),1fr));margin:0;padding:0;list-style:none;counter-reset:p}}
.pasos li{{counter-increment:p;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px 10px 46px;position:relative;font-size:14px;color:var(--ink)}}
.pasos li::before{{content:counter(p);position:absolute;left:12px;top:10px;width:22px;height:22px;border-radius:50%;background:var(--accent);color:var(--on-accent);font:600 12px/22px 'IBM Plex Sans',sans-serif;text-align:center}}
.leyenda{{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:12px;color:var(--muted);margin:2px 0 4px}}
.leyenda i{{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}}
dl.glos dt{{font-weight:600;color:var(--ink);margin-top:10px}}dl.glos dd{{margin:2px 0 0;color:var(--muted)}}
.rep-meta{{font-size:13px;color:var(--muted)}}
.rep-sec{{font-size:19px;font-weight:600;margin:26px 0 8px;padding-bottom:6px;border-bottom:2px solid var(--accent);color:var(--ink)}}
/* texto atenuado: más específico que la regla general de párrafos */
[data-testid="stMarkdownContainer"] p.sub,[data-testid="stMarkdownContainer"] .tile .k,[data-testid="stMarkdownContainer"] .acc span,[data-testid="stMarkdownContainer"] p.eyebrow,[data-testid="stMarkdownContainer"] p.rep-meta,[data-testid="stMarkdownContainer"] .guia h4,[data-testid="stMarkdownContainer"] dl.glos dd{{color:var(--muted)!important}}
[data-testid="stMarkdownContainer"] p.sub{{font-size:13px;line-height:1.5;margin:6px 0 0}}
[data-testid="stMarkdownContainer"] p.eyebrow{{font-size:12px;margin:0}}
[data-testid="stMarkdownContainer"] p.lead{{font-size:15px;margin:0 0 6px}}
[data-testid="stMarkdownContainer"] .hero p.lead{{font-size:17px;color:var(--ink)!important}}
[data-testid="stMarkdownContainer"] .tile .k{{font-size:12px}}
[data-testid="stMarkdownContainer"] .acc span{{font-size:14px}}
[data-testid="stMarkdownContainer"] .acc em,[data-testid="stMarkdownContainer"] .guia .ej{{color:var(--accent)!important}}
[data-testid="stMarkdownContainer"] .guia h4{{font-size:12px;padding:0;margin:10px 0 2px}}
[data-testid="stMarkdownContainer"] .guia ul{{margin:0}}
[data-testid="stMarkdownContainer"] .chip.ok{{color:var(--ok)!important}}[data-testid="stMarkdownContainer"] .chip.warn{{color:var(--warn)!important}}
[data-testid="stMarkdownContainer"] .pasos li::before{{color:var(--on-accent)!important}}
@media (prefers-reduced-motion:reduce){{*{{animation:none!important;transition:none!important}}}}
@media print{{
:root{{--bg:#fff;--card:#fff;--card2:#f4f6f9;--ink:#1d2433;--muted:#4a5568;--line:#cfd6e0;--grid:#e6eaf0;--accent:#2A7F95;--on-accent:#fff;--soft:#EDF4F8;--s0:#B84E69;--s1:#AE7716;--s2:#1A8CA6;--ok:#1F6B45;--ok-bg:#E1F3EA;--warn:#8A540A;--warn-bg:#FBEBD3}}
html,body,.stApp{{-webkit-print-color-adjust:exact;print-color-adjust:exact}}
[data-testid="stSidebar"],[data-testid="stHeader"],[data-testid="stToolbar"],[role="tablist"],[data-testid="stSidebarCollapsedControl"],.noprint,[data-testid="stToggle"]{{display:none!important}}
.block-container{{max-width:none;padding:0}}
.tile,.guia,[class*="st-key-card"],.idea{{break-inside:avoid;box-shadow:none!important}}
.sc{{max-height:none;overflow:visible}}
}}
</style>"""


# --------------------------------------------------------------------------- utilidades de formato
def f(x, d: int = 4) -> str:
    """Número con ``d`` decimales (sin «-0.000»)."""
    if x is None or not np.isfinite(x):
        return "—"
    s = f"{x:.{d}f}"
    return s[1:] if s.startswith("-") and not any(c in "123456789" for c in s) else s


def pc(x, d: int = 2) -> str:
    return f"{f(100 * x, d)} %"


def pval(p: float) -> str:
    return "< 0.0001" if p < 1e-4 else f(p, 4)


def esc(s) -> str:
    return html.escape(str(s))


def html_(s: str) -> None:
    st.markdown(s.replace("\n", " "), unsafe_allow_html=True)


def tile(k: str, v: str) -> str:
    return f'<div class="tile"><div class="k">{k}</div><div class="v">{v}</div></div>'


def tiles(*items: str) -> None:
    html_(f'<div class="tiles">{"".join(items)}</div>')


def chip(ok: bool, si: str, no: str) -> str:
    return f'<span class="chip {"ok" if ok else "warn"}">{si if ok else no}</span>'


def idea(txt: str) -> None:
    html_(f'<div class="idea"><b>La idea.</b> {txt}</div>')


def sub(txt: str) -> None:
    html_(f'<p class="sub">{txt}</p>')


def guia(eje: str, resumen: str, mirar: list[str], prueba: str) -> None:
    items = "".join(f"<li>{m}</li>" for m in mirar)
    html_(f'<div class="guia"><div class="ej">{eje}</div><p class="res">{resumen}</p>'
          f'<h4>Qué mirar</h4><ul>{items}</ul><h4>Prueba esto</h4><p style="margin:2px 0">{prueba}</p></div>')


_n_tarjeta = [0]


def tarjeta():
    """Contenedor con borde (se estiliza como tarjeta por su clave)."""
    _n_tarjeta[0] += 1
    try:
        return st.container(border=True, key=f"card_{_n_tarjeta[0]}")
    except TypeError:  # Streamlit antiguo sin ``key``
        return st.container(border=True)


def titulo3(txt: str) -> None:
    html_(f'<h3 style="font-size:15px;font-weight:600;margin:2px 0 6px">{txt}</h3>')


def tabla_mat(M, filas, cols, fmt=lambda v: f(v, 4), calor: bool = True) -> None:
    M = np.asarray(M, dtype=float)
    cab = "".join(f"<th>{esc(c)}</th>" for c in cols)
    cuerpo = ""
    for i, fila in enumerate(M):
        celdas = ""
        for v in fila:
            estilo = (f' style="background:color-mix(in srgb,var(--accent) {round(min(1, abs(v)) * 38)}%,var(--card))"'
                      if calor else "")
            celdas += f'<td class="m"{estilo}>{fmt(v)}</td>'
        cuerpo += f"<tr><td>{esc(filas[i])}</td>{celdas}</tr>"
    html_(f'<div class="sc"><table class="dt"><thead><tr><th></th>{cab}</tr></thead><tbody>{cuerpo}</tbody></table></div>')


def tabla_df(df: pd.DataFrame, fmt=None, indice: bool = True) -> None:
    """DataFrame como tabla HTML (respeta el modo claro/oscuro, a diferencia de st.dataframe)."""
    fmt = fmt or (lambda v: f(v, 4) if isinstance(v, (float, np.floating)) else esc(v))
    cab = ("<th></th>" if indice else "") + "".join(f"<th>{esc(c)}</th>" for c in df.columns)
    filas = ""
    for idx, fila in df.iterrows():
        celdas = "".join(f'<td class="m">{fmt(v)}</td>' for v in fila)
        filas += f"<tr>{f'<td>{esc(idx)}</td>' if indice else ''}{celdas}</tr>"
    html_(f'<div class="sc"><table class="dt"><thead><tr>{cab}</tr></thead><tbody>{filas}</tbody></table></div>')


# --------------------------------------------------------------------------- gráficas
def mostrar(ch: alt.TopLevelMixin, alto: int = 260) -> None:
    """Aplica el estilo del modo activo y dibuja la gráfica."""
    p = paleta()
    ch = (ch.properties(height=alto)
          .configure(background="rgba(0,0,0,0)")
          .configure_view(stroke=None)
          .configure_axis(labelColor=p["muted"], titleColor=p["muted"], gridColor=p["grid"], domainColor=p["line"],
                          tickColor=p["line"], labelFontSize=12, titleFontSize=12, titleFontWeight="normal",
                          labelFont=FUENTE, titleFont=FUENTE)
          .configure_legend(labelColor=p["ink"], titleColor=p["muted"], orient="top", symbolType="circle",
                            labelFontSize=12, labelFont=FUENTE, title=None)
          .configure_title(color=p["ink"]))
    try:
        st.altair_chart(ch, theme=None, width="stretch")
    except TypeError:  # Streamlit antiguo
        st.altair_chart(ch, theme=None, use_container_width=True)


def escala_estados(p: dict) -> alt.Scale:
    return alt.Scale(domain=NOMBRES, range=[p["s0"], p["s1"], p["s2"]])


def grafica_distribucion(M: np.ndarray, xtit: str, p: dict, ytit: str = "probabilidad", alto: int = 250, ymax=1.0,
                         etiquetas=None) -> None:
    """Evolución de las tres probabilidades (filas = tiempo)."""
    M = np.asarray(M)
    df = pd.DataFrame([(t, NOMBRES[j], M[t, j]) for t in range(len(M)) for j in range(3)], columns=["t", "Estado", "p"])
    ch = alt.Chart(df).mark_line(strokeWidth=2.4).encode(
        x=alt.X("t:Q", title=xtit), y=alt.Y("p:Q", title=ytit, scale=alt.Scale(domain=[0, ymax])),
        color=alt.Color("Estado:N", scale=escala_estados(p)),
        tooltip=[alt.Tooltip("Estado:N"), alt.Tooltip("t:Q", title=xtit), alt.Tooltip("p:Q", title=ytit, format=".4f")])
    mostrar(ch, alto)


def barras_agrupadas(cats, series: dict, colores: list[str], p: dict, ytit: str = "", xtit: str = "", alto: int = 240,
                     ancho_categoria: bool = False) -> None:
    df = pd.DataFrame([(str(c), n, v) for n, vals in series.items() for c, v in zip(cats, vals)],
                      columns=["cat", "serie", "valor"])
    orden = [str(c) for c in cats]
    if len(series) > 1:
        ch = alt.Chart(df).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("cat:N", sort=orden, title=xtit, axis=alt.Axis(labelAngle=0)), xOffset=alt.XOffset("serie:N"),
            y=alt.Y("valor:Q", title=ytit), color=alt.Color("serie:N", scale=alt.Scale(domain=list(series), range=colores)),
            tooltip=["cat", "serie", alt.Tooltip("valor:Q", format=".4f")])
    else:
        nombre = next(iter(series))
        ch = alt.Chart(df).mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
            x=alt.X("cat:N", sort=orden, title=xtit, axis=alt.Axis(labelAngle=0, labelOverlap="parity")),
            y=alt.Y("valor:Q", title=ytit), color=alt.value(colores[0]),
            tooltip=["cat", alt.Tooltip("valor:Q", title=nombre, format=".4f")])
    mostrar(ch, alto)


# --------------------------------------------------------------------------- datos y cálculos con caché
@st.cache_data
def cargar_datos() -> pd.DataFrame:
    return datos.cargar(RUTA_DATOS)


@st.cache_data(show_spinner=False)
def simular(P, inicial, meses, replicas, semilla):
    return simulacion.simular_cadena(np.asarray(P), inicial, meses, replicas, semilla)


@st.cache_data(show_spinner=False)
def lgn(x, replicas, semilla):
    return simulacion.promedio_acumulado(x, replicas, semilla)


@st.cache_data(show_spinner=False)
def tlc(x, semilla):
    return simulacion.medias_muestrales(x, 30, 5_000, semilla)


@st.cache_data(show_spinner="Calculando pruebas (unos segundos)…")
def calcular_diagnostico(estados, semilla):
    return (diagnosticos.prueba_dependencia(estados, replicas=2000, semilla=semilla),
            diagnosticos.prueba_memoria(estados, semilla=semilla))


def chi2_asintotica(N) -> tuple[float, float]:
    chi2, p, *_ = stats.chi2_contingency(np.asarray(N), correction=False)
    return float(chi2), float(p)


def validacion(d: pd.DataFrame):
    """Validación temporal con corte en el último año; ``None`` si no hay suficientes datos."""
    corte = str(d.fecha.max().year)
    try:
        if (d.fecha < corte).sum() < 12:
            raise ValueError("Entrenamiento insuficiente")
        return corte, diagnosticos.validacion_temporal(d, corte)
    except ValueError as e:
        return corte, str(e)


def ve(d, r):
    """Frase de relación e interpretación del modelo (la usan Inicio e Informe)."""
    chi2, p = chi2_asintotica(r["N"])
    corte, val = validacion(d)
    rel = ("el mes anterior sí influye en el siguiente (los meses no son independientes)" if p < 0.05 else
           "no hay evidencia clara de que el mes anterior influya en el siguiente")
    if isinstance(val, dict):
        mejor = val["acierto_markov"] > val["acierto_persistencia"] and val["brier_markov"] < val["brier_equiprobable"]
        pred = (f"y en la prueba de {corte} el modelo predice mejor que las reglas simples" if mejor else
                f"pero en la prueba de {corte} el modelo no supera a la regla «igual que el mes pasado»: "
                "describe bien la dinámica y predice poco")
    else:
        pred = "y no hay suficientes meses previos para validar la predicción"
    return rel, pred, chi2, p


# =========================================================================== PESTAÑAS
def pestana_inicio(d, r, fuente):
    rel, pred, _, _ = ve(d, r)
    n = len(d)
    html_("""<div class="hero"><p class="lead">Una herramienta interactiva para explorar, con datos reales de la ONE, cómo cambia mes a mes la disponibilidad de la luz en República Dominicana, y cómo la probabilidad permite describirla, simularla y evaluarla.</p></div>""")
    html_('<div class="sec" style="margin-top:6px">¿De qué trata?</div>')
    with tarjeta():
        html_("""<p style="margin:0 0 8px">Cada mes tiene un <b>ASAI</b>: el porcentaje del tiempo en que hubo servicio. Lo clasificamos en tres niveles (<b>baja, media, alta</b>) y estudiamos cómo se pasa de un nivel a otro. Eso se resume en una <b>cadena de Markov</b>: una tabla de probabilidades donde el mes que viene depende solo del mes actual.</p>
<p class="sub" style="margin:0">Con ella se calcula qué es lo normal a largo plazo, se simulan miles de meses y se comprueba si el modelo se sostiene.</p>""")
    html_('<div class="sec">¿Qué puedes hacer aquí?</div>')
    acc = [("Datos y probabilidad", "Ve la serie mensual, su promedio y su variación, y juega con un juego de azar para entender la esperanza."),
           ("Distribuciones", "Comprueba si el nivel del mes se relaciona con las interrupciones y ajusta una distribución Beta."),
           ("Markov", "Mira la matriz de transición y hacia dónde tiende la disponibilidad con el tiempo."),
           ("Simulación", "Compara el cálculo exacto con una simulación y cambia las réplicas y la semilla."),
           ("Diagnóstico", "Pruebas estadísticas, validación en el último año y sensibilidad al período usado."),
           ("Laboratorio", "Mueve las probabilidades o carga casos tipo y mira qué pasa a largo plazo."),
           ("Código", "El Python real del proyecto, función por función, con botón para copiar."),
           ("Informe", "Reúne resultados y gráficas en una sola página para imprimir, y descarga Excel y PDF.")]
    html_('<div class="acciones">' + "".join(f'<div class="acc"><b>{t}</b><span>{dsc}</span><em>Pestaña «{t}» ↑</em></div>' for t, dsc in acc) + "</div>")
    html_('<div class="sec">Lo que muestran los datos</div>')
    tiles(tile("Disponibilidad media", pc(r["media"], 2)),
          tile("A largo plazo (baja · media · alta)", f'<span style="font-size:16px">{" · ".join(f(100 * v, 1) for v in r["pi"])} %</span>'),
          tile("Meses para estabilizarse", str(markov.meses_hasta_convergencia(r["P"]))),
          tile("Meses analizados", str(n)))
    with tarjeta():
        html_(f'<p style="margin:0">{rel[0].upper() + rel[1:]}, {pred}. Con solo {n - 1} transiciones repartidas en 9 casillas, las probabilidades de la matriz son aproximadas.</p>')
    html_('<div class="sec">Cómo usarla</div>')
    html_("""<ol class="pasos"><li><b>Escoge una pestaña</b> arriba. Cada una es un tema del trabajo.</li><li><b>Mueve los controles</b>: deslizadores, listas, el período y la semilla (barra lateral). Todo se recalcula al instante.</li><li><b>Lee el cuadro «Qué mirar»</b> al inicio de cada pestaña: dice qué observar y qué probar.</li></ol>""")
    sub("Dos controles globales están en la barra lateral. <b>Período de ajuste</b> elige qué meses usa el modelo (por defecto 2021–2025). "
        "<b>Semilla</b> fija el azar de las simulaciones: con 42 salen las cifras del notebook. "
        "Arriba a la derecha está el interruptor de <b>modo oscuro</b>.")
    with st.expander("Glosario: qué significa cada término"):
        html_("""<dl class="glos">
<dt>ASAI</dt><dd>Índice de disponibilidad promedio del servicio: proporción del tiempo del mes con servicio (0 a 1; aquí se muestra en %).</dd>
<dt>SAIFI</dt><dd>Frecuencia promedio de interrupciones por cliente en el mes.</dd>
<dt>Variable aleatoria</dt><dd>Un número que depende del azar (aquí, el mes que se observa): X = ASAI del mes, S = su nivel.</dd>
<dt>Esperanza E[X] y desviación σ</dt><dd>El promedio de X y cuánto se aleja un mes típico de él.</dd>
<dt>Terciles y estados</dt><dd>Los límites que dividen la serie en tres grupos del mismo tamaño: baja, media y alta. Son relativos a la serie, no normas oficiales.</dd>
<dt>Matriz de transición P</dt><dd>Tabla 3×3 con la probabilidad de pasar de un nivel a otro de un mes al siguiente. Cada fila suma 1.</dd>
<dt>Distribución estacionaria π</dt><dd>El reparto de largo plazo entre los tres niveles: si lo multiplicas por P, no cambia.</dd>
<dt>Regular</dt><dd>P es regular si alguna potencia suya tiene todas las entradas positivas; garantiza que π es única y que la cadena la alcanza desde cualquier estado.</dd>
<dt>Monte Carlo</dt><dd>Simular la cadena miles de veces y contar, en lugar de calcular la respuesta exacta.</dd>
<dt>Semilla</dt><dd>El número que fija la secuencia pseudoaleatoria: misma semilla, mismos resultados.</dd>
<dt>LGN y TLC</dt><dd>Ley de los grandes números (los promedios se estabilizan) y teorema central del límite (las medias de muestras forman una campana).</dd>
<dt>Beta y KS</dt><dd>Beta es una distribución para proporciones; KS es la distancia máxima entre la FDA de los datos y la del modelo (menor es mejor ajuste).</dd>
<dt>Brier</dt><dd>Error cuadrático de un pronóstico de probabilidades; menor es mejor.</dd>
</dl>""")


def pestana_datos(d, r, interactivo=True):
    """Ejes 1-4: variable aleatoria finita, esperanza y dispersión."""
    p = paleta()
    if interactivo:
        idea("Cada mes es un resultado posible. El ASAI (proporción del tiempo con servicio) es una variable aleatoria X, y su nivel "
             "(baja, media, alta) es una variable discreta S. Con ellas se calcula una esperanza, una varianza y hasta un juego justo.")
        guia("Ejes 1–4 · variable aleatoria, esperanza y varianza",
             f"En promedio hubo servicio el {pc(r['media'], 2)} del tiempo. La desviación es de solo {f(100 * r['desviacion'], 2)} puntos, "
             f"pero los meses malos llegan a {pc(r['x'].min(), 1)}.",
             ["Los puntos de color son los meses: rojo = baja, ámbar = media, verde azulado = alta. Las líneas punteadas separan los niveles.",
              "La esperanza E[X] es el promedio; σ dice cuánto se aleja un mes típico de él.",
              "En el juego, E[G] = 0 significa que ni ganas ni pierdes a la larga."],
             "Sube el premio con el deslizador hasta que E[G] deje de ser 0 y vuelve a bajarlo al «premio justo».")
    tiles(tile("Disponibilidad media E[X]", pc(r["media"], 4)), tile("Desviación σ", f"{f(100 * r['desviacion'], 4)} p.p."),
          tile("Meses / transiciones", f"{len(d)} / {int(r['N'].sum())}"))
    L = r["limites"]
    serie = d[["fecha", "ASAI"]].copy()
    serie["ASAI"] *= 100
    serie["Estado"] = np.array(NOMBRES)[r["estados"]]
    with tarjeta():
        titulo3("Disponibilidad mensual")
        base = alt.Chart(serie)
        linea = base.mark_line(color=p["muted"], strokeWidth=1.2).encode(x=alt.X("fecha:T", title="Mes"),
                                                                           y=alt.Y("ASAI:Q", title="ASAI (%)", scale=alt.Scale(zero=False)))
        puntos = base.mark_point(filled=True, size=62, opacity=1, stroke=p["card"], strokeWidth=1.2).encode(
            x="fecha:T", y="ASAI:Q", color=alt.Color("Estado:N", scale=escala_estados(p)),
            tooltip=[alt.Tooltip("fecha:T", title="Mes", format="%m/%Y"), alt.Tooltip("ASAI:Q", format=".4f", title="ASAI (%)"), "Estado:N"])
        lim = pd.DataFrame({"y": [100 * L[0], 100 * L[1]], "t": ["tercil 1", "tercil 2"]})
        reglas = alt.Chart(lim).mark_rule(strokeDash=[5, 4], color=p["muted"]).encode(y="y:Q")
        mostrar(alt.layer(linea, puntos, reglas), 270)
        sub(f"El eje vertical no empieza en cero para que se vean las variaciones. Límites de los estados (terciles): {pc(L[0], 4)} y {pc(L[1], 4)}; "
            "son relativos a la serie, no normas oficiales.")
    c1, c2 = st.columns(2)
    with c1, tarjeta():
        titulo3("Función de masa de S")
        tabla_mat([r["p_estados"]], ["P(S = i)"], NOMBRES, calor=False)
        sub(f"Cada estado reúne un tercio de los meses por construcción. E[S] = {f(r['p_estados'][1] + 2 * r['p_estados'][2], 4)}.")
    with c2, tarjeta():
        titulo3("Juego hipotético")
        sub("Ganas el premio si el mes es de disponibilidad alta; pierdes la cantidad fija en cualquier otro caso.")
        if interactivo:
            a, b = st.columns(2)
            premio = a.slider("Premio", 0.1, 5.0, 1.0, 0.1, key="premio")
            perdida = b.slider("Pérdida", 0.1, 3.0, 0.5, 0.1, key="perdida")
        else:
            premio, perdida = st.session_state.get("premio", 1.0), st.session_state.get("perdida", 0.5)
        p_alta = r["p_estados"][2]
        g, v = variables.juego(p_alta, premio, perdida)
        veredicto = chip(abs(g) < 5e-3, "juego justo", "te favorece" if g > 0 else "te perjudica")
        html_(f'<p style="margin:4px 0">E[G] = <span class="mono">{f(g, 4)}</span> {veredicto} · Var(G) = <span class="mono">{f(v, 4)}</span></p>')
        sub(f"Premio que lo vuelve justo: <span class='mono'>{f(variables.premio_justo(p_alta, perdida), 4)}</span> "
            "(E[G] = premio·p − pérdida·(1−p), con p = P(S = Alta)).")
    return st.session_state.get("premio", 1.0), st.session_state.get("perdida", 0.5)


def pestana_distribuciones(r, interactivo=True):
    """Ejes 5-10: conjunta, independencia, transformación, variable continua y FDA."""
    p = paleta()
    x, J, M = r["x"], r["conjunta"], r["producto_marginales"]
    n = len(r["estados"])
    a, b = variables.ajustar_beta(x)
    ks = variables.estadistico_ks(x, a, b)
    pearson = variables.discrepancia_pearson(J, n)
    if interactivo:
        idea("Dos variables miradas a la vez (el nivel del mes y si hubo muchas interrupciones) forman una tabla conjunta. Si fueran independientes, "
             "la tabla sería el producto de sus márgenes; aquí no lo es. Después se modela X con una Beta, que es la distribución natural de una proporción.")
        pa = J[2][1] / r["p_estados"][2]
        pb = J[0][1] / r["p_estados"][0]
        guia("Ejes 5–10 · conjunta, independencia, función de una variable, Beta y FDA",
             f"De los meses de disponibilidad alta, solo el {pc(pa, 0)} tuvo muchas interrupciones; entre los de baja fue el {pc(pb, 0)}. "
             "Nivel y frecuencia de interrupciones están relacionados.",
             ["Compara las dos tablas: si fueran independientes serían iguales.",
              "En la gráfica, la línea escalonada son los datos y la punteada es el modelo Beta; mientras más juntas, mejor ajusta.",
              "La distancia KS resume la brecha máxima entre ambas."],
             "Mueve «Valor a» y compara P(X ≤ a) de los datos con la del modelo.")
    c1, c2 = st.columns(2)
    with c1, tarjeta():
        titulo3("Conjunta: estado × frecuencia de interrupciones")
        sub("F = 1 si el SAIFI del mes alcanza o supera la mediana.")
        tabla_mat(J, NOMBRES, ["F = 0", "F = 1"])
    with c2, tarjeta():
        titulo3("Lo que habría con independencia")
        sub("p(S = i)·p(F = k)")
        tabla_mat(M, NOMBRES, ["F = 0", "F = 1"])
        sub(f"Discrepancia de Pearson: <span class='mono'>{f(pearson, 2)}</span>. Si la tabla no factoriza, hay dependencia empírica. "
            "Cov = 0 no bastaría para concluir independencia.")
    tiles(tile("Y = 1 − X: E[Y]", f(1 - x.mean(), 6)), tile("Var(Y) = Var(X)", f"{x.var():.3e}"),
          tile("Beta ajustada", f"({f(a, 2)}, {f(b, 2)})"), tile("Distancia KS", f(ks, 4)))
    xmin, xmax = float(x.min()) * 100, float(x.max()) * 100
    with tarjeta():
        titulo3(f"FDA empírica contra Beta({f(a, 1)}, {f(b, 2)})")
        if interactivo:
            umbral_pct = st.slider("Valor a (ASAI %)", round(xmin, 2), round(xmax, 2),
                                   float(np.clip(98.0, xmin, xmax)), 0.01, key="abeta")
        else:
            umbral_pct = st.session_state.get("abeta", float(np.clip(98.0, xmin, xmax)))
        u = umbral_pct / 100
        t = np.linspace(x.min(), x.max(), 300)
        xs = np.sort(x)
        emp = np.searchsorted(xs, t, side="right") / len(xs)
        df = pd.concat([pd.DataFrame({"ASAI": 100 * t, "F": emp, "Serie": "FDA empírica"}),
                        pd.DataFrame({"ASAI": 100 * t, "F": variables.fda_beta(t, a, b), "Serie": "FDA Beta"})])
        ch = alt.Chart(df).mark_line(strokeWidth=2.4).encode(
            x=alt.X("ASAI:Q", title="ASAI (%)", scale=alt.Scale(zero=False)), y=alt.Y("F:Q", title="P(X ≤ a)", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("Serie:N", scale=alt.Scale(domain=["FDA empírica", "FDA Beta"], range=[p["s2"], p["s0"]])),
            strokeDash=alt.StrokeDash("Serie:N", scale=alt.Scale(domain=["FDA empírica", "FDA Beta"], range=[[1, 0], [6, 4]]), legend=None),
            tooltip=["Serie:N", alt.Tooltip("ASAI:Q", format=".3f"), alt.Tooltip("F:Q", format=".4f")])
        regla = alt.Chart(pd.DataFrame({"a": [umbral_pct]})).mark_rule(color=p["ink"], strokeDash=[3, 3]).encode(x="a:Q")
        mostrar(alt.layer(ch, regla), 270)
        html_(f'<p style="margin:2px 0">a = <span class="mono">{f(umbral_pct, 3)} %</span> · P(X ≤ a): empírica <span class="mono">{f(variables.fda_empirica(x, u), 4)}</span> · '
              f'Beta <span class="mono">{f(float(variables.fda_beta(u, a, b)), 4)}</span> · E[X] Beta = <span class="mono">{f(a / (a + b), 6)}</span></p>')
        sub("Si X ~ Beta(a, b), entonces Y = 1 − X ~ Beta(b, a). Beta es un modelo ilustrativo; no garantiza buen ajuste. Mueve a para comparar el modelo con los datos.")
    return u


def pestana_markov(r, interactivo=True):
    """Ejes 14-20: matrices, distribución de estados, regularidad y estacionariedad."""
    P, pi, p = r["P"], r["pi"], paleta()
    conv = markov.meses_hasta_convergencia(P)
    if interactivo:
        idea("Si solo importa el estado del mes anterior, todo el comportamiento cabe en una tabla 3×3: la matriz de transición P. Multiplicar una "
             "distribución por P avanza un mes, y con el tiempo la distribución deja de cambiar (la estacionaria π).")
        ini0 = st.session_state.get("mk_ini", 0)
        pr = P[ini0]
        guia("Ejes 14–20 · matrices, distribución de estados, regularidad y estacionaria",
             f"Si este mes es «{NOMBRES[ini0].lower()}», el próximo será baja con {pc(pr[0], 0)}, media con {pc(pr[1], 0)} y alta con {pc(pr[2], 0)}. "
             f"A largo plazo el reparto es {' · '.join(pc(v, 1) for v in pi)} y se alcanza en unos {conv} meses.",
             ["La tabla N cuenta los pasos de un mes al siguiente; P es N dividida entre el total de cada fila.",
              "Las tres curvas se juntan: la cadena «olvida» de dónde salió.",
              "Abajo, la distancia a π baja hacia cero igual para los tres puntos de partida."],
             "Cambia el estado inicial y mueve «Meses»: las curvas parten distinto pero terminan en el mismo lugar.")
    c1, c2 = st.columns(2)
    with c1, tarjeta():
        titulo3("Conteos de transición N")
        tabla_mat(r["N"], NOMBRES, NOMBRES, fmt=lambda v: str(int(v)), calor=False)
        sub(f"Fila = mes t, columna = mes t+1. Total: {int(r['N'].sum())} transiciones.")
    with c2, tarjeta():
        titulo3("Matriz de transición P")
        tabla_mat(P, NOMBRES, NOMBRES)
        sub("p<sub>ij</sub> = N<sub>ij</sub> / N<sub>i+</sub>. Cada fila suma 1.")
    reg = markov.es_regular(P)
    tiles(tile("P estocástica", chip(markov.es_matriz_estocastica(P), "sí", "no")), tile("P regular", chip(reg, "sí", "no")),
          tile("Autovalores", f'<span style="font-size:15px">{" · ".join(f(v, 4) for v in r["autovalores"])}</span>'),
          tile("Meses hasta converger", str(conv)))
    with tarjeta():
        titulo3("Distribución estacionaria π")
        tabla_mat([pi], ["π"], NOMBRES, calor=False)
        sub(f"Resuelve πP = π con Σπ = 1. Si P es regular, es única y no depende del estado de partida. Converge cuando la distancia de variación total a π baja de 0.001 ({conv} meses).")
    with tarjeta():
        titulo3("Cómo evoluciona la distribución, π(t) = π(0)·Pᵗ")
        if interactivo:
            a, b = st.columns(2)
            ini = a.selectbox("Estado inicial", range(3), format_func=lambda i: NOMBRES[i], key="mk_ini")
            meses = b.slider("Meses", 1, 60, 12, key="mk_meses")
        else:
            ini, meses = st.session_state.get("mk_ini", 0), st.session_state.get("mk_meses", 12)
        tr = markov.trayectoria_distribuciones(np.eye(3)[ini], P, meses)
        grafica_distribucion(tr, "mes t", p, "probabilidad")
        sub(f"Mes {meses}, desde «{NOMBRES[ini].lower()}»: " + " · ".join(f"{n} {f(tr[-1][i], 4)}" for i, n in enumerate(NOMBRES)) +
            f". E[meses en baja] = {f(markov.esperanza_visitas(P, ini, meses), 3)}.")
    with tarjeta():
        titulo3("Qué tan rápido se olvida el punto de partida")
        cc = diagnosticos.curva_convergencia(P)
        df = pd.DataFrame([(t, f"desde {NOMBRES[j].lower()}", cc[t, j]) for t in range(len(cc)) for j in range(3)], columns=["t", "Inicio", "TV"])
        ch = alt.Chart(df).mark_line(strokeWidth=2.4).encode(
            x=alt.X("t:Q", title="mes t"), y=alt.Y("TV:Q", title="distancia a π", scale=alt.Scale(domain=[0, float(cc.max()) * 1.05])),
            color=alt.Color("Inicio:N", scale=alt.Scale(domain=[f"desde {n.lower()}" for n in NOMBRES], range=[p["s0"], p["s1"], p["s2"]])),
            tooltip=["Inicio:N", alt.Tooltip("t:Q"), alt.Tooltip("TV:Q", format=".4f")])
        mostrar(ch, 220)
    return st.session_state.get("mk_ini", 0), st.session_state.get("mk_meses", 12)


def pestana_simulacion(r, semilla, interactivo=True):
    """Ejes 11-13: Monte Carlo, LGN, TLC y reproducibilidad."""
    p, P = paleta(), r["P"]
    if interactivo:
        idea("En vez de calcular la distribución exacta, se lanza el dado muchas veces: miles de trayectorias de la cadena. La frecuencia observada "
             "se acerca a la exacta (ley de los grandes números) y las medias de muestras se reparten como una campana (teorema central del límite).")
        guia("Ejes 11–13 · aleatoriedad, ley de los grandes números y teorema central del límite",
             "La simulación lanza miles de trayectorias de la cadena y cuenta; su resultado debe acercarse al cálculo exacto.",
             ["Barras verde azulado = exacto, ámbar = simulado: deben casi coincidir.",
              "En la curva de la LGN, el promedio acumulado se pega a la línea E[X].",
              "El histograma del TLC forma una campana aunque los datos no lo sean."],
             "Pasa de 100 a 50 000 réplicas y mira cómo baja el «error máximo». Luego cambia la semilla en la barra lateral.")
        with tarjeta():
            a, b, c = st.columns(3)
            ini = a.selectbox("Estado inicial", range(3), format_func=lambda i: NOMBRES[i], key="sim_ini")
            meses = b.slider("Meses", 1, 60, 12, key="sim_meses")
            replicas = c.select_slider("Réplicas Monte Carlo", [100, 1_000, 10_000, 50_000], value=10_000, key="replicas")
    else:
        ini, meses, replicas = (st.session_state.get(k, v) for k, v in (("sim_ini", 0), ("sim_meses", 12), ("replicas", 10_000)))
    exacta = markov.evolucion(np.eye(3)[ini], P, meses)
    mc, bajos = simular(P, ini, meses, replicas, semilla)
    with tarjeta():
        titulo3(f"Exacta contra simulada, mes {meses}")
        barras_agrupadas(NOMBRES, {"Exacta": exacta, "Simulada": mc}, [p["accent"], p["s1"]], p, "probabilidad")
        sub(f"Error máximo <b class='mono'>{f(np.max(np.abs(mc - exacta)), 5)}</b>; el error estándar por estado es a lo sumo {f(0.5 / np.sqrt(replicas), 5)} (cae como 1/√R). "
            f"E[meses en baja]: exacta {f(markov.esperanza_visitas(P, ini, meses), 3)}, simulada {f(bajos.mean(), 3)}. Semilla {semilla}.")
    with tarjeta():
        titulo3(f"Meses en baja, K (de {meses})")
        pk = np.bincount(bajos, minlength=meses + 1) / replicas
        barras_agrupadas(list(range(meses + 1)), {"P(K = k)": pk}, [p["s0"]], p, "P(K = k)", "k", alto=220)
    x = r["x"]
    with tarjeta():
        titulo3("Ley de los grandes números")
        prom = lgn(x, replicas, semilla) * 100
        paso = max(1, replicas // 400)
        idx = np.arange(paso - 1, replicas, paso)
        df = pd.DataFrame({"n": idx + 1, "promedio": prom[idx]})
        linea = alt.Chart(df).mark_line(color=p["s2"], strokeWidth=2).encode(
            x=alt.X("n:Q", title="extracciones independientes"), y=alt.Y("promedio:Q", title="promedio (%)", scale=alt.Scale(zero=False)),
            tooltip=[alt.Tooltip("n:Q", format=","), alt.Tooltip("promedio:Q", format=".4f")])
        regla = alt.Chart(pd.DataFrame({"y": [100 * r["media"]]})).mark_rule(color=p["s0"], strokeDash=[5, 4]).encode(y="y:Q")
        mostrar(alt.layer(linea, regla), 230)
        sub(f"El promedio acumulado de extracciones con reemplazo se estabiliza en E[X] = {pc(r['media'], 4)} (línea punteada).")
    with tarjeta():
        titulo3("Teorema central del límite: 5 000 medias de tamaño 30")
        medias = tlc(x, semilla)
        h, bordes = np.histogram(medias * 100, bins=25)
        ch = alt.Chart(pd.DataFrame({"x0": bordes[:-1], "x1": bordes[1:], "frecuencia": h})).mark_bar(
            color=p["s2"], stroke=p["card"], strokeWidth=1).encode(
            x=alt.X("x0:Q", title="media muestral (%)", scale=alt.Scale(zero=False)), x2="x1:Q", y=alt.Y("frecuencia:Q", title="frecuencia"),
            tooltip=[alt.Tooltip("x0:Q", format=".3f", title="desde"), alt.Tooltip("x1:Q", format=".3f", title="hasta"), "frecuencia:Q"])
        mostrar(ch, 220)
        sub(f"Desviación observada {f(medias.std(), 6)} · teórica σ/√30 = {f(r['desviacion'] / np.sqrt(30), 6)}.")
    return replicas


def pestana_diagnostico(d, completo, r, semilla, interactivo=True):
    """Cuándo falla el supuesto de Markov, sensibilidad y validación predictiva."""
    if interactivo:
        idea("Un modelo de Markov es una simplificación. Aquí se pregunta si el mes anterior de verdad importa, si hace falta más memoria, "
             "y si la matriz predice mejor que reglas ingenuas.")
        guia("Evaluación del modelo",
             "Esta pestaña responde si el modelo de Markov se justifica: si el mes anterior importa, si falta memoria y si predice mejor que reglas simples.",
             ["Cada cuadro tiene una etiqueta verde o naranja con la conclusión.",
              "En la validación se entrena con datos anteriores al último año y se prueba en ese año.",
              "La tabla de sensibilidad muestra cuánto cambia π al cambiar la ventana."],
             "Cambia el período de ajuste en la barra lateral (2019, 2021, 2022) y mira si las conclusiones se mantienen.")
    dep, (g2, pm) = calcular_diagnostico(r["estados"], semilla)
    out = {**dep, "G2": g2, "p_memoria": pm}
    c1, c2 = st.columns(2)
    with c1, tarjeta():
        titulo3("¿Importa el mes anterior?")
        sub("Chi cuadrada de independencia entre el estado de un mes y el del siguiente.")
        sig = dep["p_asintotico"] < 0.05
        html_(f'<p style="margin:6px 0">χ² = <span class="mono">{f(dep["chi2"], 3)}</span> ({dep["gl"]} gl) · p = <span class="mono">{pval(dep["p_asintotico"])}</span> · '
              f'por permutación (2 000) p = <span class="mono">{pval(dep["p_permutacion"])}</span> {chip(sig, "hay dependencia", "sin evidencia")}</p>')
        sub(("Con α = 0.05 se rechaza que los meses sean independientes: tiene sentido usar una cadena." if sig else
             "Con α = 0.05 no se rechaza que los meses sean independientes: el mes anterior aporta poco.") +
            f" La menor frecuencia esperada es {f(dep['esperadas_minima'], 2)}.")
    with c2, tarjeta():
        titulo3("¿Hace falta más memoria?")
        sub("G² de razón de verosimilitudes, con valor p por Monte Carlo bajo la cadena ajustada (999 series).")
        html_(f'<p style="margin:6px 0">G² = <span class="mono">{f(g2, 3)}</span> · p = <span class="mono">{f(pm, 3)}</span> '
              f'{chip(pm >= 0.05, "no se detecta", "hay memoria extra")}</p>')
        sub("No se detecta memoria adicional; eso no prueba que el proceso sea de Markov." if pm >= 0.05 else
            "Hay indicios de memoria de orden mayor: una cadena de primer orden se queda corta.")
    corte, val = validacion(d)
    with tarjeta():
        if isinstance(val, dict):
            titulo3(f"Validación: entrenar antes de {corte}, probar en {corte} ({val['meses_prueba']} meses)")
            tabla = pd.DataFrame({"Markov": [val["acierto_markov"], val["brier_markov"]],
                                  "Persistencia": [val["acierto_persistencia"], val["brier_persistencia"]],
                                  "Equiprobable": [np.nan, val["brier_equiprobable"]]},
                                 index=["Acierto de la categoría más probable", "Puntaje de Brier (menor es mejor)"])
            tabla_df(tabla, fmt=lambda v: "—" if pd.isna(v) else f(v, 4))
            mejor_ac = val["acierto_markov"] > val["acierto_persistencia"]
            mejor_az = val["brier_markov"] < val["brier_equiprobable"]
            sub("Persistencia es «el próximo mes será igual que este»; equiprobable es 1/3 para cada estado. "
                f"Con esta ventana la matriz {'acierta más' if mejor_ac else 'no acierta más'} que la persistencia y su Brier es {'mejor' if mejor_az else 'peor'} que el del azar."
                + ("" if mejor_ac and mejor_az else " El modelo describe bien la dinámica, pero predice poco."))
            out.update(val)
        else:
            titulo3("Validación temporal")
            st.info(val)
    filas = []
    for inicio in sorted(completo.fecha.dt.year.unique()):
        w = completo[(completo.fecha.dt.year >= inicio) & (completo.fecha <= d.fecha.max())]
        if len(w) < 24:
            continue
        try:
            m = markov.ajustar(w.ASAI)
            if markov.es_regular(m.P):
                filas.append([f"{inicio}–{d.fecha.max().year}", len(w), pc(m.limites[0], 2), pc(m.limites[1], 2), *[f(v, 3) for v in markov.estacionaria(m.P)]])
        except ValueError:
            pass
    with tarjeta():
        titulo3("Sensibilidad a la ventana")
        tabla_df(pd.DataFrame(filas, columns=["Ventana", "Meses", "Tercil 1", "Tercil 2", *[f"π {n}" for n in NOMBRES]]).set_index("Ventana"),
                 fmt=lambda v: esc(v))
        sub("Los terciles se recalculan en cada ventana: la diferencia mezcla cambios de umbral y de dinámica.")
    return out


# ----------------------------------------------------------------------- laboratorio
PRESETS = {"Estimada": None, "Memoria fuerte": [[.8, .15, .05], [.1, .8, .1], [.05, .15, .8]],
           "Sin memoria": [[.4, .3, .3]] * 3, "Baja absorbente": [[1, 0, 0], [.3, .4, .3], [.2, .3, .5]],
           "Ciclo fijo": [[0, 1, 0], [0, 0, 1], [1, 0, 0]]}


def _fijar_lab(M) -> None:
    M = np.asarray(M, dtype=float)
    for i in range(3):
        for j in range(2):
            st.session_state[f"lab_{i}{j}"] = float(round(M[i, j], 2))


def _al_elegir_preset(r) -> None:
    nombre = st.session_state["lab_preset"]
    if nombre in PRESETS:
        _fijar_lab(r["P"] if PRESETS[nombre] is None else PRESETS[nombre])


def _al_mover(i: int, j: int) -> None:
    """Mantiene la suma de la fila ≤ 1: si te pasas, la otra casilla cede."""
    s = st.session_state
    otro = 1 - j
    if s[f"lab_{i}0"] + s[f"lab_{i}1"] > 1 + 1e-9:
        s[f"lab_{i}{otro}"] = float(round(max(0.0, 1 - s[f"lab_{i}{j}"]), 2))
    s["lab_preset"] = "Personalizada"


def matriz_lab(r) -> np.ndarray:
    s = st.session_state
    if s.get("lab_preset", "Estimada") == "Estimada":
        return np.asarray(r["P"])
    return np.array([[s[f"lab_{i}0"], s[f"lab_{i}1"], max(0.0, 1 - s[f"lab_{i}0"] - s[f"lab_{i}1"])] for i in range(3)])


def cuerpo_lab(P, ini, t, p):
    reg = markov.es_regular(P)
    lam = np.sort(np.abs(np.linalg.eigvals(P)))[::-1]
    unica = np.linalg.matrix_rank(np.vstack([P.T - np.eye(3), np.ones(3)])) == 3
    pi = markov.estacionaria(P) if unica else None
    conv = markov.meses_hasta_convergencia(P) if reg else "no aplica"
    tiles(tile("P regular", chip(reg, "sí", "no")), tile("Autovalores", f'<span style="font-size:15px">{" · ".join(f(v, 3) for v in np.real(np.linalg.eigvals(P)))}</span>'),
          tile("|λ₂|", f(lam[1], 3)), tile("Meses hasta converger", str(conv)))
    c1, c2 = st.columns(2)
    with c1, tarjeta():
        titulo3("Matriz actual")
        tabla_mat(P, NOMBRES, NOMBRES, fmt=lambda v: f(v, 2))
        if pi is not None:
            sub("π = " + " · ".join(f(v, 4) for v in pi) + ("" if reg else " (P no es regular: no hay garantía de que sea el límite)"))
        else:
            sub("No hay una única distribución estacionaria.")
        if not reg:
            sub("No se garantiza convergencia desde todos los estados.")
    with c2, tarjeta():
        titulo3("Evolución desde un estado")
        grafica_distribucion(markov.trayectoria_distribuciones(np.eye(3)[ini], P, t), "mes t", p, "probabilidad", alto=230)


def pestana_lab(r, interactivo=True):
    p = paleta()
    s = st.session_state
    firma = tuple(np.round(r["P"], 6).ravel())
    if s.get("lab_firma") != firma:           # cambió el período/archivo: volver a la matriz estimada
        s["lab_firma"] = firma
        s["lab_preset"] = "Estimada"
        _fijar_lab(r["P"])
    if not interactivo:
        P = matriz_lab(r)
        cuerpo_lab(P, s.get("lab_ini", 0), s.get("lab_t", 20), p)
        return P, s.get("lab_ini", 0), s.get("lab_t", 20)
    idea("Aquí la matriz P la mueves tú. Escoge una de las situaciones tipo, o ajusta las probabilidades de cada fila "
         "(la tercera columna se completa sola para que la fila sume 1) y mira qué le pasa a la distribución a largo plazo.")
    guia("Laboratorio · tú controlas la matriz P",
         "Con la matriz estimada, la distribución converge a un reparto único sin importar dónde se empiece. Cambia las probabilidades y comprueba si eso se mantiene.",
         ["Los botones cargan casos tipo; los deslizadores cambian una fila a la vez.",
          "«Meses hasta converger» mide qué tan rápido se estabiliza; entre más memoria, más tarda.",
          "El segundo autovalor |λ₂| manda la velocidad: cerca de 1 es lento, cerca de 0 es rápido."],
         "Toca «Memoria fuerte» y luego «Sin memoria» y compara los meses hasta converger.")
    with tarjeta():
        st.radio("Escenario", [*PRESETS, "Personalizada"], horizontal=True, key="lab_preset",
                 on_change=_al_elegir_preset, args=(r,))
        cols = st.columns(3)
        for i, n in enumerate(NOMBRES):
            with cols[i]:
                html_(f'<div style="font-weight:600;margin:6px 0 0">Desde {n.lower()}</div>')
                st.slider(f"{n} → Baja", 0.0, 1.0, step=0.01, key=f"lab_{i}0", on_change=_al_mover, args=(i, 0))
                st.slider(f"{n} → Media", 0.0, 1.0, step=0.01, key=f"lab_{i}1", on_change=_al_mover, args=(i, 1))
                resto = max(0.0, 1 - s[f"lab_{i}0"] - s[f"lab_{i}1"])
                sub(f"{n} → Alta = <b class='mono'>{f(resto, 2)}</b> (el resto)")
        a, b = st.columns(2)
        ini = a.selectbox("Estado inicial del laboratorio", range(3), format_func=lambda i: NOMBRES[i], key="lab_ini")
        t = b.slider("Meses del laboratorio", 1, 60, 20, key="lab_t")
    P = matriz_lab(r)
    cuerpo_lab(P, ini, t, p)
    return P, ini, t


# ----------------------------------------------------------------------- código
CODIGOS = [
    ("Niveles del mes: baja, media, alta", "Ejes 1–2 · markov.py", [markov.discretizar],
     "Los límites son los cuantiles 1/3 y 2/3 de la serie; cada mes cae en un nivel según esos límites."),
    ("Conteos y matriz de transición", "Eje 18 · markov.py", [markov.contar_transiciones, markov.matriz_transicion],
     "N cuenta los pasos de un mes al siguiente; P es N dividida entre el total de cada fila (máxima verosimilitud)."),
    ("Evolución de la distribución π(t) = π(0)·Pᵗ", "Eje 19 · markov.py", [markov.evolucion, markov.trayectoria_distribuciones],
     "Multiplicar un vector fila por P avanza un mes."),
    ("Estacionaria y regularidad", "Eje 20 · markov.py", [markov.estacionaria, markov.es_regular],
     "Resuelve πP = π con Σπ = 1. P es regular si alguna potencia tiene todas las entradas positivas."),
    ("Simulación Monte Carlo de la cadena", "Ejes 11–13 · simulacion.py", [simulacion.muestrear_categorica, simulacion.simular_cadena],
     "Transformada inversa: se genera U ~ Uniforme(0,1) y se elige el primer estado cuya acumulada la supera. Con la misma semilla salen los mismos números."),
    ("Esperanza, varianza y juego justo", "Ejes 3–4 · variables.py", [variables.momentos, variables.juego, variables.premio_justo],
     "E[G] = premio·p − pérdida·(1−p); se vuelve justo cuando E[G] = 0."),
    ("Ajuste Beta y distancia KS", "Ejes 9–10 · variables.py", [variables.ajustar_beta, variables.fda_beta, variables.estadistico_ks],
     "Máxima verosimilitud de una Beta(a, b) en [0, 1] y la distancia máxima entre su FDA y la empírica."),
    ("Prueba de dependencia entre meses consecutivos", "Diagnóstico · diagnosticos.py", [diagnosticos.prueba_dependencia],
     "Chi cuadrada de independencia sobre la matriz N, con valor p asintótico y por permutación."),
    ("Prueba de memoria de orden mayor", "Diagnóstico · diagnosticos.py", [diagnosticos.estadistico_memoria, diagnosticos.prueba_memoria],
     "G² de razón de verosimilitudes con valor p por Monte Carlo bajo la cadena de primer orden ajustada."),
]


def pestana_codigo():
    idea("Aquí está el código detrás de cada resultado: el Python real del paquete <code>markov_one/</code>, el mismo del notebook y del artículo. "
         "Cada bloque tiene botón para copiar (arriba a la derecha).")
    for i, (titulo, meta, fns, nota) in enumerate(CODIGOS):
        with st.expander(titulo, expanded=(i == 0)):
            sub(f"{esc(meta)} · {esc(nota)}")
            st.code("\n\n".join(inspect.getsource(fn).rstrip() for fn in fns), language=None)
    html_('<div class="sec">Ver un archivo completo</div>')
    archivos = {"dashboard.py (esta aplicación)": RUTA / "dashboard.py", "mejoras.py (exportar Excel y PDF)": RUTA / "mejoras.py",
                **{f"markov_one/{p.name}": p for p in sorted((RUTA / "markov_one").glob("*.py"))}}
    nombre = st.selectbox("Archivo", list(archivos))
    st.code(archivos[nombre].read_text(encoding="utf-8"), language=None)


# ----------------------------------------------------------------------- informe
def pestana_informe(d, completo, r, sem, premio, perdida, umbral, lab, labini, labmeses, diag, fuente):
    idea("Reúne todos los resultados y gráficas de las demás pestañas, con los parámetros actuales (período, semilla, estado inicial, meses y réplicas). "
         "Para imprimir o guardar como PDF: usa Ctrl+P (Cmd+P en Mac) con esta pestaña abierta.")
    if st.session_state.get("oscuro", False):
        st.info("Estás en modo oscuro: para imprimir, cambia a modo claro (las gráficas conservan sus colores).")
    rel, pred, chi2, pp = ve(d, r)
    ini, meses, reps = st.session_state.get("sim_ini", 0), st.session_state.get("sim_meses", 12), st.session_state.get("replicas", 10_000)
    hoy = date.today().strftime("%d/%m/%Y")
    html_(f'<div class="eyebrow">UASD · Maestría en Ciencias de Datos e Inteligencia Artificial</div>'
          f'<div class="titulo" style="font-size:26px">Informe de resultados: disponibilidad del servicio eléctrico</div>'
          f'<p class="rep-meta">Fuente: {esc(fuente)} · {d.fecha.min():%m/%Y}–{d.fecha.max():%m/%Y} ({len(d)} meses, {len(d) - 1} transiciones) · semilla {sem} · {hoy}</p>')
    with tarjeta():
        html_(f'<p style="margin:0"><b>Conclusión.</b> {rel[0].upper() + rel[1:]}, {pred}. A largo plazo la disponibilidad se reparte '
              + ", ".join(f"{n.lower()} {f(100 * v, 1)} %" for n, v in zip(NOMBRES, r["pi"])) +
              f" y se estabiliza en unos {markov.meses_hasta_convergencia(r['P'])} meses. Con solo {len(d) - 1} transiciones repartidas en 9 casillas, las probabilidades de la matriz son aproximadas.</p>")
    html_('<div class="rep-sec">1. Datos y probabilidad</div>')
    pestana_datos(d, r, interactivo=False)
    html_('<div class="rep-sec">2. Distribuciones</div>')
    pestana_distribuciones(r, interactivo=False)
    html_('<div class="rep-sec">3. Cadena de Markov</div>')
    pestana_markov(r, interactivo=False)
    html_(f'<div class="rep-sec">4. Simulación Monte Carlo</div>')
    sub(f"Desde «{NOMBRES[ini].lower()}», {meses} meses, {reps:,} réplicas.")
    pestana_simulacion(r, sem, interactivo=False)
    html_('<div class="rep-sec">5. Diagnóstico del modelo</div>')
    pestana_diagnostico(d, completo, r, sem, interactivo=False)
    html_('<div class="rep-sec">6. Laboratorio</div>')
    pestana_lab(r, interactivo=False)
    html_('<div class="rep-sec noprint">Descargas</div>')
    with st.container():
        if st.checkbox("Preparar archivos de resultados (Excel y PDF)"):
            tablas = mejoras.resultados(d, r, ini, meses, reps, sem, premio, perdida, umbral, lab, labini, labmeses, diag, fuente)
            a, b = st.columns(2)
            a.download_button("Descargar Excel", mejoras.excel(tablas), "resultados.xlsx")
            b.download_button("Descargar PDF", mejoras.pdf(tablas), "resultados.pdf", mime="application/pdf")
            st.caption("El PDF reúne todas las tablas y gráficas; ábrelo y usa Ctrl+P si quieres imprimirlo.")


# =========================================================================== PRINCIPAL
def main():
    st.set_page_config(page_title="Disponibilidad eléctrica ONE", page_icon="⚡", layout="wide")
    p = paleta()
    st.markdown(css(p), unsafe_allow_html=True)

    cab, interruptor = st.columns([4, 1])
    with cab:
        html_('<p class="eyebrow">UASD | Maestría en Ciencias de Datos e Inteligencia Artificial</p>'
              '<div class="titulo">Disponibilidad del servicio eléctrico</div>'
              '<p class="lead" style="font-size:15px">Análisis de los datos mensuales de la ONE mediante probabilidades y cadenas de Markov. '
              'Los niveles son relativos a la serie, no estándares regulatorios.</p>')
    with interruptor:
        st.toggle("Modo oscuro", key="oscuro", help="Cambia entre tema claro y oscuro")

    st.sidebar.header("Parámetros del estudio")
    fuente = st.sidebar.radio("Fuente", ["Datos históricos ONE", "Archivo personalizado"])
    try:
        if fuente == "Archivo personalizado":
            archivo = st.sidebar.file_uploader("CSV o Excel", type=["csv", "xlsx"])
            st.sidebar.caption("Columnas fecha, ASAI (0–1), SAIFI; también Excel anual original ONE.")
            if archivo is None:
                st.info("Sube un archivo en la barra lateral para continuar.")
                st.stop()
            completo = mejoras.cargar_archivo(archivo.getvalue(), archivo.name)
            fuente = archivo.name
            anos = sorted(completo.fecha.dt.year.unique())
            inicio = st.sidebar.selectbox("Año inicial", anos)
            posibles = [a for a in anos if a >= inicio]
            fin = st.sidebar.selectbox("Año final", posibles, index=len(posibles) - 1)
            d = completo[completo.fecha.dt.year.between(inicio, fin)].reset_index(drop=True)
        else:
            completo = cargar_datos()
            inicio = st.sidebar.selectbox("Período de ajuste", ["2021", "2019", "2022"], format_func=lambda a: f"{a}–2025",
                                          help="Meses que usa el modelo. El principal es 2021–2025 (60 meses).")
            d = datos.periodo(completo, inicio)
        r = mejoras.preparar(d)
    except (ValueError, TypeError, KeyError, IndexError) as e:
        st.error(f"No se pudo procesar: {e}")
        st.stop()
    semilla = int(st.sidebar.number_input("Semilla", 0, 100_000, 42, help="Fija el azar de las simulaciones y de los valores p. Con 42 salen las cifras del notebook."))
    st.sidebar.caption(f"{len(d)} meses · {len(d) - 1} transiciones · generador PCG64, semilla {semilla}")

    nombres = ["Inicio", "Datos y probabilidad", "Distribuciones", "Markov", "Simulación", "Diagnóstico", "Laboratorio", "Código", "Informe"]
    t0, t1, t2, t3, t4, t5, t6, t7, t8 = st.tabs(nombres)
    with t0:
        pestana_inicio(d, r, fuente)
    with t1:
        premio, perdida = pestana_datos(d, r)
    with t2:
        umbral = pestana_distribuciones(r)
    with t3:
        pestana_markov(r)
    with t4:
        pestana_simulacion(r, semilla)
    with t5:
        diag = pestana_diagnostico(d, completo, r, semilla)
    with t6:
        lab, labini, labmeses = pestana_lab(r)
    with t7:
        pestana_codigo()
    with t8:
        pestana_informe(d, completo, r, semilla, premio, perdida, umbral, lab, labini, labmeses, diag, fuente)

    st.divider()
    st.caption(f"Fuente: {fuente}")
    with st.expander("Integrantes del equipo"):
        st.write("Dishley Sylvain · Mildred P. Pena · Aderson Alcántara · Rosaly Balbuena · Jonathan Lorenzo Contrera")


main()
