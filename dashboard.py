"""Panel interactivo (Streamlit) del modelo de disponibilidad eléctrica.

Ejecutar:  streamlit run dashboard.py
Cada pestaña muestra los ejes temáticos que cubre (ver README.md, tabla de trazabilidad).
"""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from markov_one import datos, diagnosticos, markov, simulacion, variables
from markov_one.analisis import analizar

NOMBRES = markov.NOMBRES_ESTADOS
RUTA_DATOS = Path(__file__).with_name("datos") / "datos.csv"


@st.cache_data
def cargar_datos() -> pd.DataFrame:
    return datos.cargar(RUTA_DATOS)


def tabla(matriz, filas=NOMBRES, columnas=NOMBRES) -> pd.DataFrame:
    return pd.DataFrame(np.asarray(matriz), index=filas, columns=columnas)


def pestana_datos(d, r):
    """Ejes 1-4: variable aleatoria finita, esperanza y dispersión."""
    c1, c2, c3 = st.columns(3)
    c1.metric("Disponibilidad media E[X]", f"{100 * r['media']:.4f} %")
    c2.metric("Desviación σ", f"{100 * r['desviacion']:.4f} p.p.")
    c3.metric("Meses / transiciones", f"{len(d)} / {int(r['N'].sum())}")
    serie = d[["fecha", "ASAI"]].copy()
    serie["ASAI"] *= 100
    st.subheader("Disponibilidad mensual")
    st.altair_chart(alt.Chart(serie).mark_line(color="#087E86", point=True).encode(
        x=alt.X("fecha:T", title="Mes"),
        y=alt.Y("ASAI:Q", title="ASAI (%)", scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("fecha:T", title="Mes", format="%m/%Y"),
                 alt.Tooltip("ASAI:Q", format=".4f")]
    ).properties(height=300), use_container_width=True)
    st.caption("El eje vertical no comienza en cero para distinguir las variaciones mensuales.")
    st.write("**Límites de los estados** (terciles; relativos a la serie, no normas oficiales):",
             [f"{100 * v:.4f} %" for v in r["limites"]])
    st.write("**Función de masa de S**")
    st.dataframe(tabla([r["p_estados"]], filas=["P(S = i)"]))
    p_alta = r["p_estados"][2]
    st.write("**Juego hipotético:** premio 1 en alta y pérdida 0.5 en otro caso → "
             f"E[G] = {variables.juego(p_alta)[0]:.4f}, Var(G) = {variables.juego(p_alta)[1]:.4f}. "
             f"Con premio 2, E[G] = {variables.juego(p_alta, 2.0)[0]:.4f}.")


def pestana_distribuciones(r):
    """Ejes 5-10: conjunta, independencia, transformación, variable continua y FDA."""
    st.write("**Conjunta** estado × frecuencia de interrupciones (F = 1 si SAIFI ≥ mediana)")
    st.dataframe(tabla(r["conjunta"], columnas=["F = 0", "F = 1"]))
    st.write("**Producto de marginales** (lo que se vería si fueran independientes)")
    st.dataframe(tabla(r["producto_marginales"], columnas=["F = 0", "F = 1"]))
    st.caption("No factoriza: hay dependencia empírica. Cov = 0 no bastaría para concluir independencia.")
    x = r["x"]
    st.write(f"**Y = 1 − X** (indisponibilidad calculada): E[Y] = {1 - x.mean():.6f}, Var(Y) = Var(X) = {x.var():.3e}")
    a, b = variables.ajustar_beta(x)
    st.write(f"**Modelo continuo:** X ~ Beta({a:.2f}, {b:.2f}); entonces Y ~ Beta({b:.2f}, {a:.2f}).")
    t = np.linspace(x.min(), x.max(), 200)
    fda = pd.DataFrame({"FDA empírica": [variables.fda_empirica(x, v) for v in t],
                        "FDA Beta": variables.fda_beta(t, a, b)}, index=t * 100)
    st.line_chart(fda, x_label="ASAI (%)", y_label="P(X ≤ a)")


def pestana_markov(r):
    """Ejes 14-20: matrices, distribución de estados, regularidad y estacionariedad."""
    c1, c2 = st.columns(2)
    c1.write("**Conteos de transición N**")
    c1.dataframe(tabla(r["N"]))
    c2.write("**Matriz de transición P**")
    c2.dataframe(tabla(r["P"]))
    st.write(f"¿P estocástica por filas? **{markov.es_matriz_estocastica(r['P'])}** · "
             f"¿regular? **{markov.es_regular(r['P'])}** · autovalores: {np.round(r['autovalores'], 4).tolist()}")
    st.write("**Distribución estacionaria π** (única si P es regular):")
    st.dataframe(tabla([r["pi"]], filas=["π"]))
    inicial = st.selectbox("Estado inicial", range(3), format_func=lambda i: NOMBRES[i], key="inicial")
    meses = st.slider("Meses", 1, 60, 12, key="meses")
    trayectoria = markov.trayectoria_distribuciones(np.eye(3)[inicial], r["P"], meses)
    st.line_chart(pd.DataFrame(trayectoria, columns=NOMBRES), x_label="mes t", y_label="π(t) = π(0)Pᵗ")
    return inicial, meses


def pestana_simulacion(d, r, inicial, meses):
    """Ejes 11-13: Monte Carlo, LGN, TLC y reproducibilidad."""
    c1, c2 = st.columns(2)
    replicas = c1.select_slider("Réplicas Monte Carlo", [100, 1_000, 10_000, 50_000], value=10_000)
    semilla = int(c2.number_input("Semilla", 0, 100_000, 42))
    exacta = markov.evolucion(np.eye(3)[inicial], r["P"], meses)
    mc, bajos = simulacion.simular_cadena(r["P"], inicial, meses, replicas, semilla)
    st.bar_chart(pd.DataFrame({"Exacta": exacta, "Simulada": mc}, index=NOMBRES))
    st.write(f"Error máximo: **{np.max(np.abs(mc - exacta)):.5f}** (cota del error estándar por estado "
             f"{0.5 / np.sqrt(replicas):.5f}). E[meses en baja]: exacta {markov.esperanza_visitas(r['P'], inicial, meses):.3f}, "
             f"simulada {bajos.mean():.3f}.")
    st.write("**Distribución del número de meses en baja (K)**")
    st.bar_chart(pd.Series(np.bincount(bajos, minlength=meses + 1) / replicas, name="P(K = k)"))
    st.write("**LGN:** promedio acumulado de extracciones independientes")
    st.line_chart(pd.Series(simulacion.promedio_acumulado(r["x"], replicas, semilla) * 100, name="promedio (%)"))
    medias = simulacion.medias_muestrales(r["x"], 30, 5_000, semilla)
    histograma, bordes = np.histogram(medias * 100, bins=25)
    st.write("**TLC:** 5 000 medias de tamaño 30")
    st.bar_chart(pd.Series(histograma, index=np.round(bordes[:-1], 3)))
    st.write(f"Desviación observada {medias.std():.6f} · teórica σ/√30 = {r['desviacion'] / np.sqrt(30):.6f}")


def pestana_diagnostico(d):
    """Cuándo falla el supuesto de Markov, sensibilidad y validación predictiva."""
    r = analizar(d)
    dep = diagnosticos.prueba_dependencia(r["estados"], replicas=2_000)
    st.write(f"**Dependencia entre meses consecutivos:** χ² = {dep['chi2']:.3f} ({dep['gl']} gl), "
             f"p = {dep['p_asintotico']:.4f}; por permutación p = {dep['p_permutacion']:.4f}.")
    g2, p = diagnosticos.prueba_memoria(r["estados"])
    st.write(f"**Memoria de orden mayor:** G² = {g2:.3f}, p Monte Carlo = {p:.3f} (no se detecta; no prueba Markov).")
    val = diagnosticos.validacion_temporal(d, "2025")
    st.write(f"**Validación 2025** ({val['meses_prueba']} meses): acierto Markov {val['acierto_markov']:.3f}, "
             f"persistencia {val['acierto_persistencia']:.3f}; Brier Markov {val['brier_markov']:.4f}, "
             f"equiprobable {val['brier_equiprobable']:.4f}. La matriz es regular, pero no supera a la persistencia.")


def main():
    st.set_page_config(page_title="Disponibilidad eléctrica ONE", layout="wide")
    st.markdown("""<style>
    .block-container {padding-top: 2.6rem; padding-bottom: 2rem;}
    h1 {font-size: 2rem !important;}
    h2 {font-size: 1.35rem !important;}
    </style>""", unsafe_allow_html=True)
    st.caption("UASD | Maestría en Ciencias de Datos e Inteligencia Artificial")
    st.title("Disponibilidad del servicio eléctrico")
    st.write("Análisis de los datos mensuales de la ONE mediante probabilidades y cadenas de Markov.")
    st.caption("Modelo mensual de Markov | los niveles son relativos a la serie, no estándares regulatorios")
    st.sidebar.header("Parámetros del estudio")
    completo = cargar_datos()
    inicio = st.sidebar.selectbox("Período de ajuste", ["2021", "2019", "2022"], format_func=lambda a: f"{a}–2025")
    st.sidebar.caption("El período seleccionado determina los datos utilizados para estimar el modelo.")
    d = datos.periodo(completo, inicio)
    r = analizar(d)

    t1, t2, t3, t4, t5 = st.tabs(["Datos y probabilidad", "Distribuciones", "Markov", "Simulación", "Diagnóstico"])
    with t1:
        pestana_datos(d, r)
    with t2:
        pestana_distribuciones(r)
    with t3:
        inicial, meses = pestana_markov(r)
    with t4:
        pestana_simulacion(d, r, inicial, meses)
    with t5:
        pestana_diagnostico(d)
    st.divider()
    st.caption("Fuente: Oficina Nacional de Estadística (ONE), indicadores de calidad del sector eléctrico nacional.")
    with st.expander("Integrantes del equipo"):
        st.write("Dishley Sylvain · Mildred P. Pena · Aderson Alcántara · Rosaly Balbuena · Jonathan Lorenzo Contrera · Máximo Herrera")


main()
