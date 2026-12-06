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
import mejoras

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
    premio = st.number_input("Premio", 0.0, 100.0, 1.0)
    perdida = st.number_input("Pérdida", 0.0, 100.0, 0.5)
    p_alta = r["p_estados"][2]
    g,v = variables.juego(p_alta,premio,perdida)
    st.write(f"Esperanza del juego: {g:.4f} · Varianza: {v:.4f}")
    return premio, perdida


def pestana_distribuciones(r):
    """Ejes 5-10: conjunta, independencia, transformación, variable continua y FDA."""
    st.write("**Conjunta** estado × frecuencia de interrupciones (F = 1 si SAIFI ≥ mediana)")
    st.dataframe(tabla(r["conjunta"], columnas=["F = 0", "F = 1"]))
    st.write("**Producto de marginales** (lo que se vería si fueran independientes)")
    st.dataframe(tabla(r["producto_marginales"], columnas=["F = 0", "F = 1"]))
    st.caption("Las tablas permiten comparar la independencia empírica; covarianza cero no basta para concluir independencia.")
    x = r["x"]
    st.write(f"**Y = 1 − X** (indisponibilidad calculada): E[Y] = {1 - x.mean():.6f}, Var(Y) = Var(X) = {x.var():.3e}")
    a, b = variables.ajustar_beta(x)
    st.write(f"**Modelo continuo:** X ~ Beta({a:.2f}, {b:.2f}); entonces Y ~ Beta({b:.2f}, {a:.2f}).")
    t = np.linspace(x.min(), x.max(), 200)
    fda = pd.DataFrame({"FDA empírica": [variables.fda_empirica(x, v) for v in t],
                        "FDA Beta": variables.fda_beta(t, a, b)}, index=t * 100)
    st.line_chart(fda, x_label="ASAI (%)", y_label="P(X ≤ a)")
    umbral = st.number_input("Umbral ASAI (%)", 0.0, 100.0, 98.0)/100
    st.write(f"FDA empírica: {variables.fda_empirica(x,umbral):.4f} · Beta: {variables.fda_beta(umbral,a,b):.4f} · KS: {variables.estadistico_ks(x,a,b):.4f}")
    st.caption("Beta es un modelo ilustrativo; no garantiza buen ajuste.")
    return umbral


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
    st.dataframe(pd.DataFrame(trayectoria, columns=NOMBRES))
    st.write(f"Convergencia (TV < 0.001): {markov.meses_hasta_convergencia(r['P'])} meses")
    st.line_chart(pd.DataFrame(diagnosticos.curva_convergencia(r["P"]),columns=NOMBRES))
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

    return replicas, semilla

@st.cache_data
def calcular_diagnostico(estados, semilla):
    return diagnosticos.prueba_dependencia(estados, replicas=2000, semilla=semilla), diagnosticos.prueba_memoria(estados,semilla=semilla)

def pestana_diagnostico(d, completo, r, semilla):
    """Cuándo falla el supuesto de Markov, sensibilidad y validación predictiva."""
    dep,(g2,p) = calcular_diagnostico(r["estados"],semilla)
    st.write(dep)
    st.write(f"Memoria adicional: G²={g2:.3f}, p={p:.3f}. No detectar memoria no demuestra Markov.")
    out={**dep,"G2":g2,"p_memoria":p}
    corte=str(d.fecha.max().year)
    try:
        if (d.fecha < corte).sum()<12: raise ValueError("Entrenamiento insuficiente")
        val=diagnosticos.validacion_temporal(d,corte)
        st.write(f"Validación temporal: {corte}. Brier menor es mejor.")
        st.dataframe(pd.DataFrame([val])); out.update(val)
    except ValueError as e: st.info(str(e))
    filas=[]
    for inicio in sorted(completo.fecha.dt.year.unique()):
        w=completo[(completo.fecha.dt.year>=inicio)&(completo.fecha<=d.fecha.max())]
        if len(w)<24: continue
        try:
            m=markov.ajustar(w.ASAI)
            if markov.es_regular(m.P): filas.append([inicio,len(w),*m.limites,*markov.estacionaria(m.P)])
        except ValueError: pass
    st.write("Sensibilidad: los terciles se recalculan por ventana.")
    st.dataframe(pd.DataFrame(filas,columns=["Inicio","Meses","Tercil 1","Tercil 2",*NOMBRES]))
    return out

def laboratorio(r):
    presets={"Estimada":r["P"],"Memoria fuerte":[[.8,.15,.05],[.1,.8,.1],[.05,.15,.8]],"Sin memoria":[[.4,.3,.3]]*3,"Baja absorbente":[[1,0,0],[.3,.4,.3],[.2,.3,.5]],"Ciclo fijo":[[0,1,0],[0,0,1],[1,0,0]]}
    nombre=st.selectbox("Escenario",list(presets)); base=np.array(presets[nombre]); P=[]
    for i,n in enumerate(NOMBRES):
        c1,c2=st.columns(2); a=c1.number_input(f"{n} → Baja",0.,1.,float(base[i,0]),key=f"{nombre}{i}a"); b=c2.number_input(f"{n} → Media",0.,1.,float(base[i,1]),key=f"{nombre}{i}b")
        if a+b>1+1e-10: st.warning("La suma excede 1; se conserva la fila del escenario hasta corregirla."); P.append(base[i])
        else: P.append([a,b,max(0,1-a-b)])
    P=np.array(P); st.dataframe(tabla(P)); reg=markov.es_regular(P)
    st.write(f"Regular: {reg} · Autovalores: {np.linalg.eigvals(P)}")
    if np.linalg.matrix_rank(np.vstack([P.T-np.eye(3),np.ones(3)]))==3: st.dataframe(tabla([markov.estacionaria(P)],filas=["π"]))
    else: st.info("No hay una distribución estacionaria única.")
    if not reg: st.caption("No se garantiza convergencia desde todos los estados.")
    ini=st.selectbox("Estado inicial del laboratorio",range(3),format_func=lambda i:NOMBRES[i]); t=st.slider("Meses del laboratorio",1,60,20)
    st.line_chart(pd.DataFrame(markov.trayectoria_distribuciones(np.eye(3)[ini],P,t),columns=NOMBRES))
    return P,ini,t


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
    fuente=st.sidebar.radio("Fuente",["Datos históricos ONE","Archivo personalizado"])
    try:
        if fuente=="Archivo personalizado":
            archivo=st.sidebar.file_uploader("CSV o Excel",type=["csv","xlsx"])
            st.sidebar.caption("Columnas fecha, ASAI (0–1), SAIFI; también Excel anual original ONE.")
            if archivo is None: st.stop()
            completo=mejoras.cargar_archivo(archivo.getvalue(),archivo.name)
            fuente=archivo.name
            anos=sorted(completo.fecha.dt.year.unique()); inicio=st.sidebar.selectbox("Año inicial",anos); fin=st.sidebar.selectbox("Año final",[a for a in anos if a>=inicio],index=len([a for a in anos if a>=inicio])-1)
            d=completo[completo.fecha.dt.year.between(inicio,fin)].reset_index(drop=True)
        else:
            completo=cargar_datos(); inicio=st.sidebar.selectbox("Período de ajuste",["2021","2019","2022"],format_func=lambda a:f"{a}–2025"); d=datos.periodo(completo,inicio)
        r=mejoras.preparar(d)
    except (ValueError,TypeError,KeyError,IndexError) as e:
        st.error(f"No se pudo procesar: {e}"); st.stop()
    t1,t2,t3,t4,t5,t6=st.tabs(["Datos y probabilidad","Distribuciones","Markov","Simulación","Diagnóstico","Laboratorio"])
    with t1: premio,perdida=pestana_datos(d,r)
    with t2: umbral=pestana_distribuciones(r)
    with t3: inicial,meses=pestana_markov(r)
    with t4: replicas,semilla=pestana_simulacion(d,r,inicial,meses)
    with t5: diag=pestana_diagnostico(d,completo,r,semilla)
    with t6: lab,labini,labmeses=laboratorio(r)
    with st.expander("Exportar e imprimir resultados"):
        if st.checkbox("Preparar archivos de resultados"):
            tablas=mejoras.resultados(d,r,inicial,meses,replicas,semilla,premio,perdida,umbral,lab,labini,labmeses,diag,fuente)
            st.download_button("Descargar Excel",mejoras.excel(tablas),"resultados.xlsx")
            st.download_button("Descargar PDF para imprimir",mejoras.pdf(tablas),"resultados.pdf",mime="application/pdf")
            st.caption("Abra el PDF y use Ctrl+P para imprimir todas las secciones.")
    st.divider()
    st.caption(f"Fuente: {fuente}")
    with st.expander("Integrantes del equipo"):
        st.write("Dishley Sylvain · Mildred P. Pena · Aderson Alcántara · Rosaly Balbuena · Jonathan Lorenzo Contrera")


main()
