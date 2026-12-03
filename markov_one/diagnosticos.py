"""Pruebas de dependencia y memoria, sensibilidad temporal y validación predictiva.

Estas funciones evalúan *cuándo falla* el supuesto de Markov y cuánto confiar en el modelo.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from . import SEMILLA
from .markov import (N_ESTADOS, ajustar, contar_transiciones, discretizar, distancia_variacion_total,
                     estacionaria, matriz_transicion)
from .simulacion import simular_cadena


# --------------------------------------------------------------- ¿importa el mes anterior?
def prueba_dependencia(estados, replicas: int = 5000, semilla: int = SEMILLA) -> dict:
    """Prueba chi cuadrada de independencia entre el estado de un mes y el del siguiente.

    H0: los estados de meses consecutivos son independientes (i.i.d.)   vs
    H1: el estado siguiente depende del actual (cadena de Markov de primer orden).
    Es la prueba de Anderson y Goodman (1957) para u = 0 contra r = 1. Estadístico
    chi2 = sum (N_ij - E_ij)^2 / E_ij  con  E_ij = N_i+ N_+j / N,  y (3-1)(3-1) = 4 grados de
    libertad. Como verificación se da también un valor p por permutación de la serie (bajo
    H0 cualquier orden de los meses es igualmente probable).
    """
    estados = np.asarray(estados)
    N = contar_transiciones(estados)
    chi2, p_asintotico, gl, esperadas = stats.chi2_contingency(N, correction=False)
    rng = np.random.default_rng(semilla)
    mayores = 0
    for _ in range(replicas):
        Nz = contar_transiciones(rng.permutation(estados))
        e = Nz.sum(axis=1)[:, None] * Nz.sum(axis=0)[None, :] / Nz.sum()
        mayores += np.sum((Nz - e) ** 2 / e) >= chi2
    return {"chi2": float(chi2), "gl": int(gl), "p_asintotico": float(p_asintotico),
            "p_permutacion": float((1 + mayores) / (1 + replicas)),
            "esperadas_minima": float(esperadas.min())}


def estadistico_memoria(z) -> float:
    """G^2 de razón de verosimilitudes: ¿el estado siguiente depende de los dos anteriores
    más allá del último?  G^2 = 2 sum n_ijk log(n_ijk / e_ijk),  e_ijk = n_ij+ n_+jk / n_+j+."""
    triples = np.zeros((N_ESTADOS,) * 3, dtype=int)
    np.add.at(triples, (z[:-2], z[1:-1], z[2:]), 1)
    pares_siguientes = triples.sum(axis=0)                 # n_+jk
    pares_previos = triples.sum(axis=2)                    # n_ij+
    centro = pares_siguientes.sum(axis=1)                  # n_+j+
    esperado = np.divide(pares_previos[:, :, None] * pares_siguientes[None, :, :], centro[None, :, None],
                         out=np.zeros(triples.shape), where=centro[None, :, None] > 0)
    usar = (triples > 0) & (esperado > 0)
    return float(2 * np.sum(triples[usar] * np.log(triples[usar] / esperado[usar])))


def prueba_memoria(estados, replicas: int = 999, semilla: int = SEMILLA) -> tuple[float, float]:
    """Diagnóstico de memoria de orden mayor con valor p por Monte Carlo paramétrico.

    Con celdas escasas la aproximación chi cuadrada no es confiable; se generan ``replicas``
    series de la misma longitud bajo la cadena de primer orden ajustada y se compara su G^2
    con el observado. Devuelve (G^2 observado, valor p). Un p grande indica que no se detecta
    memoria adicional; no demuestra que el proceso sea de Markov.
    """
    estados = np.asarray(estados)
    P = matriz_transicion(contar_transiciones(estados))
    observado = estadistico_memoria(estados)
    rng = np.random.default_rng(semilla)
    mayores = 0
    for _ in range(replicas):
        z = [estados[0]]
        for _ in range(len(estados) - 1):
            z.append(rng.choice(N_ESTADOS, p=P[z[-1]]))
        mayores += estadistico_memoria(np.array(z)) >= observado
    return observado, float((1 + mayores) / (1 + replicas))


# ----------------------------------------------------------------- sensibilidad temporal
def sensibilidad_ventanas(d, inicios=(2019, 2021, 2022), fin: str = "2025-12-31") -> list[dict]:
    """Reajusta el modelo con distintas ventanas de inicio y reporta la distribución estacionaria.

    Los terciles se recalculan en cada ventana: las diferencias combinan cambios de umbral y
    cambios de dinámica.
    """
    filas = []
    for inicio in inicios:
        w = d[d["fecha"].between(str(inicio), fin)]
        modelo = ajustar(w["ASAI"].to_numpy())
        filas.append({"inicio": int(inicio), "meses": int(len(w)), "transiciones": int(modelo.N.sum()),
                      "limites": modelo.limites.tolist(), "pi": estacionaria(modelo.P).tolist()})
    return filas


# --------------------------------------------------------------------- validación temporal
def validacion_temporal(d, corte: str = "2025") -> dict:
    """Entrena con los meses anteriores a ``corte`` y evalúa en los posteriores.

    Los límites de los estados se aprenden solo con el entrenamiento (sin usar información
    futura). Para cada mes de prueba se predice el estado a partir del mes anterior real y se
    compara con dos referencias sencillas:
      * persistencia: «el próximo mes será igual que este»;
      * equiprobable: probabilidad 1/3 para cada estado.
    Métricas: acierto de la categoría más probable y puntaje de Brier multiclase
    (suma de cuadrados entre la distribución predicha y el estado real; menor es mejor).
    """
    entrenamiento = d[d["fecha"] < corte]
    prueba = d[d["fecha"] >= corte]
    modelo = ajustar(entrenamiento["ASAI"].to_numpy())
    _, z = discretizar(prueba["ASAI"].to_numpy(), modelo.limites)
    anterior = np.r_[modelo.estados[-1], z[:-1]]
    reales = np.eye(N_ESTADOS)[z]
    brier = lambda predicha: float(np.mean(np.sum((predicha - reales) ** 2, axis=1)))  # noqa: E731
    return {"meses_prueba": int(len(z)),
            "acierto_markov": float(np.mean(modelo.P[anterior].argmax(axis=1) == z)),
            "acierto_persistencia": float(np.mean(anterior == z)),
            "brier_markov": brier(modelo.P[anterior]),
            "brier_persistencia": brier(np.eye(N_ESTADOS)[anterior]),
            "brier_equiprobable": brier(np.full((len(z), N_ESTADOS), 1 / N_ESTADOS))}


# ------------------------------------------------------------- precisión de la simulación
def error_monte_carlo(P, exacta, inicial: int = 0, pasos: int = 12, replicas=(100, 1_000, 10_000, 50_000),
                      semillas=(SEMILLA,)) -> list[dict]:
    """Error máximo |frecuencia simulada - probabilidad exacta| y media de meses bajos.

    Con varias semillas se reporta el error promedio, que decrece como 1/sqrt(R); con una sola
    semilla el error realizado puede no decrecer de forma monótona.
    """
    filas = []
    for R in replicas:
        errores, medias = [], []
        for semilla in semillas:
            frecuencias, bajos = simular_cadena(P, inicial, pasos, R, semilla)
            errores.append(np.max(np.abs(frecuencias - exacta)))
            medias.append(bajos.mean())
        filas.append({"replicas": int(R), "error_maximo": float(np.mean(errores)),
                      "media_meses_bajos": float(np.mean(medias)),
                      "cota_error_estandar": float(0.5 / np.sqrt(R))})
    return filas


def curva_convergencia(P, t_max: int = 20) -> np.ndarray:
    """TV(e_i P^t, pi) para cada estado inicial i y t = 0..t_max (matriz (t_max+1) x 3)."""
    pi = estacionaria(P)
    potencia = np.eye(np.asarray(P).shape[0])
    curva = [[distancia_variacion_total(fila, pi) for fila in potencia]]
    for _ in range(t_max):
        potencia = potencia @ P
        curva.append([distancia_variacion_total(fila, pi) for fila in potencia])
    return np.array(curva)


# ------------------------------------------------------------- incertidumbre de la estimación
def incertidumbre_parametros(N, replicas: int = 5_000, semilla: int = SEMILLA) -> dict:
    """Bootstrap paramétrico de las filas de P: cada fila i se remuestrea como Multinomial(n_i, P_i).

    Con pocas transiciones (59 repartidas en 9 casillas) las probabilidades estimadas son inciertas;
    esta función cuantifica cuánto se mueven ``pi`` y el segundo autovalor al repetir la estimación.
    Devuelve los percentiles 2.5 % y 97.5 % de cada componente de pi, de |lambda_2| y de cada P_ij.
    """
    N = np.asarray(N, dtype=int)
    P = matriz_transicion(N)
    rng = np.random.default_rng(semilla)
    n_i = N.sum(axis=1)
    pis, lambdas, Ps = [], [], []
    for _ in range(replicas):
        Nb = np.vstack([rng.multinomial(n_i[i], P[i]) for i in range(N.shape[0])])
        Pb = matriz_transicion(Nb)
        pis.append(estacionaria(Pb))
        lambdas.append(abs(np.sort(np.abs(np.linalg.eigvals(Pb)))[-2]))
        Ps.append(Pb)
    percentiles = lambda a: np.percentile(a, [2.5, 97.5], axis=0).tolist()  # noqa: E731
    return {"pi": percentiles(pis), "lambda2": percentiles(lambdas), "P": percentiles(Ps), "replicas": replicas}
