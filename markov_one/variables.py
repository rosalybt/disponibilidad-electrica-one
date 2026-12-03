"""Ejes 1-10: variables aleatorias, esperanza, varianza, conjunta, independencia,
transformaciones, variables continuas y función de distribución acumulativa (FDA).

Espacio muestral empírico: los n meses observados con probabilidad uniforme 1/n. Sobre él se
definen X = ASAI del mes (continua) y S = estado de disponibilidad (discreta finita).
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from . import SEMILLA


# ----------------------------------------------------------- ejes 1-4: V.A. finita, E, Var
def momentos(x) -> tuple[float, float, float]:
    """Media (esperanza empírica), varianza y desviación con divisor n.

    Con divisor n (no n-1) porque se calculan los momentos de la distribución empírica
    exacta, que asigna probabilidad 1/n a cada mes.
    """
    x = np.asarray(x, dtype=float)
    media = x.mean()
    varianza = np.mean((x - media) ** 2)  # E[(X - E[X])^2]
    return float(media), float(varianza), float(np.sqrt(varianza))


def pmf(estados, n_estados: int = 3) -> np.ndarray:
    """Función de masa p_S(j) = (#meses con S = j) / n."""
    return np.bincount(np.asarray(estados), minlength=n_estados) / len(estados)


def esperanza_discreta(probabilidades) -> float:
    """E[S] = sum_j j * p_S(j) para una V.A. con valores 0, 1, ..., k-1."""
    p = np.asarray(probabilidades, dtype=float)
    return float(np.sum(np.arange(len(p)) * p))


def juego(p_alta: float, premio: float = 1.0, perdida: float = 0.5) -> tuple[float, float]:
    """Juego hipotético: se gana ``premio`` si el mes es de disponibilidad alta y se pierde
    ``perdida`` en otro caso. Devuelve (E[G], Var(G)).

    E[G] = premio*p - perdida*(1-p);   Var(G) = (premio+perdida)^2 * p * (1-p).
    """
    esperanza = premio * p_alta - perdida * (1 - p_alta)
    varianza = (premio + perdida) ** 2 * p_alta * (1 - p_alta)
    return float(esperanza), float(varianza)


def premio_justo(p_alta: float, perdida: float = 0.5) -> float:
    """Premio que vuelve justo el juego (E[G] = 0):  premio = perdida * (1-p) / p."""
    return perdida * (1 - p_alta) / p_alta


# ------------------------------------------------------- ejes 5-6: conjunta e independencia
def indicador_frecuencia(saifi) -> np.ndarray:
    """F = 1 si el SAIFI del mes alcanza o supera la mediana de la serie; 0 en otro caso."""
    saifi = np.asarray(saifi, dtype=float)
    return (saifi >= np.median(saifi)).astype(int)


def distribucion_conjunta(estados, f, n_estados: int = 3) -> np.ndarray:
    """Tabla conjunta p(S = i, F = k) como frecuencias relativas (n_estados x 2)."""
    J = np.zeros((n_estados, 2))
    np.add.at(J, (np.asarray(estados), np.asarray(f)), 1 / len(estados))
    return J


def producto_marginales(J) -> np.ndarray:
    """Tabla que tendría la conjunta si S y F fueran independientes: p_S(i) * p_F(k)."""
    return np.outer(J.sum(axis=1), J.sum(axis=0))


def discrepancia_pearson(J, n: int) -> float:
    """Estadístico de Pearson  sum (O - E)^2 / E  entre la conjunta observada y el producto
    de marginales. Es una medida de distancia; como los meses pueden ser dependientes en el
    tiempo, no se interpreta con un valor p convencional."""
    observado = np.asarray(J) * n
    esperado = producto_marginales(J) * n
    return float(np.sum((observado - esperado) ** 2 / esperado))


def covarianza(a, b) -> float:
    """Cov(A, B) = E[AB] - E[A]E[B] con divisor n. Cov = 0 no implica independencia."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.mean(a * b) - a.mean() * b.mean())


# ------------------------------------------------------------ eje 7: función de una V.A.
def complemento(x) -> np.ndarray:
    """Y = g(X) = 1 - X: indisponibilidad calculada (no sustituye al ASUI oficial)."""
    return 1 - np.asarray(x, dtype=float)


# --------------------------------------------------- ejes 9-10: V.A. continua y FDA
def fda_empirica(x, a: float) -> float:
    """F_X(a) = (#meses con X <= a) / n. Función escalonada."""
    return float(np.mean(np.asarray(x) <= a))


def ajustar_beta(x) -> tuple[float, float]:
    """Máxima verosimilitud de X ~ Beta(a, b) en [0, 1] (soporte fijo, loc = 0 y escala = 1).

    La Beta es el modelo natural para una proporción: densidad
    f(x) = x^(a-1) (1-x)^(b-1) / B(a, b),  E[X] = a/(a+b).
    """
    a, b, _, _ = stats.beta.fit(np.asarray(x, dtype=float), floc=0, fscale=1)
    return float(a), float(b)


def momentos_beta(a: float, b: float) -> tuple[float, float]:
    """Esperanza y varianza teóricas de Beta(a, b)."""
    return a / (a + b), a * b / ((a + b) ** 2 * (a + b + 1))


def fda_beta(x, a: float, b: float):
    """FDA teórica de Beta(a, b)."""
    return stats.beta.cdf(x, a, b)


def estadistico_ks(x, a: float, b: float) -> float:
    """Distancia máxima entre la FDA empírica y la FDA Beta(a, b) ajustada."""
    return float(stats.kstest(np.asarray(x), lambda t: stats.beta.cdf(t, a, b)).statistic)


#: Familias candidatas para modelar la disponibilidad. Las dos últimas se ajustan a la
#: indisponibilidad Y = 1 - X (la transformación tiene jacobiano 1, por lo que las
#: log-verosimilitudes son comparables entre las cuatro).
FAMILIAS = {
    "Normal (X)": (stats.norm, {}, False),
    "Beta (X)": (stats.beta, {"floc": 0, "fscale": 1}, False),
    "Lognormal (1-X)": (stats.lognorm, {"floc": 0}, True),
    "Weibull (1-X)": (stats.weibull_min, {"floc": 0}, True),
}


def bondad_ajuste(x, familia: str, replicas: int = 499, semilla: int = SEMILLA) -> dict:
    """Ajusta una familia por máxima verosimilitud y evalúa su bondad de ajuste.

    El valor p de Kolmogorov-Smirnov se obtiene por bootstrap paramétrico: como los
    parámetros se estiman con los mismos datos, la distribución nula del KS clásico no es
    válida. Se generan ``replicas`` muestras del modelo ajustado, se reajusta cada una y se
    compara su KS con el observado.

    Devuelve un diccionario con parámetros, KS, valor p, log-verosimilitud y AIC.
    """
    distribucion, opciones, sobre_complemento = FAMILIAS[familia]
    datos = complemento(x) if sobre_complemento else np.asarray(x, dtype=float)
    parametros = distribucion.fit(datos, **opciones)

    def ks(muestra, par):
        return stats.kstest(muestra, lambda t: distribucion.cdf(t, *par)).statistic

    observado = ks(datos, parametros)
    rng = np.random.default_rng(semilla)
    mayores = 0
    for _ in range(replicas):
        simulada = distribucion.rvs(*parametros, size=len(datos), random_state=rng)
        mayores += ks(simulada, distribucion.fit(simulada, **opciones)) >= observado
    loglik = float(distribucion.logpdf(datos, *parametros).sum())
    return {"parametros": [float(p) for p in parametros], "ks": float(observado),
            "valor_p": float((1 + mayores) / (1 + replicas)), "loglik": loglik, "aic": 4 - 2 * loglik}
