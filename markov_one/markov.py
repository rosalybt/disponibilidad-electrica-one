"""Ejes 14-20: vectores, matrices estocásticas y cadena de Markov de tres estados.

Convención: los estados se numeran 0 = baja, 1 = media, 2 = alta disponibilidad, y las
distribuciones son vectores fila, de modo que  pi(t+1) = pi(t) @ P.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NOMBRES_ESTADOS = ["Baja", "Media", "Alta"]
N_ESTADOS = 3
TOL = 1e-12


# --------------------------------------------------------------------------- discretización
def discretizar(x, limites=None):
    """Clasifica cada observación en baja (0), media (1) o alta (2).

    Si no se dan ``limites`` se calculan como los terciles de ``x`` (cuantiles 1/3 y 2/3), de
    modo que cada estado contiene aproximadamente un tercio de los meses. Los límites son
    relativos a la serie; no son normas oficiales de calidad.
    """
    x = np.asarray(x, dtype=float)
    if limites is None:
        limites = np.quantile(x, [1 / 3, 2 / 3])
    return np.asarray(limites), np.digitize(x, limites)


# ------------------------------------------------------------------------ estimación de P
def contar_transiciones(estados) -> np.ndarray:
    """Matriz N de conteos: N[i, j] = número de veces que el mes t está en i y el t+1 en j."""
    estados = np.asarray(estados)
    N = np.zeros((N_ESTADOS, N_ESTADOS), dtype=int)
    np.add.at(N, (estados[:-1], estados[1:]), 1)
    return N


def matriz_transicion(N) -> np.ndarray:
    """Estimador de máxima verosimilitud  p_ij = N_ij / N_i+  (cada fila de N entre su suma)."""
    N = np.asarray(N)
    suma_filas = N.sum(axis=1)
    if np.any(suma_filas == 0):
        raise ValueError("Hay un estado sin transiciones de salida: no se puede estimar su fila")
    return N / suma_filas[:, None]


@dataclass(frozen=True)
class ModeloMarkov:
    """Resultado del ajuste: límites de los estados, serie de estados, conteos y matriz P."""

    limites: np.ndarray
    estados: np.ndarray
    N: np.ndarray
    P: np.ndarray


def ajustar(x) -> ModeloMarkov:
    """Discretiza la serie en terciles y estima la matriz de transición."""
    limites, estados = discretizar(x)
    N = contar_transiciones(estados)
    return ModeloMarkov(limites, estados, N, matriz_transicion(N))


# --------------------------------------------------------------------------- validaciones
def es_vector_probabilidad(v, tol: float = 1e-9) -> bool:
    """Eje 17: v_i >= 0 para todo i y  sum(v) = 1."""
    v = np.asarray(v, dtype=float)
    return bool(v.ndim == 1 and np.all(v >= -tol) and abs(v.sum() - 1) <= tol)


def es_matriz_estocastica(P, tol: float = 1e-9) -> bool:
    """Eje 17: matriz cuadrada con P_ij >= 0 y cada fila suma 1 (estocástica por filas)."""
    P = np.asarray(P, dtype=float)
    return bool(P.ndim == 2 and P.shape[0] == P.shape[1] and np.all(P >= -tol)
                and np.allclose(P.sum(axis=1), 1, atol=tol))


def es_regular(P) -> bool:
    """Eje 20: P es regular si alguna potencia P^m tiene todas sus entradas positivas.

    Por el teorema de Wielandt basta comprobar m <= n^2 - 2n + 2 (=5 para n = 3).
    """
    P = np.asarray(P, dtype=float)
    n = P.shape[0]
    potencia = np.eye(n)
    for _ in range(n * n - 2 * n + 2):
        potencia = potencia @ P
        if np.all(potencia > TOL):
            return True
    return False


# --------------------------------------------------------------------- distribución de estados
def evolucion(pi0, P, t: int) -> np.ndarray:
    """Eje 19: pi(t) = pi(0) P^t (multiplicación matricial repetida)."""
    return np.asarray(pi0, dtype=float) @ np.linalg.matrix_power(np.asarray(P), t)


def trayectoria_distribuciones(pi0, P, t_max: int) -> np.ndarray:
    """Filas pi(0), pi(1), ..., pi(t_max), útiles para graficar la convergencia."""
    filas = [np.asarray(pi0, dtype=float)]
    for _ in range(t_max):
        filas.append(filas[-1] @ P)
    return np.array(filas)


def estacionaria(P) -> np.ndarray:
    """Eje 20: resuelve  pi (P - I) = 0  con  sum(pi) = 1  (mínimos cuadrados).

    Si P es regular la solución es única y no negativa.
    """
    P = np.asarray(P, dtype=float)
    n = P.shape[0]
    sistema = np.vstack([P.T - np.eye(n), np.ones(n)])
    rhs = np.r_[np.zeros(n), 1.0]
    return np.linalg.lstsq(sistema, rhs, rcond=None)[0]


def autovalores(P) -> np.ndarray:
    """Autovalores de P ordenados por módulo decreciente (el primero es 1)."""
    valores = np.linalg.eigvals(np.asarray(P, dtype=float))
    return valores[np.argsort(-np.abs(valores))].real


def distancia_variacion_total(p, q) -> float:
    """TV(p, q) = (1/2) sum |p_i - q_i|; mide qué tan lejos está pi(t) de la estacionaria."""
    return 0.5 * float(np.abs(np.asarray(p) - np.asarray(q)).sum())


def meses_hasta_convergencia(P, epsilon: float = 1e-3, t_max: int = 500) -> int:
    """Menor t tal que TV(e_i P^t, pi) < epsilon para los tres estados iniciales."""
    pi = estacionaria(P)
    potencia = np.eye(np.asarray(P).shape[0])
    for t in range(1, t_max + 1):
        potencia = potencia @ P
        if max(distancia_variacion_total(fila, pi) for fila in potencia) < epsilon:
            return t
    return t_max


def esperanza_visitas(P, inicial: int, t: int, estado: int = 0) -> float:
    """E[K_t] exacta, con K_t = número de meses en ``estado`` entre los pasos 1..t.

    Por linealidad:  E[K_t] = sum_{j=1..t} (pi(0) P^j)[estado]  (no exige independencia).
    """
    pi0 = np.eye(np.asarray(P).shape[0])[inicial]
    return float(sum(evolucion(pi0, P, j)[estado] for j in range(1, t + 1)))
