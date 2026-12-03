"""Ejes 11-13: aleatoriedad computacional, LGN, TLC y simulación Monte Carlo.

Todos los experimentos reciben una ``semilla`` explícita y usan el generador moderno de NumPy
(``numpy.random.default_rng``, algoritmo PCG64), de modo que cada resultado es reproducible.
"""
from __future__ import annotations

import numpy as np

from . import SEMILLA


def generador(semilla: int = SEMILLA) -> np.random.Generator:
    """Eje 13: generador pseudoaleatorio PCG64 inicializado con una semilla fija."""
    return np.random.default_rng(semilla)


def muestrear_categorica(P, estados_actuales, rng) -> np.ndarray:
    """Muestreo por transformada inversa de una distribución categórica, en paralelo.

    Para cada réplica se genera U ~ Uniforme(0,1) y se elige el primer estado j tal que
    U <= F(j), donde F es la acumulada de la fila de P correspondiente al estado actual.
    """
    acumuladas = np.cumsum(np.asarray(P)[estados_actuales], axis=1)
    u = rng.random(len(estados_actuales))[:, None]
    return (u > acumuladas).sum(axis=1).clip(0, np.asarray(P).shape[0] - 1)


def simular_cadena(P, inicial: int = 0, pasos: int = 12, replicas: int = 10_000, semilla: int = SEMILLA):
    """Monte Carlo de la cadena: ``replicas`` trayectorias independientes de ``pasos`` meses.

    Devuelve
    --------
    frecuencias : frecuencia relativa de cada estado en el último mes (estima pi(pasos)).
    meses_bajos : para cada réplica, cuántos meses estuvo en el estado 0 (variable discreta K).
    """
    rng = generador(semilla)
    estados = np.full(replicas, inicial)
    meses_bajos = np.zeros(replicas, dtype=int)
    for _ in range(pasos):
        estados = muestrear_categorica(P, estados, rng)
        meses_bajos += estados == 0
    frecuencias = np.bincount(estados, minlength=np.asarray(P).shape[0]) / replicas
    return frecuencias, meses_bajos


def trayectoria_larga(P, inicial: int = 0, pasos: int = 20_000, semilla: int = SEMILLA) -> np.ndarray:
    """Una sola trayectoria larga; la frecuencia de visitas converge a pi (LGN para cadenas)."""
    rng = generador(semilla)
    estado = inicial
    visitas = np.zeros(np.asarray(P).shape[0])
    cumulativas = np.cumsum(np.asarray(P), axis=1)
    historial = np.empty(pasos)
    for t in range(pasos):
        estado = min(int(np.searchsorted(cumulativas[estado], rng.random(), side="left")), len(visitas) - 1)
        visitas[estado] += 1
        historial[t] = visitas[0] / (t + 1)
    return visitas / pasos, historial


def promedio_acumulado(x, n: int = 10_000, semilla: int = SEMILLA) -> np.ndarray:
    """Eje 12 (LGN): promedios acumulados de ``n`` extracciones independientes con reemplazo."""
    extracciones = generador(semilla).choice(np.asarray(x), n)
    return np.cumsum(extracciones) / np.arange(1, n + 1)


def medias_muestrales(x, tamano: int = 30, replicas: int = 5_000, semilla: int = SEMILLA) -> np.ndarray:
    """Eje 11 (TLC): ``replicas`` medias de muestras independientes de tamaño ``tamano``.

    Se muestrea con reemplazo de la distribución empírica, de modo que las réplicas son
    independientes aunque los meses históricos no lo sean.
    """
    return generador(semilla).choice(np.asarray(x), (replicas, tamano)).mean(axis=1)
