"""Análisis completo del período principal: reúne los 20 ejes en un único resultado."""
from __future__ import annotations

import numpy as np

from . import SEMILLA, markov, simulacion, variables


def analizar(d, pasos: int = 12, replicas: int = 10_000, semilla: int = SEMILLA) -> dict:
    """Ejecuta el análisis sobre el DataFrame ``d`` (normalmente 2021-2025, 60 meses).

    Devuelve un diccionario con las magnitudes de cada eje, con los mismos nombres que usan el
    artículo, el notebook y el dashboard.
    """
    x = d["ASAI"].to_numpy()
    modelo = markov.ajustar(x)
    P = modelo.P

    # Ejes 1-4: variable aleatoria finita, esperanza y dispersión
    p_estados = variables.pmf(modelo.estados)
    media, varianza, desviacion = variables.momentos(x)

    # Ejes 5-6: conjunta e independencia (estado de disponibilidad x frecuencia de interrupciones)
    f = variables.indicador_frecuencia(d["SAIFI"])
    J = variables.distribucion_conjunta(modelo.estados, f)

    # Ejes 11-13: aleatoriedad, TLC y simulación de la cadena
    medias = simulacion.medias_muestrales(x, 30, 5_000, semilla)
    frecuencias_mc, meses_bajos = simulacion.simular_cadena(P, 0, pasos, replicas, semilla)

    return {
        "x": x, "limites": modelo.limites, "estados": modelo.estados,
        "p_estados": p_estados, "media": media, "varianza": varianza, "desviacion": desviacion,
        "conjunta": J, "producto_marginales": variables.producto_marginales(J),
        "N": modelo.N, "P": P,
        "pi": markov.estacionaria(P), "regular": markov.es_regular(P),
        "autovalores": markov.autovalores(P),
        "exacta": markov.evolucion(np.eye(3)[0], P, pasos),
        "mc": frecuencias_mc, "meses_bajos": meses_bajos,
        "medias_tlc": medias,
    }
