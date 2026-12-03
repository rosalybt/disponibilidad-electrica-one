"""Modelado estocástico de la disponibilidad del servicio eléctrico (ONE, República Dominicana).

Paquete del Proyecto Final 1: Variables Aleatorias y Procesos de Markov.

Módulos
-------
datos          Carga, extracción y validación de la serie mensual del cuadro 2.9 de la ONE.
variables      Ejes 1-10: variables aleatorias, esperanza, varianza, conjunta, independencia,
               transformaciones, variables continuas (ajuste Beta) y FDA.
simulacion     Ejes 11-13: generadores pseudoaleatorios, LGN, TLC y simulación Monte Carlo.
markov         Ejes 14-20: vectores, matrices estocásticas, matriz de transición, regularidad,
               distribución de estados y distribución estacionaria.
diagnosticos   Pruebas de dependencia y memoria, sensibilidad temporal y validación predictiva.
analisis       Orquesta todo el análisis del período principal (2021-2025).
"""

SEMILLA = 42  # semilla única de todos los experimentos aleatorios (reproducibilidad)
