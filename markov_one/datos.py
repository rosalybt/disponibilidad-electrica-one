"""Carga, extracción y validación de los datos.

Fuente: ONE, cuadro 2.9 «Indicadores de calidad de servicios red global de distribución por
mes, según empresas distribuidoras de electricidad y tipo de indicadores». Fuente original:
registros administrativos de la SIE, Departamento de Mercado Minorista.

Se usa únicamente la fila general (promedio de la red), no las filas por distribuidora.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

INDICADORES = ["SAIFI", "SAIDI", "CAIDI", "ASAI", "ASUI"]

#: Período principal del modelo (60 meses consecutivos). El resto de la serie se usa solo
#: para análisis de sensibilidad.
INICIO_PRINCIPAL = "2021"
FIN_PRINCIPAL = "2025-12-31"


def cargar(ruta: str | Path) -> pd.DataFrame:
    """Lee ``datos.csv`` (extracción mensual ya depurada) y valida su estructura."""
    d = pd.read_csv(ruta)
    d["fecha"] = pd.to_datetime(d["fecha"])
    validar(d)
    return d


def extraer(ruta_excel: str | Path, anios=range(2019, 2027)) -> pd.DataFrame:
    """Extrae la fila general de cada hoja anual del Excel original.

    En cada hoja, las filas 4 a 8 (base 0) contienen SAIFI, SAIDI, CAIDI, ASAI y ASUI de la
    red global, y las columnas 2 a 13 los meses de enero a diciembre. Solo se conservan los
    meses con los cinco indicadores numéricos: se excluyen meses futuros, vacíos y los
    promedios anuales.
    """
    filas = []
    for anio in anios:
        hoja = pd.read_excel(ruta_excel, sheet_name=str(anio), header=None)
        for mes in range(1, 13):
            valores = pd.to_numeric(hoja.iloc[4:9, mes + 1], errors="coerce").tolist()
            if all(pd.notna(valores)):
                filas.append([f"{anio}-{mes:02d}-01", *valores])
    return pd.DataFrame(filas, columns=["fecha", *INDICADORES])


def validar(d: pd.DataFrame) -> None:
    """Comprueba las condiciones mínimas que exige el modelo; lanza ``ValueError`` si fallan."""
    faltan = {"fecha", *INDICADORES} - set(d.columns)
    if faltan:
        raise ValueError(f"Columnas ausentes: {sorted(faltan)}")
    if d[INDICADORES].isna().any().any():
        raise ValueError("Hay valores faltantes en los indicadores")
    if not d["fecha"].is_monotonic_increasing or d["fecha"].duplicated().any():
        raise ValueError("Las fechas deben ser únicas y estar en orden creciente")
    meses = d["fecha"].dt.year * 12 + d["fecha"].dt.month
    if (meses.diff().dropna() != 1).any():
        raise ValueError("La serie debe ser de meses consecutivos")
    if not d["ASAI"].between(0, 1).all():
        raise ValueError("ASAI debe ser una proporción en [0, 1]")


def periodo(d: pd.DataFrame, inicio: str = INICIO_PRINCIPAL, fin: str = FIN_PRINCIPAL) -> pd.DataFrame:
    """Devuelve las filas con ``inicio <= fecha <= fin`` (inclusive)."""
    return d[d["fecha"].between(inicio, fin)].reset_index(drop=True)
