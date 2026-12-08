"""
Baselines: referencias simples contra las que se comparan los modelos.

Cada baseline es un predictor con la interfaz de evaluacion.py: recibe los pozos de
entrenamiento (trn) y los de validación (val) y devuelve predicciones en log.
Ningún baseline se ajusta mirando la validación.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _con_intervalo(p50_val: np.ndarray, p50_trn: np.ndarray, log_real_trn: np.ndarray) -> dict:
    """
    Agrega P10 y P90 a partir de los errores del baseline en el propio train.

    Al P50 de cada pozo de val se le suman los percentiles 10 y 90 de (real - predicho)
    observados en el train.
    """
    q10, q90 = np.quantile(np.asarray(log_real_trn) - np.asarray(p50_trn), [0.1, 0.9])
    return {"p50": p50_val, "p10": p50_val + q10, "p90": p50_val + q90}


def mediana(trn: pd.DataFrame, val: pd.DataFrame) -> dict:
    """Predice para todos los pozos la mediana del train. Intervalo: P10 y P90 del train."""
    q10, q50, q90 = np.quantile(trn.log_pet12, [0.1, 0.5, 0.9])
    n = len(val)
    return {"p50": np.full(n, q50), "p10": np.full(n, q10), "p90": np.full(n, q90)}


def productividad_curva_tipo(trn: pd.DataFrame, val: pd.DataFrame) -> pd.Series:
    """
    m³ por metro de rama que la curva tipo asume para cada pozo de val.

    1. Mediana de m³/m de los vecinos a 3 km cuyo resultado ya se conocía (pet_por_m_vec3).
    2. Si no tiene vecinos conocidos: mediana de m³/m del área en el train.
    3. Si el área no tiene pozos en el train: mediana de m³/m de todo el train.
    """
    pet_por_m = trn.pet12 / trn.longitud_rama_horizontal_m
    por_area = pet_por_m.groupby(trn.area).median()
    return (val.pet_por_m_vec3
            .fillna(val.area.map(por_area))
            .fillna(pet_por_m.median()))


def ajustar_loglog(trn: pd.DataFrame) -> tuple[float, float]:
    """
    Regresión lineal log(pet12) = a + b * log(rama) por mínimos cuadrados.

    b es la elasticidad: un 1% más de rama da un b% más de petróleo. Con b < 1 hay
    rendimientos decrecientes.
    """
    b, a = np.polyfit(np.log(trn.longitud_rama_horizontal_m), trn.log_pet12, deg=1)
    return a, b


def loglog(trn: pd.DataFrame, val: pd.DataFrame) -> dict:
    """Modelo estadístico más simple: solo el largo de la rama, en escala log-log."""
    a, b = ajustar_loglog(trn)

    def predecir(df):
        return (a + b * np.log(df.longitud_rama_horizontal_m)).to_numpy()

    return _con_intervalo(predecir(val), predecir(trn), trn.log_pet12)


def curva_tipo(trn: pd.DataFrame, val: pd.DataFrame) -> dict:
    """
    Versión simplificada de la curva tipo que usa la industria: m³/m de los pozos análogos
    cercanos multiplicado por el largo de la rama.
    """

    def predecir(df):
        pred_m3 = productividad_curva_tipo(trn, df) * df.longitud_rama_horizontal_m
        return np.log(pred_m3.to_numpy())

    return _con_intervalo(predecir(val), predecir(trn), trn.log_pet12)
