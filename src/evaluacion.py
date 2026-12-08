"""
Esquema de evaluación común para baselines y modelos.

- Validación con ventana expansiva dentro del train: para cada año N de ANIOS_VALIDACION se
  entrena con los pozos fracturados antes de N y se valida con los fracturados en N.
- Las predicciones se hacen en log. exp(predicción) estima la mediana (P50) del pozo.

Un "predictor" es una función predictor(trn, val) que devuelve un dict con:
  - "p50": predicción de log(pet12) para cada pozo de val (obligatorio).
  - "p10", "p90": límites del intervalo en log (opcionales).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ANIOS_VALIDACION = [2020, 2021, 2022, 2023, 2024]
FRACCION_TOP = 0.30


def folds_expansivos(train: pd.DataFrame, anios=ANIOS_VALIDACION):
    """Genera (anio, trn, val): entrenar con los años anteriores a N, validar en N."""
    for anio in anios:
        trn = train[train.anio < anio]
        val = train[train.anio == anio]
        yield anio, trn, val


def captura_top(real: np.ndarray, pred: np.ndarray, fraccion: float = FRACCION_TOP) -> dict:
    """
    Petróleo real capturado al perforar el top `fraccion` de pozos según la predicción.

    Devuelve la captura del modelo y la del azar, ambas como fracción de la captura del
    ranking perfecto (oráculo), y la brecha cerrada: qué parte de la distancia entre elegir
    al azar y elegir perfecto recorre el modelo (0 = azar, 1 = perfecto).
    Un predictor constante no puede ordenar: su captura es la del azar.
    """
    real, pred = np.asarray(real, float), np.asarray(pred, float)
    k = int(round(fraccion * len(real)))
    oraculo = np.sort(real)[::-1][:k].sum()
    azar = fraccion * real.sum()
    if np.ptp(pred) == 0:
        modelo = azar
    else:
        modelo = real[np.argsort(-pred, kind="stable")[:k]].sum()
    return {
        "captura_top30": modelo / oraculo,
        "captura_azar": azar / oraculo,
        "brecha_cerrada": (modelo - azar) / (oraculo - azar),
    }


def calcular_metricas(log_real, p50, p10=None, p90=None) -> dict:
    """Métricas de un conjunto de pozos. Entradas en log, salvo que se indique."""
    log_real, p50 = np.asarray(log_real, float), np.asarray(p50, float)
    real_m3, pred_m3 = np.exp(log_real), np.exp(p50)
    resid = p50 - log_real
    error_rel = (pred_m3 - real_m3) / real_m3
    m = {
        "rmse_log": np.sqrt(np.mean(resid ** 2)),
        "r2_log": 1 - np.sum(resid ** 2) / np.sum((log_real - log_real.mean()) ** 2),
        "mae_m3": np.mean(np.abs(pred_m3 - real_m3)),
        "error_pct_mediano": np.median(np.abs(error_rel)) * 100,
        "sesgo_pct_mediano": np.median(error_rel) * 100,   # > 0: tiende a sobreestimar
        **captura_top(real_m3, pred_m3),
    }
    if p10 is not None and p90 is not None:
        p10, p90 = np.asarray(p10, float), np.asarray(p90, float)
        m["cobertura_p10_p90"] = np.mean((log_real >= p10) & (log_real <= p90))
        m["debajo_p10"] = np.mean(log_real < p10)   # debería rondar 10%
        m["encima_p90"] = np.mean(log_real > p90)   # debería rondar 10%
        m["ancho_p90_p10"] = np.median(np.exp(p90 - p10))   # cuántas veces más grande es P90 que P10
    return m


def evaluar(predictor, train: pd.DataFrame, anios=ANIOS_VALIDACION) -> pd.DataFrame:
    """Corre el predictor en cada fold y devuelve una fila de métricas por año de validación."""
    filas = []
    for anio, trn, val in folds_expansivos(train, anios):
        out = predictor(trn, val)
        m = calcular_metricas(val.log_pet12, out["p50"], out.get("p10"), out.get("p90"))
        filas.append({"anio": anio, "n_train": len(trn), "n_val": len(val), **m})
    return pd.DataFrame(filas).set_index("anio")


def resumir(por_anio: pd.DataFrame) -> pd.Series:
    """Promedio y desvío entre años (cada año pesa igual, como un plan anual)."""
    metricas = por_anio.drop(columns=["n_train", "n_val"])
    resumen = pd.concat([metricas.mean().add_suffix("_media"), metricas.std().add_suffix("_desvio")])
    return resumen.sort_index()
