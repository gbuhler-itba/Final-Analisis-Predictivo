"""
Intervalos P10 / P50 / P90 para el modelo final.

Tres métodos, comparados con la ventana expansiva:
  - Residuos: P50 del modelo final más los percentiles 10 y 90 de sus errores fuera de muestra
    en los últimos años del train (cada año predicho con un modelo entrenado con los anteriores).
    El ancho es el mismo para todos los pozos.
  - Residuos por grupo (el elegido): lo mismo, con percentiles separados para operadoras
    grandes y chicas.
  - Cuantiles: P50 del modelo final y dos CatBoost con pérdida cuantílica (alpha 0,1 y 0,9).
    El ancho cambia por pozo.

Uso (guarda en resultados/ intervalos.csv, intervalos_por_grupo.csv y validacion_predicciones.csv):
    python src/intervalos.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import evaluacion as ev
import features
import modelos as mo

RAIZ = Path(__file__).resolve().parents[1]
MODELO = "CatBoost"
COLS = mo.ESCALONES["2. + Ubicación"]
ANIOS_RESIDUOS = 3     # años finales del train cuyos errores fuera de muestra definen el rango
OPERADORAS_GRANDES = ["YPF", "Vista", "Shell", "PAE"]
MIN_RESIDUOS = 30      # un grupo chico suma años hacia atrás hasta juntar al menos estos errores
MIN_PREVIOS = 50       # años con menos pozos previos no se usan para medir errores
SEMILLAS = [0, 1, 2]


def es_operadora_chica(df: pd.DataFrame) -> np.ndarray:
    return (~df.op.isin(OPERADORAS_GRANDES)).to_numpy()


def residuos_fuera_de_muestra(trn: pd.DataFrame, n_anios: int) -> pd.DataFrame:
    """Errores (real - predicho) de los últimos n_anios del train, cada año predicho con los anteriores."""
    filas = []
    for anio in sorted(trn.anio.unique())[-n_anios:]:
        previos, actual = trn[trn.anio < anio], trn[trn.anio == anio]
        if len(previos) < MIN_PREVIOS:
            continue
        resid = actual.log_pet12.to_numpy() - mo.ajustar(MODELO, COLS, previos)(actual)
        filas.append(pd.DataFrame({"anio": anio, "chica": es_operadora_chica(actual), "resid": resid}))
    return pd.concat(filas, ignore_index=True)


def cuantiles_grupo(res: pd.DataFrame, chica: bool) -> tuple[float, float]:
    """Percentiles 10 y 90 de los errores del grupo, con los años más recientes que junten MIN_RESIDUOS."""
    grupo = res[res.chica == chica]
    anios = sorted(grupo.anio.unique(), reverse=True)
    usados = anios[:ANIOS_RESIDUOS]
    while (grupo.anio.isin(usados).sum() < MIN_RESIDUOS) and len(usados) < len(anios):
        usados = anios[:len(usados) + 1]
    q10, q90 = np.quantile(grupo[grupo.anio.isin(usados)].resid, [0.1, 0.9])
    return q10, q90


def predictor_residuos(trn: pd.DataFrame, val: pd.DataFrame) -> dict:
    p50 = np.asarray(mo.ajustar(MODELO, COLS, trn)(val), float)
    q10, q90 = np.quantile(residuos_fuera_de_muestra(trn, ANIOS_RESIDUOS).resid, [0.1, 0.9])
    return {"p50": p50, "p10": p50 + q10, "p90": p50 + q90}


def predictor_residuos_grupo(trn: pd.DataFrame, val: pd.DataFrame) -> dict:
    """Como predictor_residuos, con percentiles separados para operadoras grandes y chicas."""
    p50 = np.asarray(mo.ajustar(MODELO, COLS, trn)(val), float)
    res = residuos_fuera_de_muestra(trn, n_anios=trn.anio.nunique())
    chica = es_operadora_chica(val)
    q = {g: cuantiles_grupo(res, g) for g in (False, True)}
    q10 = np.where(chica, q[True][0], q[False][0])
    q90 = np.where(chica, q[True][1], q[False][1])
    return {"p50": p50, "p10": p50 + q10, "p90": p50 + q90}


def predictor_cuantiles(trn: pd.DataFrame, val: pd.DataFrame) -> dict:
    p50 = np.asarray(mo.ajustar(MODELO, COLS, trn)(val), float)
    p10 = np.asarray(mo.ajustar(MODELO, COLS, trn, {"loss_function": "Quantile:alpha=0.1"})(val), float)
    p90 = np.asarray(mo.ajustar(MODELO, COLS, trn, {"loss_function": "Quantile:alpha=0.9"})(val), float)
    # Los modelos se ajustan por separado: se evita que los límites crucen la mediana
    return {"p50": p50, "p10": np.minimum(p10, p50), "p90": np.maximum(p90, p50)}


METODOS = {"residuos": predictor_residuos, "residuos por grupo": predictor_residuos_grupo,
           "cuantiles": predictor_cuantiles}


def predicciones(predictor, train: pd.DataFrame) -> pd.DataFrame:
    """P10 / P50 / P90 fuera de muestra de cada pozo validado, para cada semilla."""
    filas = []
    for semilla in SEMILLAS:
        mo.SEMILLA = semilla
        for anio, trn, val in ev.folds_expansivos(train):
            out = predictor(trn, val)
            filas.append(pd.DataFrame({"semilla": semilla, "anio": anio, "chica": es_operadora_chica(val),
                                       "log_real": val.log_pet12.to_numpy(),
                                       **{k: np.asarray(out[k], float) for k in ("p10", "p50", "p90")}}))
    mo.SEMILLA = SEMILLAS[0]
    return pd.concat(filas, ignore_index=True)


def metricas_intervalo(p: pd.DataFrame) -> pd.Series:
    return pd.Series({
        "n": len(p) / len(SEMILLAS),
        "cobertura": np.mean((p.log_real >= p.p10) & (p.log_real <= p.p90)),
        "debajo_p10": np.mean(p.log_real < p.p10),
        "encima_p90": np.mean(p.log_real > p.p90),
        "ancho_p90_p10": np.median(np.exp(p.p90 - p.p10)),
    })


METODO_ELEGIDO = "residuos por grupo"


def comparar(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Métricas de intervalo por método y año, y por método y grupo de operadora (años juntos).
    También devuelve las predicciones fuera de muestra del método elegido, promediadas sobre
    semillas, para el análisis de errores.
    """
    por_anio, por_grupo = [], []
    for nombre, predictor in METODOS.items():
        p = predicciones(predictor, train)
        if nombre == METODO_ELEGIDO:
            p["idpozo"] = np.tile(np.concatenate([val.idpozo.to_numpy() for _, _, val in ev.folds_expansivos(train)]),
                                  len(SEMILLAS))
            elegido = p.groupby(["idpozo", "anio"], as_index=False)[["log_real", "p10", "p50", "p90"]].mean()
        por_anio.append(p.groupby("anio").apply(metricas_intervalo, include_groups=False).assign(metodo=nombre).reset_index())
        g = p.assign(grupo=np.where(p.chica, "operadoras chicas", "operadoras grandes"))
        por_grupo.append(g.groupby("grupo").apply(metricas_intervalo, include_groups=False).assign(metodo=nombre).reset_index())
        print(f"{nombre:20s} cobertura {metricas_intervalo(p).cobertura:.0%}", flush=True)
    return pd.concat(por_anio, ignore_index=True), pd.concat(por_grupo, ignore_index=True), elegido


if __name__ == "__main__":
    train, _ = features.separar_train_test(features.construir_tabla())
    por_anio, por_grupo, elegido = comparar(train)
    por_anio.to_csv(RAIZ / "resultados" / "intervalos.csv", index=False)
    por_grupo.to_csv(RAIZ / "resultados" / "intervalos_por_grupo.csv", index=False)
    elegido.to_csv(RAIZ / "resultados" / "validacion_predicciones.csv", index=False)
    print("Resultados guardados en resultados/ (intervalos, intervalos_por_grupo, validacion_predicciones)")
