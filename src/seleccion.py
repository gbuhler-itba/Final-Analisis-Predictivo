"""
Selección de modelos.

Ronda 1: cada modelo con cada escalón de features, con configuración base (sin tunear),
evaluado con la ventana expansiva 2020 a 2024 dentro del train.

Ronda 2: validación anidada de los modelos finalistas. Para cada año de examen (2022, 2023
y 2024), Optuna tunea los hiperparámetros usando solo las validaciones de los años
anteriores, y la configuración elegida se evalúa una sola vez en el año de examen.
El promedio de los exámenes compara los modelos de forma justa: ningún año se usa a la vez
para tunear y para evaluar.

Ronda 3: estrategias contra la sobreestimación por drift con el modelo elegido.

Ronda 4: features de producción temprana de pozos recientes (vecinos y toda la cuenca) sobre
el modelo elegido.

Uso (guarda los resultados en resultados/; con argumentos corre solo esas rondas, por ejemplo 3 4):
    python src/seleccion.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd

import evaluacion as ev
import features
import modelos as mo

RAIZ = Path(__file__).resolve().parents[1]
SALIDA = RAIZ / "resultados"

ANIOS_EXAMEN = [2022, 2023, 2024]
N_TRIALS = 40

FINALISTAS = {
    "Ridge": mo.ESCALONES["1. Diseño"],
    "XGBoost": mo.ESCALONES["2. + Ubicación"],
    "CatBoost": mo.ESCALONES["2. + Ubicación"],
}


def espacio(nombre: str, trial: optuna.Trial) -> dict:
    """Espacio de búsqueda de hiperparámetros de cada modelo."""
    if nombre == "Ridge":
        return {"alpha": trial.suggest_float("alpha", 1e-3, 1e3, log=True)}
    if nombre == "XGBoost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 7),
            "min_child_weight": trial.suggest_float("min_child_weight", 1, 30, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
        }
    if nombre == "CatBoost":
        return {
            "iterations": trial.suggest_int("iterations", 100, 1000),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "depth": trial.suggest_int("depth", 3, 8),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 30, log=True),
            "bootstrap_type": "Bernoulli",
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        }
    raise ValueError(nombre)


def tunear(nombre: str, cols: list[str], train: pd.DataFrame, anios_val: list[int],
           n_trials: int = N_TRIALS) -> tuple[dict, float]:
    """Busca los hiperparámetros que minimizan el RMSE en log promedio sobre `anios_val`."""
    def objetivo(trial):
        params = espacio(nombre, trial)
        return ev.evaluar(mo.predictor(nombre, cols, params), train, anios_val).rmse_log.mean()

    estudio = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=mo.SEMILLA))
    estudio.optimize(objetivo, n_trials=n_trials)
    mejores = espacio(nombre, optuna.trial.FixedTrial(estudio.best_params))
    return mejores, estudio.best_value


def ronda1(train: pd.DataFrame) -> pd.DataFrame:
    """Todos los modelos con todos los escalones, configuración base. Una fila por año."""
    filas = []
    for modelo in mo.MODELOS:
        for escalon, cols in mo.ESCALONES.items():
            r = ev.evaluar(mo.predictor(modelo, cols), train)
            filas.append(r.assign(modelo=modelo, escalon=escalon).reset_index())
            print(f"ronda 1 | {modelo:14s} {escalon:24s} rmse {r.rmse_log.mean():.3f}", flush=True)
    return pd.concat(filas, ignore_index=True)


def ronda2(train: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Validación anidada de los finalistas: métricas de examen y parámetros elegidos por año."""
    filas, params_por_examen = [], {}
    for nombre, cols in FINALISTAS.items():
        for examen in ANIOS_EXAMEN:
            t = time.time()
            anios_tuneo = [a for a in ev.ANIOS_VALIDACION if a < examen]
            params, rmse_tuneo = tunear(nombre, cols, train, anios_tuneo)
            for config, p in [("tuneado", params), ("base", None)]:
                r = ev.evaluar(mo.predictor(nombre, cols, p), train, [examen])
                filas.append(r.assign(modelo=nombre, config=config, rmse_tuneo=rmse_tuneo if p else None).reset_index())
            params_por_examen[f"{nombre} | {examen}"] = params
            rmse_examen = filas[-2].rmse_log.iloc[0]
            print(f"ronda 2 | {nombre:9s} examen {examen}: rmse tuneo {rmse_tuneo:.3f} -> examen {rmse_examen:.3f} "
                  f"({time.time() - t:.0f}s)", flush=True)
    return pd.concat(filas, ignore_index=True), params_por_examen


MODELO_DRIFT = ("CatBoost", mo.ESCALONES["2. + Ubicación"])


def _pesos_recencia(trn: pd.DataFrame, vida_media: float) -> np.ndarray:
    """Peso 1 para el último año del train, que se reduce a la mitad cada `vida_media` años."""
    return 0.5 ** ((trn.anio.max() - trn.anio).to_numpy() / vida_media)


def predictor_drift(estrategia: str):
    """Predictores de la ronda 3: estrategias contra la sobreestimación por drift."""
    nombre, cols = MODELO_DRIFT

    def f(trn: pd.DataFrame, val: pd.DataFrame) -> dict:
        if estrategia == "base":
            pred = mo.ajustar(nombre, cols, trn)(val)
        elif estrategia.startswith("peso_vida_media_"):
            vida = float(estrategia.rsplit("_", 1)[1])
            pred = mo.ajustar(nombre, cols, trn, pesos=_pesos_recencia(trn, vida))(val)
        elif estrategia == "ventana_4_anios":
            reciente = trn[trn.anio > trn.anio.max() - 4]
            pred = mo.ajustar(nombre, cols, reciente)(val)
        elif estrategia == "recalibrar_ultimo_anio":
            # Sesgo del modelo en el último año del train, medido fuera de muestra
            ultimo = trn.anio.max()
            previos, recientes = trn[trn.anio < ultimo], trn[trn.anio == ultimo]
            sesgo = np.median(mo.ajustar(nombre, cols, previos)(recientes) - recientes.log_pet12.to_numpy())
            pred = mo.ajustar(nombre, cols, trn)(val) - sesgo
        else:
            raise ValueError(estrategia)
        return {"p50": np.asarray(pred, float)}
    return f


ESTRATEGIAS_DRIFT = ["base", "peso_vida_media_2", "peso_vida_media_4", "ventana_4_anios", "recalibrar_ultimo_anio"]


BASE_RONDA4 = mo.ESCALONES["2. + Ubicación"]
VARIANTES_RONDA4 = {
    "base": BASE_RONDA4,
    "+ vecinos recientes": BASE_RONDA4 + mo.RECIENTES_LOCAL,
    "+ tendencia cuenca": BASE_RONDA4 + mo.RECIENTES_CUENCA,
    "+ ambas": BASE_RONDA4 + mo.RECIENTES_LOCAL + mo.RECIENTES_CUENCA,
}


def ronda4(train: pd.DataFrame) -> pd.DataFrame:
    """Features de producción temprana reciente sobre el modelo elegido, en la ventana expansiva completa."""
    filas = []
    for variante, cols in VARIANTES_RONDA4.items():
        r = ev.evaluar(mo.predictor("CatBoost", cols), train)
        filas.append(r.assign(variante=variante).reset_index())
        print(f"ronda 4 | {variante:20s} rmse {r.rmse_log.mean():.3f} sesgo {r.sesgo_pct_mediano.mean():+.1f}%", flush=True)
    return pd.concat(filas, ignore_index=True)


def ronda3(train: pd.DataFrame) -> pd.DataFrame:
    """Estrategias contra el drift con el modelo ganador, en la ventana expansiva completa."""
    filas = []
    for estrategia in ESTRATEGIAS_DRIFT:
        r = ev.evaluar(predictor_drift(estrategia), train)
        filas.append(r.assign(estrategia=estrategia).reset_index())
        examen = r.loc[ANIOS_EXAMEN]
        print(f"ronda 3 | {estrategia:24s} 2022-2024: rmse {examen.rmse_log.mean():.3f} "
              f"sesgo {examen.sesgo_pct_mediano.mean():+.1f}%", flush=True)
    return pd.concat(filas, ignore_index=True)


if __name__ == "__main__":
    # Sin argumentos corre todas las rondas; con argumentos, solo las indicadas (ej.: python src/seleccion.py 3)
    rondas = sys.argv[1:] or ["1", "2", "3", "4"]
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    SALIDA.mkdir(exist_ok=True)
    train, _ = features.separar_train_test(features.construir_tabla())

    if "1" in rondas:
        ronda1(train).to_csv(SALIDA / "ronda1.csv", index=False)
    if "2" in rondas:
        r2, params = ronda2(train)
        r2.to_csv(SALIDA / "ronda2_anidada.csv", index=False)
        (SALIDA / "ronda2_params.json").write_text(json.dumps(params, indent=2, ensure_ascii=False))
    if "3" in rondas:
        ronda3(train).to_csv(SALIDA / "ronda3_drift.csv", index=False)
    if "4" in rondas:
        ronda4(train).to_csv(SALIDA / "ronda4_recientes.csv", index=False)
    print("Resultados guardados en", SALIDA.relative_to(RAIZ))
