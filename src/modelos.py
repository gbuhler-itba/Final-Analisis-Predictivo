"""
Modelos candidatos y grupos de features para la selección de modelos.

Cada combinación (modelo, features, hiperparámetros) se convierte en un predictor con la
interfaz de evaluacion.py: predictor(trn, val) -> {"p50": predicción de log(pet12)}.
Todo el preprocesamiento se ajusta solo con trn, dentro de cada fold.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

SEMILLA = 0
MIN_POZOS_CATEGORIA = 10   # categorías con menos pozos en el train se agrupan en "Otras"

DISENO = ["longitud_rama_horizontal_m", "arena_por_m", "agua_por_m", "m_por_etapa",
          "frac_arena_importada", "tipo_terminacion"]
UBICACION = ["lon", "lat"]
VECINOS = ["n_prev_1km", "n_prev_3km", "dist_prev_km", "log_pet12_vec3", "pet_por_m_vec3", "n_con_3km"]
CONTEXTO = ["op", "area"]
TIEMPO = ["anio"]
RECIENTES_LOCAL = ["pet3_por_m_vec_rec", "n_vec_rec"]   # producción temprana de vecinos recientes
RECIENTES_CUENCA = ["pet3_por_m_cuenca"]                # tendencia reciente de toda la cuenca

ESCALONES = {
    "1. Diseño": DISENO,
    "2. + Ubicación": DISENO + UBICACION,
    "3. + Vecinos": DISENO + UBICACION + VECINOS,
    "4. + Operadora y área": DISENO + UBICACION + VECINOS + CONTEXTO,
    "5. + Año": DISENO + UBICACION + VECINOS + CONTEXTO + TIEMPO,
}
CATEGORICAS = ["tipo_terminacion", "op", "area"]

# Configuración razonable para la ronda 1 (sin tunear)
PARAMS_BASE = {
    "Ridge": {"alpha": 1.0},
    "Random Forest": {"n_estimators": 500, "min_samples_leaf": 5, "max_features": 0.5},
    "XGBoost": {"n_estimators": 500, "learning_rate": 0.03, "max_depth": 4, "min_child_weight": 5,
                "subsample": 0.8, "colsample_bytree": 0.8},
    "LightGBM": {"n_estimators": 500, "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 20,
                 "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8},
    "CatBoost": {"iterations": 500, "learning_rate": 0.03, "depth": 6},
}
MODELOS = list(PARAMS_BASE)


# --------------------------------------------------------------------------- preprocesamiento

def _categorias_frecuentes(trn: pd.DataFrame, col: str) -> list:
    conteo = trn[col].value_counts()
    return sorted(c for c in conteo[conteo >= MIN_POZOS_CATEGORIA].index if c != "Otras")


def _como_categoria(trn: pd.DataFrame, val: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convierte las categóricas a dtype category con categorías definidas por el train."""
    trn, val = trn.copy(), val.copy()
    for c in [c for c in cols if c in CATEGORICAS]:
        frecuentes = _categorias_frecuentes(trn, c)
        tipo = pd.CategoricalDtype(frecuentes + ["Otras"])
        for df in (trn, val):
            df[c] = df[c].where(df[c].isin(frecuentes), "Otras").astype(tipo)
    return trn, val


def _preprocesador_sklearn(cols: list[str], escalar: bool) -> ColumnTransformer:
    """Numéricas: imputación por mediana con indicador de faltante. Categóricas: one-hot."""
    num = [c for c in cols if c not in CATEGORICAS]
    cat = [c for c in cols if c in CATEGORICAS]
    pasos_num = [SimpleImputer(strategy="median", add_indicator=True)]
    if escalar:
        pasos_num.append(StandardScaler())
    return ColumnTransformer([
        ("num", make_pipeline(*pasos_num), num),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=MIN_POZOS_CATEGORIA,
                              sparse_output=False), cat),
    ])


def _para_ridge(df: pd.DataFrame) -> pd.DataFrame:
    """El modelo lineal recibe el largo de rama en log, como el baseline log-log."""
    df = df.copy()
    df["longitud_rama_horizontal_m"] = np.log(df["longitud_rama_horizontal_m"])
    return df


def preparar_catboost(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """CatBoost recibe las categóricas como texto, con los faltantes como una categoría más."""
    x = df[cols].copy()
    for c in [c for c in cols if c in CATEGORICAS]:
        x[c] = x[c].fillna("Sin dato").astype(str)
    return x


# --------------------------------------------------------------------------- modelos

def construir_modelo(nombre: str, cols: list[str], params: dict | None = None):
    """Devuelve el estimador listo para ajustar con las columnas `cols`."""
    p = {**PARAMS_BASE[nombre], **(params or {})}
    if nombre == "Ridge":
        return make_pipeline(_preprocesador_sklearn(cols, escalar=True), Ridge(**p))
    if nombre == "Random Forest":
        return make_pipeline(_preprocesador_sklearn(cols, escalar=False),
                             RandomForestRegressor(random_state=SEMILLA, n_jobs=-1, **p))
    if nombre == "XGBoost":
        return XGBRegressor(enable_categorical=True, tree_method="hist", random_state=SEMILLA, n_jobs=-1, **p)
    if nombre == "LightGBM":
        return LGBMRegressor(random_state=SEMILLA, n_jobs=-1, verbose=-1, **p)
    if nombre == "CatBoost":
        return CatBoostRegressor(random_seed=SEMILLA, verbose=0, thread_count=-1,
                                 cat_features=[c for c in cols if c in CATEGORICAS], **p)
    raise ValueError(f"Modelo desconocido: {nombre}")


def ajustar(nombre: str, cols: list[str], trn: pd.DataFrame, params: dict | None = None,
            pesos: np.ndarray | None = None):
    """
    Ajusta el modelo con trn y devuelve una función que predice log(pet12) para un DataFrame.

    `pesos` (opcional) es el peso de cada pozo de trn en el entrenamiento.
    """
    modelo = construir_modelo(nombre, cols, params)
    if pesos is None:
        kw = {}
    elif hasattr(modelo, "steps"):
        kw = {f"{modelo.steps[-1][0]}__sample_weight": pesos}
    else:
        kw = {"sample_weight": pesos}
    if nombre in ("XGBoost", "LightGBM"):
        x_trn, _ = _como_categoria(trn[cols], trn[cols].iloc[:0], cols)
        modelo.fit(x_trn, trn.log_pet12, **kw)

        def predecir(df):
            _, x = _como_categoria(trn[cols], df[cols], cols)
            return modelo.predict(x)
    elif nombre == "CatBoost":
        modelo.fit(preparar_catboost(trn, cols), trn.log_pet12, **kw)

        def predecir(df):
            return modelo.predict(preparar_catboost(df, cols))
    else:
        transformar = _para_ridge if nombre == "Ridge" else (lambda df: df)
        modelo.fit(transformar(trn[cols]), trn.log_pet12, **kw)

        def predecir(df):
            return modelo.predict(transformar(df[cols]))
    return predecir


def predictor(nombre: str, cols: list[str], params: dict | None = None):
    """Predictor con la interfaz de evaluacion.evaluar."""
    def f(trn: pd.DataFrame, val: pd.DataFrame) -> dict:
        return {"p50": np.asarray(ajustar(nombre, cols, trn, params)(val), float)}
    return f
