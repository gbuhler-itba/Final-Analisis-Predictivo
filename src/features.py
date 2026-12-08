"""
Construcción de la tabla por pozo a partir de las tres fuentes crudas.

Unidad observacional: pozo horizontal petrolero de la Formación Vaca Muerta con 12 meses
de producción observados.
Target: petróleo acumulado en los primeros 12 meses calendario desde el primer mes con
producción (m³), modelado en log.
Momento de decisión: inicio de la fractura. Todas las features usan solo información
disponible antes de esa fecha.

Fuentes (Secretaría de Energía, datos abiertos), comprimidas en data/raw:
  - Adjunto IV: datos de fractura por pozo.
  - Capítulo IV: producción mensual de pozos no convencionales.
  - Padrón de pozos del Capítulo IV: coordenadas, tipo de pozo, operadora y área.

Uso como script (guarda la tabla en data/processed/pozos_modelo.csv):
    python src/features.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

RAIZ = Path(__file__).resolve().parents[1]

ARCHIVO_FRACTURA = "data/raw/datos-de-fractura-de-pozos-de-hidrocarburos-adjunto-iv-actualizacin-diaria.csv.gz"
ARCHIVO_PRODUCCION = "data/raw/produccin-de-pozos-de-gas-y-petrleo-no-convencional.csv.gz"
ARCHIVO_POZOS = "data/raw/capitulo-iv-pozos.csv.gz"

VENTANA = 12                                   # meses que suma el target
FECHA_CORTE = pd.Timestamp("2024-11-23")       # test: pozos fracturados desde esta fecha
RADIO_TIERRA_KM = 6371.0
RADIO_BUSQUEDA_KM = 5.0

# Producción temprana de pozos recientes. Solo se usa si ya estaba cargada (fechaingreso)
# antes de la fecha de fractura del pozo a predecir.
MESES_INICIALES = 3       # meses de vida que suma la producción temprana
VENTANA_RECIENTE = 24     # vecinos recientes: arrancaron en los últimos 24 meses
VENTANA_CUENCA = 9        # tendencia de la cuenca: arrancaron en los últimos 9 meses (unos 6 con datos cargados)

# Rangos físicamente posibles; lo que cae afuera se considera error de carga y pasa a NaN
LIMITES = {
    "presion_maxima_psi": (1_000, 20_000),
    "potencia_equipos_fractura_hp": (1_000, 100_000),
    "agua_inyectada_m3": (100, 300_000),
    "arena_bombeada_importada_tn": (0, 20_000),
}

OPERADORAS = {
    "YPF S.A.": "YPF",
    "VISTA ENERGY ARGENTINA SAU": "Vista",
    "SHELL ARGENTINA S.A.": "Shell",
    "PAN AMERICAN ENERGY SL": "PAE",
    "PHOENIX GLOBAL RESOURCES S.A.": "Phoenix",
    "CHEVRON ARGENTINA S.R.L.": "Chevron",
    "PAMPA ENERGIA S.A.": "Pampa",
    "TECPETROL S.A.": "Tecpetrol",
    "PLUSPETROL CUENCA NEUQUINA S.R.L.": "Pluspetrol",
}

COLUMNAS = [
    "idpozo", "sigla", "empresa", "op", "area", "lon", "lat", "fecha_fractura", "anio",
    "tipo_terminacion", "longitud_rama_horizontal_m", "cantidad_fracturas", "arena_tn",
    "frac_arena_importada", "agua_inyectada_m3", "presion_maxima_psi",
    "potencia_equipos_fractura_hp", "arena_por_m", "agua_por_m", "m_por_etapa",
    "n_prev_1km", "n_prev_3km", "dist_prev_km", "log_pet12_vec3", "pet_por_m_vec3", "n_con_3km",
    "pet3_por_m_vec_rec", "n_vec_rec", "pet3_por_m_cuenca",
    "t0", "pet12", "gas12", "log_pet12",
]

# Tabla mínima del modelo final: identificación, grupo de operadora (para el rango P10-P90),
# las 8 features de diseño y ubicación, y el target
COLUMNAS_MODELO = [
    "idpozo", "op", "fecha_fractura", "anio",
    "tipo_terminacion", "longitud_rama_horizontal_m", "arena_por_m", "agua_por_m", "m_por_etapa",
    "frac_arena_importada", "lon", "lat",
    "pet12", "log_pet12",
]


def _mes_absoluto(anio, mes):
    """Convierte año y mes en un entero que avanza de a uno por mes calendario."""
    return anio * 12 + mes - 1


# --------------------------------------------------------------------------- carga

def cargar_fuentes(carpeta: Path = RAIZ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Lee las tres fuentes crudas con solo las columnas necesarias."""
    carpeta = Path(carpeta)
    fractura = pd.read_csv(carpeta / ARCHIVO_FRACTURA, encoding="utf-8-sig")
    pozos = pd.read_csv(
        carpeta / ARCHIVO_POZOS, encoding="utf-8-sig",
        usecols=["idpozo", "empresa", "area", "tipopozo", "geojson"],
    )
    produccion = pd.read_csv(
        carpeta / ARCHIVO_PRODUCCION, encoding="utf-8-sig", low_memory=False,
        usecols=["anio", "mes", "idpozo", "prod_pet", "prod_gas", "fechaingreso"],
    )
    return fractura, pozos, produccion


# --------------------------------------------------------------------------- limpieza por fuente

def preparar_fractura(fractura: pd.DataFrame) -> pd.DataFrame:
    """Pozos horizontales de Vaca Muerta, con una sola fila por pozo."""
    fr = fractura[fractura.formacion_productiva.str.contains("vaca muerta", case=False, na=False)]
    # Un pozo puede estar cargado más de una vez: queda la carga más reciente
    fr = fr.sort_values("fecha_data").drop_duplicates("idpozo", keep="last")
    fr = fr[fr.longitud_rama_horizontal_m > 0].copy()
    fr["fecha_fractura"] = pd.to_datetime(fr.fecha_inicio_fractura, errors="coerce")
    fr["t_frac"] = _mes_absoluto(fr.fecha_fractura.dt.year, fr.fecha_fractura.dt.month)
    return fr


def preparar_padron(pozos: pd.DataFrame) -> pd.DataFrame:
    """Una fila por pozo con coordenadas extraídas del geojson."""
    pz = pozos.drop_duplicates("idpozo").copy()
    pz["lon"] = pz.geojson.str.extract(r"\[(-?[\d.]+)", expand=False).astype(float)
    pz["lat"] = pz.geojson.str.extract(r",\s*(-?[\d.]+)\]", expand=False).astype(float)
    return pz.drop(columns="geojson")


def _produccion_mensual(produccion: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Una fila por pozo-mes con el mes absoluto (t) y el primer mes con producción (t0)."""
    # Cada pozo-mes puede tener rectificaciones: queda la última
    prod = produccion.sort_values("fechaingreso").drop_duplicates(["idpozo", "anio", "mes"], keep="last").copy()
    prod["t"] = _mes_absoluto(prod.anio, prod.mes)
    for c in ["prod_pet", "prod_gas"]:
        prod[c] = prod[c].clip(lower=0)
    t_max = int(prod.t.max())
    activos = prod[(prod.prod_pet > 0) | (prod.prod_gas > 0)]
    t0 = activos.groupby("idpozo").t.min().rename("t0")
    return prod.join(t0, on="idpozo", how="inner"), t_max


def calcular_target(produccion: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """
    Acumuladas de los primeros 12 meses por pozo.

    Devuelve una tabla indexada por idpozo con pet12, gas12 y t0 (primer mes con petróleo
    o gas), y el último mes con datos de producción.
    """
    prod, t_max = _produccion_mensual(produccion)
    mes_vida = prod.t - prod.t0 + 1
    ventana = prod[(mes_vida >= 1) & (mes_vida <= VENTANA)]
    target = ventana.groupby("idpozo").agg(pet12=("prod_pet", "sum"), gas12=("prod_gas", "sum"))
    return target.join(prod.groupby("idpozo").t0.first()), t_max


def calcular_produccion_temprana(produccion: pd.DataFrame) -> pd.DataFrame:
    """
    Producción temprana por pozo, para las features de pozos recientes (no las usa el modelo final).

    pet3: petróleo de los primeros MESES_INICIALES meses. fecha_pet3: fecha en que quedó
    cargado por primera vez el último de esos meses (desde ahí se conoce).
    """
    primera_carga = produccion.groupby(["idpozo", "anio", "mes"]).fechaingreso.min().rename("primera_carga")
    prod, _ = _produccion_mensual(produccion)
    prod = prod.join(primera_carga, on=["idpozo", "anio", "mes"])
    inicial = prod[(prod.t >= prod.t0) & (prod.t - prod.t0 < MESES_INICIALES)]
    return pd.DataFrame({"pet3": inicial.groupby("idpozo").prod_pet.sum(),
                         "fecha_pet3": pd.to_datetime(inicial.groupby("idpozo").primera_carga.max())})


# --------------------------------------------------------------------------- cruce y filtros

def cruzar_y_filtrar(fr: pd.DataFrame, pz: pd.DataFrame, target: pd.DataFrame,
                     t_max: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Cruza las fuentes y aplica los filtros de alcance.

    Devuelve los pozos con target y los pozos recientes que todavía no completaron
    12 meses (no tienen target, pero sirven como vecinos).
    """
    df = fr.merge(pz, on="idpozo", how="inner")
    df = df[df.tipopozo == "Petrolífero"]
    df = df.merge(target, on="idpozo", how="inner")

    completos = df.t0 + VENTANA - 1 <= t_max
    recientes = df[~completos].copy()
    df = df[completos]
    # Producción que empieza más de un mes antes de la fractura: refractura o error de carga
    df = df[df.t0 >= df.t_frac - 1]
    df = df[df.pet12 > 0].copy()

    for c, (lo, hi) in LIMITES.items():
        df.loc[(df[c] < lo) | (df[c] > hi), c] = np.nan
    return df, recientes


# --------------------------------------------------------------------------- features

def agregar_features_diseno(df: pd.DataFrame) -> pd.DataFrame:
    """Totales e intensidades del diseño de fractura, contexto y target en log."""
    df = df.copy()
    df["arena_tn"] = df.arena_bombeada_nacional_tn + df.arena_bombeada_importada_tn.fillna(0)
    df["frac_arena_importada"] = df.arena_bombeada_importada_tn / df.arena_tn
    df["arena_por_m"] = df.arena_tn / df.longitud_rama_horizontal_m
    df["agua_por_m"] = df.agua_inyectada_m3 / df.longitud_rama_horizontal_m
    df["m_por_etapa"] = df.longitud_rama_horizontal_m / df.cantidad_fracturas
    df["anio"] = df.fecha_fractura.dt.year
    df["op"] = df.empresa.map(OPERADORAS).fillna("Otras")
    df["log_pet12"] = np.log(df.pet12)
    return df


def agregar_features_vecinos(df: pd.DataFrame, recientes: pd.DataFrame) -> pd.DataFrame:
    """
    Features de pozos vecinos sin leakage.

    Para cada pozo, al momento de su fractura (t_frac):
      - n_prev_1km, n_prev_3km: vecinos que ya producían (t0 < t_frac).
      - dist_prev_km: distancia al vecino previo más cercano (hasta 5 km).
      - log_pet12_vec3, pet_por_m_vec3, n_con_3km: vecinos a 3 km cuya ventana de 12 meses
        ya había terminado (t0 + 11 < t_frac), es decir, cuyo resultado ya se conocía.
      - pet3_por_m_vec_rec, n_vec_rec: vecinos a 3 km que arrancaron en los últimos
        VENTANA_RECIENTE meses y cuya producción temprana ya estaba cargada; mediana de su
        petróleo de los primeros MESES_INICIALES meses por metro de rama.
    El universo de vecinos incluye los pozos recientes sin target.
    """
    cols = ["idpozo", "lon", "lat", "t0", "pet12", "pet3", "fecha_pet3", "longitud_rama_horizontal_m"]
    univ = pd.concat([df[cols], recientes[[c for c in cols if c != "pet12"]]], ignore_index=True)
    univ = univ.dropna(subset=["lon", "lat"]).reset_index(drop=True)

    u_id = univ.idpozo.to_numpy()
    u_t0 = univ.t0.to_numpy()
    u_pet = univ.pet12.to_numpy()
    u_rama = univ.longitud_rama_horizontal_m.to_numpy()
    u_pet3_m = univ.pet3.to_numpy() / u_rama
    u_fecha3 = univ.fecha_pet3.to_numpy()

    arbol = BallTree(np.radians(univ[["lat", "lon"]].to_numpy()), metric="haversine")
    indices, distancias = arbol.query_radius(
        np.radians(df[["lat", "lon"]].to_numpy()), r=RADIO_BUSQUEDA_KM / RADIO_TIERRA_KM,
        return_distance=True,
    )

    filas = []
    for idpozo, t_frac, fecha, ii, dd in zip(df.idpozo, df.t_frac, df.fecha_fractura.to_numpy(),
                                             indices, distancias):
        d = dd * RADIO_TIERRA_KM
        propio = u_id[ii] == idpozo
        ii, d = ii[~propio], d[~propio]
        previo = u_t0[ii] < t_frac
        conocido = previo & (u_t0[ii] + VENTANA - 1 < t_frac) & (d <= 3)
        pet_con, rama_con = u_pet[ii[conocido]], u_rama[ii[conocido]]
        reciente = (u_fecha3[ii] < fecha) & (u_t0[ii] >= t_frac - VENTANA_RECIENTE) & (d <= 3)
        filas.append({
            "n_prev_1km": int((previo & (d <= 1)).sum()),
            "n_prev_3km": int((previo & (d <= 3)).sum()),
            "dist_prev_km": d[previo].min() if previo.any() else np.nan,
            "log_pet12_vec3": np.log(pet_con).mean() if conocido.any() else np.nan,
            "pet_por_m_vec3": np.median(pet_con / rama_con) if conocido.any() else np.nan,
            "n_con_3km": int(conocido.sum()),
            "pet3_por_m_vec_rec": np.median(u_pet3_m[ii[reciente]]) if reciente.any() else np.nan,
            "n_vec_rec": int(reciente.sum()),
        })
    vecinos = pd.DataFrame(filas, index=df.index)
    assert (vecinos.n_con_3km <= vecinos.n_prev_3km).all(), "leakage: vecinos conocidos > vecinos previos"
    assert (vecinos.n_vec_rec <= vecinos.n_prev_3km).all(), "leakage: vecinos recientes > vecinos previos"
    return pd.concat([df, vecinos], axis=1)


def agregar_tendencia_cuenca(df: pd.DataFrame, recientes: pd.DataFrame) -> pd.DataFrame:
    """
    pet3_por_m_cuenca: tendencia reciente de toda la cuenca al momento de la fractura.

    Mediana del petróleo de los primeros MESES_INICIALES meses por metro de rama de los pozos
    que arrancaron en los últimos VENTANA_CUENCA meses y cuya producción temprana ya estaba
    cargada en la fecha de fractura.
    """
    univ = pd.concat([df, recientes], ignore_index=True).dropna(subset=["pet3", "fecha_pet3"])
    t0 = univ.t0.to_numpy()
    fecha3 = univ.fecha_pet3.to_numpy()
    pet3_m = (univ.pet3 / univ.longitud_rama_horizontal_m).to_numpy()

    def mediana(fecha, t_frac):
        valores = pet3_m[(fecha3 < fecha) & (t0 >= t_frac - VENTANA_CUENCA)]
        return np.median(valores) if len(valores) else np.nan

    df = df.copy()
    df["pet3_por_m_cuenca"] = [mediana(f, t) for f, t in zip(df.fecha_fractura.to_numpy(), df.t_frac)]
    assert (df.fecha_pet3 > df.fecha_fractura).all(), "leakage: el propio pozo entra en la tendencia de la cuenca"
    return df


# --------------------------------------------------------------------------- pipeline

def _tabla_diseno(carpeta: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Pozos con target y features de diseño, los pozos recientes sin target y la producción cruda."""
    fractura, pozos, produccion = cargar_fuentes(carpeta)
    fr = preparar_fractura(fractura)
    pz = preparar_padron(pozos)
    target, t_max = calcular_target(produccion)
    df, recientes = cruzar_y_filtrar(fr, pz, target, t_max)
    return agregar_features_diseno(df), recientes, produccion


def _ordenar(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["fecha_fractura", "idpozo"], kind="stable").reset_index(drop=True)


def construir_tabla_modelo(carpeta: Path = RAIZ) -> pd.DataFrame:
    """Tabla por pozo con solo lo que usa el modelo final (diseño, ubicación y target)."""
    df, _, _ = _tabla_diseno(carpeta)
    return _ordenar(df)[COLUMNAS_MODELO]


def construir_tabla(carpeta: Path = RAIZ) -> pd.DataFrame:
    """
    Tabla por pozo completa: suma las features de vecinos y de producción temprana reciente,
    que se probaron en la selección de modelos y el modelo final no usa.
    """
    df, recientes, produccion = _tabla_diseno(carpeta)
    temprana = calcular_produccion_temprana(produccion)
    df, recientes = df.join(temprana, on="idpozo"), recientes.join(temprana, on="idpozo")
    df = agregar_features_vecinos(df, recientes)
    df = agregar_tendencia_cuenca(df, recientes)
    return _ordenar(df)[COLUMNAS]


def separar_train_test(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Partición temporal: test = pozos fracturados desde FECHA_CORTE."""
    es_test = df.fecha_fractura >= FECHA_CORTE
    return df[~es_test].copy(), df[es_test].copy()


if __name__ == "__main__":
    tabla = construir_tabla()
    salida = RAIZ / "data" / "processed" / "pozos_modelo.csv"
    salida.parent.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(salida, index=False)
    train, test = separar_train_test(tabla)
    print(f"{len(tabla)} pozos ({len(train)} train, {len(test)} test) -> {salida.relative_to(RAIZ)}")
