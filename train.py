"""
Entrena el modelo final y lo guarda en modelo/modelo_final.joblib.

Modelo: CatBoost con la configuración base, 8 variables de diseño y ubicación, target
log(petróleo acumulado a 12 meses). Se entrena con todos los pozos fracturados antes de
FECHA_CORTE (los posteriores quedan para el test).

Rango P10 / P90: percentiles 10 y 90 de los errores fuera de muestra del train (cada año
predicho con un modelo entrenado con los años anteriores), por separado para operadoras
grandes y chicas.

Uso:
    python train.py
"""
import sys
from pathlib import Path

import joblib

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / "src"))
import features  # noqa: E402
import intervalos as iv  # noqa: E402
import modelos as mo  # noqa: E402

SALIDA = RAIZ / "modelo" / "modelo_final.joblib"


def main() -> None:
    train, _ = features.separar_train_test(features.construir_tabla_modelo(RAIZ))

    modelo = mo.construir_modelo(iv.MODELO, iv.COLS)
    modelo.fit(mo.preparar_catboost(train, iv.COLS), train.log_pet12)

    residuos = iv.residuos_fuera_de_muestra(train, n_anios=train.anio.nunique())
    cuantiles = {grupo: tuple(float(q) for q in iv.cuantiles_grupo(residuos, chica=grupo == "chicas"))
                 for grupo in ("grandes", "chicas")}

    SALIDA.parent.mkdir(exist_ok=True)
    joblib.dump({
        "modelo": modelo,
        "columnas": iv.COLS,
        "operadoras_grandes": iv.OPERADORAS_GRANDES,
        "cuantiles_residuos": cuantiles,
        "fecha_corte": features.FECHA_CORTE,
        "semilla": mo.SEMILLA,
    }, SALIDA)

    print(f"Modelo entrenado con {len(train)} pozos (fracturados antes de {features.FECHA_CORTE:%d/%m/%Y})")
    for grupo, (q10, q90) in cuantiles.items():
        print(f"  Rango operadoras {grupo}: P10 = P50 {q10:+.3f}, P90 = P50 {q90:+.3f} (en log)")
    print(f"Guardado en {SALIDA.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
