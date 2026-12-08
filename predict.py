"""
Aplica el modelo guardado por train.py a los pozos del test y guarda las predicciones.

El test se arma desde los CSV crudos con la misma regla que el train: pozos con 12 meses
de producción fracturados desde la fecha de corte guardada con el modelo. Si los datos se
actualizan, el test suma los pozos que fueron completando sus 12 meses.

Salida: resultados/predicciones_test.csv, con P10 / P50 / P90 del petróleo acumulado a
12 meses (m³) de cada pozo, y las métricas del test por pantalla.

Uso (después de python train.py):
    python predict.py
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / "src"))
import evaluacion as ev  # noqa: E402
import features  # noqa: E402
import modelos as mo  # noqa: E402

MODELO = RAIZ / "modelo" / "modelo_final.joblib"
SALIDA = RAIZ / "resultados" / "predicciones_test.csv"


def predecir(artefacto: dict, df: pd.DataFrame) -> pd.DataFrame:
    """P10 / P50 / P90 en log: el rango depende del grupo de operadora del pozo."""
    p50 = artefacto["modelo"].predict(mo.preparar_catboost(df, artefacto["columnas"]))
    grupo = np.where(df.op.isin(artefacto["operadoras_grandes"]), "grandes", "chicas")
    q10 = np.array([artefacto["cuantiles_residuos"][g][0] for g in grupo])
    q90 = np.array([artefacto["cuantiles_residuos"][g][1] for g in grupo])
    return pd.DataFrame({"grupo": grupo, "p10": p50 + q10, "p50": p50, "p90": p50 + q90}, index=df.index)


def main() -> None:
    artefacto = joblib.load(MODELO)
    tabla = features.construir_tabla_modelo(RAIZ)
    test = tabla[tabla.fecha_fractura >= artefacto["fecha_corte"]]
    pred = predecir(artefacto, test)

    salida = test[["idpozo", "op", "fecha_fractura"]].assign(
        grupo=pred.grupo,
        **{f"{p}_m3": np.exp(pred[p]).round(0) for p in ("p10", "p50", "p90")},
        real_m3=test.pet12.round(0),
    )
    SALIDA.parent.mkdir(exist_ok=True)
    salida.to_csv(SALIDA, index=False)

    m = ev.calcular_metricas(test.log_pet12, pred.p50, pred.p10, pred.p90)
    print(f"Test: {len(test)} pozos fracturados desde {artefacto['fecha_corte']:%d/%m/%Y}")
    print(f"  RMSE en log            {m['rmse_log']:.3f}")
    print(f"  Error % mediano        {m['error_pct_mediano']:.1f}%")
    print(f"  Sesgo % mediano        {m['sesgo_pct_mediano']:+.1f}%")
    print(f"  Brecha cerrada top 30% {m['brecha_cerrada']:.1%}")
    print(f"  Cobertura P10-P90      {m['cobertura_p10_p90']:.1%} "
          f"({m['debajo_p10']:.1%} debajo del P10, {m['encima_p90']:.1%} encima del P90)")
    print(f"Predicciones guardadas en {SALIDA.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
