# Predicción de producción de pozos de Vaca Muerta

Examen final de Análisis Predictivo (ITBA).

- **[Presentación interactiva](https://gbuhler-itba.github.io/Final-Analisis-Predictivo/presentacion/)** (se avanza con la rueda del mouse o las flechas)
- **[Presentación en PDF](https://gbuhler-itba.github.io/Final-Analisis-Predictivo/presentacion/presentacion.pdf)**
- **[Mapa interactivo de los pozos](https://gbuhler-itba.github.io/Final-Analisis-Predictivo/mapa_pozos.html)**

El modelo predice el **petróleo acumulado en los primeros 12 meses** de un pozo horizontal de Vaca Muerta **antes de fracturarlo**, a partir del diseño de la fractura y la ubicación. Además de la predicción central (P50), entrega un rango pesimista / optimista (P10 / P90).

**Para qué sirve:** ayudar al equipo de planeamiento de una operadora a ordenar las locaciones del plan anual y a definir qué producción asumir en la evaluación económica de cada pozo.

## Resultado en el test

Pozos fracturados desde el 23/11/2024 (331 pozos). El test se evaluó una sola vez, con el modelo elegido de antemano.

| Métrica | Modelo final | Curva tipo (baseline) |
|---|---|---|
| RMSE en log | **0,396** | 0,418 |
| Sesgo % mediano | **−3,1%** | +11,8% |
| Brecha cerrada en el top 30% | 53,9% | 64,6% |
| Cobertura del rango P10-P90 | 71% | 82% |

- **RMSE en log:** error típico en escala logarítmica, equivale a un error relativo (0,40 ≈ un factor de 1,5 hacia arriba o hacia abajo).
- **Sesgo % mediano:** positivo si tiende a sobreestimar, que es el error más caro (perforar un pozo que no paga).
- **Brecha cerrada en el top 30%:** si se perfora el 30% de los pozos mejor rankeados, qué parte de la distancia entre elegir al azar (0%) y elegir perfecto (100%) recorre el modelo.
- **Cobertura P10-P90:** porcentaje de pozos cuya producción real cae dentro del rango (lo ideal es ~80%).

El modelo tiene menos error y casi no tiene sesgo, mientras que la curva tipo sobreestima 12%. En este período la curva tipo ordenó mejor los pozos, algo que en la validación pasó solo en 1 de los 5 años, y su rango cubre más porque es más ancho. El detalle está en `04_modelo_final.ipynb`.

## Modelo final

- **CatBoost** con la configuración base, sin tunear (el tuneo no mejoró en la validación anidada).
- **8 variables:** largo de rama, arena por metro, agua por metro, metros por etapa, fracción de arena importada, tipo de terminación, longitud y latitud.
- **Target:** log del petróleo acumulado a 12 meses.
- **Rango P10 / P90:** percentiles 10 y 90 de los errores fuera de muestra del train, por separado para operadoras grandes (YPF, Vista, Shell, PAE) y chicas.

## Cómo correrlo

Requiere Python 3.9.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Entrenar y guardar el modelo final (unos 15 segundos):

```bash
python train.py
```

Aplicarlo al test (unos 12 segundos). Guarda las predicciones en `resultados/predicciones_test.csv` e imprime las métricas:

```bash
python predict.py
```

`train.py` replica exactamente el modelo final a partir de los datos de `data/raw`. El modelo ya entrenado también está en `modelo/modelo_final.joblib`, así que `predict.py` se puede correr directamente.

## Datos

Datos abiertos de la Secretaría de Energía de la Nación, en `data/raw` (comprimidos):

- **Adjunto IV:** datos de fractura por pozo.
- **Capítulo IV:** producción mensual de pozos no convencionales.
- **Padrón de pozos del Capítulo IV:** coordenadas, tipo de pozo, operadora y área.

Las fuentes se actualizan a diario. El repo incluye la versión usada en este trabajo para que los resultados se puedan replicar exactamente. Con datos actualizados (reemplazando los archivos de `data/raw` por los nuevos, comprimidos con el mismo nombre), `predict.py` sigue funcionando y suma al test los pozos que fueron completando sus 12 meses.

En un uso real habría que automatizar la descarga y reentrenar periódicamente, comparando cada modelo nuevo contra el anterior antes de reemplazarlo.

## Estructura

| Archivo o carpeta | Contenido |
|---|---|
| `EDA_vaca_muerta.ipynb` | Análisis exploratorio y construcción de la tabla por pozo |
| `mapa_pozos.html` | Mapa interactivo de los pozos (lo genera el EDA): color por producción por metro y ficha de cada pozo al hacer clic |
| `02_baselines.ipynb` | Partición y baselines (mediana, log-log, curva tipo): resultados y dónde se equivocan |
| `03_seleccion_modelos.ipynb` | Selección de modelos: 5 modelos × 5 grupos de features, validación anidada con tuneo, estrategias contra el drift, piso de error, la caída desde 2023 y las ideas probadas después |
| `04_modelo_final.ipynb` | Rango P10-P90, análisis de errores, SHAP y evaluación en el test |
| `train.py` / `predict.py` | Entrenamiento del modelo final y aplicación al test |
| `src/features.py` | De los datos crudos a la tabla por pozo (limpieza, filtros, features y target) |
| `src/evaluacion.py` | Validación con ventana expansiva y métricas |
| `src/baselines.py` | Baselines |
| `src/modelos.py` | Modelos candidatos y grupos de features |
| `src/seleccion.py` | Rondas de selección de modelos (unos 7 minutos; guarda en `resultados/`) |
| `src/intervalos.py` | Comparación de métodos para el rango P10-P90 (unos 3 minutos) |
| `resultados/` | Resultados de la selección de modelos, de los intervalos y predicciones del test |
| `data/processed/` | Tablas por pozo generadas por el EDA y por `src/features.py` |

## Validación

- **Partición temporal:** el test son los pozos más recientes (desde el 23/11/2024). El corte por fecha deja los pozos de un mismo pad del mismo lado.
- **Selección de modelos con ventana expansiva** dentro del train: para cada año de 2020 a 2024, entrenar con los años anteriores y validar en ese año. Mezclar al azar sobreestima el rendimiento porque el diseño de los pozos cambió mucho con los años.
- **Sin información del futuro:** todas las features están disponibles al momento de fracturar.
