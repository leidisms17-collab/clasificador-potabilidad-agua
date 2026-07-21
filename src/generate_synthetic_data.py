"""
generate_synthetic_data.py

Genera un dataset SINTETICO con la misma estructura del dataset publico
"Water Quality / Water Potability" de Kaggle, para poder ejecutar y probar
todo el pipeline del proyecto SIN depender de una descarga externa.

IMPORTANTE:
Este dataset sintetico sirve para desarrollar y probar el codigo, pero
para el entregable final del curso se recomienda reemplazarlo por el
dataset real descargado de Kaggle:

    https://www.kaggle.com/datasets/adityakadiwal/water-potability

Pasos para usar el dataset real:
1. Descargar el archivo water_potability.csv desde el link de arriba.
2. Colocarlo en: data/raw/water_potability.csv
3. Ejecutar el pipeline normalmente (src/preprocessing.py lo detecta solo).
"""

import numpy as np
import pandas as pd
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)


def generar_dataset(n_samples: int = 3000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Rangos inspirados en los valores tipicos del dataset real de Kaggle
    ph = rng.normal(7.0, 1.5, n_samples)
    hardness = rng.normal(196, 32, n_samples)
    solids = rng.normal(21900, 8700, n_samples)
    chloramines = rng.normal(7.1, 1.6, n_samples)
    sulfate = rng.normal(333, 41, n_samples)
    conductivity = rng.normal(426, 80, n_samples)
    organic_carbon = rng.normal(14.3, 3.3, n_samples)
    trihalomethanes = rng.normal(66.4, 16.2, n_samples)
    turbidity = rng.normal(3.97, 0.78, n_samples)

    df = pd.DataFrame({
        "ph": ph,
        "Hardness": hardness,
        "Solids": solids,
        "Chloramines": chloramines,
        "Sulfate": sulfate,
        "Conductivity": conductivity,
        "Organic_carbon": organic_carbon,
        "Trihalomethanes": trihalomethanes,
        "Turbidity": turbidity,
    })

    # Regla sintetica para generar la etiqueta Potability de forma no trivial
    # (mezcla varias variables + ruido, para que el problema no sea perfecto)
    score = (
        -0.35 * (df["ph"] - 7).abs()
        - 0.00002 * (df["Solids"] - 20000).clip(lower=0)
        - 0.05 * (df["Turbidity"] - 4).clip(lower=0)
        - 0.02 * (df["Trihalomethanes"] - 80).clip(lower=0)
        + rng.normal(0, 1.0, n_samples)
    )
    threshold = np.quantile(score, 0.61)  # ~39% potable, similar al dataset real
    df["Potability"] = (score > threshold).astype(int)

    # Insertar nulos en columnas que en el dataset real tienen muchos NaN
    for col, frac in [("ph", 0.15), ("Sulfate", 0.24), ("Trihalomethanes", 0.05)]:
        mask = rng.random(n_samples) < frac
        df.loc[mask, col] = np.nan

    return df


if __name__ == "__main__":
    df = generar_dataset()
    out_path = RAW_DIR / "water_potability.csv"
    df.to_csv(out_path, index=False)
    print(f"Dataset sintetico generado en: {out_path}")
    print(df["Potability"].value_counts(normalize=True))
