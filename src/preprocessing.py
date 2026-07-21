"""
preprocessing.py

Pipeline de preprocesamiento de datos para el proyecto de clasificacion
de potabilidad de agua.

Flujo:
1. Cargar datos crudos (data/raw/water_potability.csv)
2. Imputar valores nulos (mediana por columna)
3. Separar features (X) y etiqueta (y)
4. Escalar features numericas
5. Balancear clases con SMOTE
6. Guardar datos procesados en data/processed/
"""

from pathlib import Path

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_PATH = BASE_DIR / "data" / "raw" / "water_potability.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"

TARGET_COL = "Potability"


def cargar_datos(path: Path = RAW_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontro el dataset en {path}.\n"
            "Ejecuta primero: python src/generate_synthetic_data.py\n"
            "o coloca el dataset real de Kaggle en data/raw/water_potability.csv"
        )
    return pd.read_csv(path)


def imputar_nulos(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.columns:
        if df[col].isnull().any():
            mediana = df[col].median()
            df[col] = df[col].fillna(mediana)
    return df


def preparar_datos(test_size: float = 0.2, random_state: int = 42):
    """
    Ejecuta el pipeline completo y devuelve X_train, X_test, y_train, y_test
    ya escalados y balanceados (balanceo SOLO sobre el set de entrenamiento).
    """
    df = cargar_datos()
    df = imputar_nulos(df)

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Balanceo de clases SOLO en entrenamiento (nunca en test, para no sesgar la evaluacion)
    smote = SMOTE(random_state=random_state)
    X_train_bal, y_train_bal = smote.fit_resample(X_train_scaled, y_train)

    # Persistir artefactos necesarios para la app de inferencia
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, MODELS_DIR / "scaler.pkl")
    joblib.dump(list(X.columns), MODELS_DIR / "feature_names.pkl")

    pd.DataFrame(X_test_scaled, columns=X.columns).assign(**{TARGET_COL: y_test.values}).to_csv(
        PROCESSED_DIR / "test_set.csv", index=False
    )

    return X_train_bal, X_test_scaled, y_train_bal, y_test.values


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = preparar_datos()
    print("Preprocesamiento completo.")
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"Distribucion train balanceado: {pd.Series(y_train).value_counts().to_dict()}")
