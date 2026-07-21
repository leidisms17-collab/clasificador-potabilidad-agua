"""
predict.py

Funcion de inferencia: recibe las caracteristicas fisicoquimicas de una
muestra de agua y devuelve la prediccion de potabilidad + probabilidad.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

_modelo = None
_scaler = None
_feature_names = None


def _cargar_artefactos():
    global _modelo, _scaler, _feature_names
    if _modelo is None:
        _modelo = joblib.load(MODELS_DIR / "modelo_final.pkl")
        _scaler = joblib.load(MODELS_DIR / "scaler.pkl")
        _feature_names = joblib.load(MODELS_DIR / "feature_names.pkl")
    return _modelo, _scaler, _feature_names


def predecir_muestra(valores: dict) -> dict:
    """
    valores: diccionario con las 9 caracteristicas, por ejemplo:
        {
            "ph": 7.2, "Hardness": 200, "Solids": 20000,
            "Chloramines": 7.0, "Sulfate": 330, "Conductivity": 420,
            "Organic_carbon": 14.0, "Trihalomethanes": 65, "Turbidity": 4.0
        }
    Devuelve: {"potable": bool, "probabilidad_potable": float, "mensaje": str}
    """
    modelo, scaler, feature_names = _cargar_artefactos()

    fila = pd.DataFrame([valores])[feature_names]
    fila_escalada = scaler.transform(fila)

    pred = modelo.predict(fila_escalada)[0]
    prob = modelo.predict_proba(fila_escalada)[0][1]

    mensaje = (
        "Muestra clasificada como POTABLE segun el modelo. "
        "Aun asi, se recomienda confirmar con analisis de laboratorio certificado."
        if pred == 1
        else
        "Muestra clasificada como NO POTABLE segun el modelo. "
        "Se recomienda no consumir y confirmar con analisis de laboratorio."
    )

    return {
        "potable": bool(pred),
        "probabilidad_potable": float(prob),
        "mensaje": mensaje,
    }
