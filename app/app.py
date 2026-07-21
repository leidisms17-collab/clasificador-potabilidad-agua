"""
app.py

Interfaz web (Streamlit) del sistema de clasificacion de potabilidad de agua.

Ejecutar con:
    streamlit run app/app.py
"""

import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

# Permitir importar los modulos de src/
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR / "src"))

from predict import predecir_muestra  # noqa: E402

HISTORIAL_PATH = BASE_DIR / "results" / "historial_predicciones.csv"

st.set_page_config(page_title="Clasificador de Potabilidad de Agua", page_icon="💧", layout="centered")

st.title("💧 Clasificador de Potabilidad de Agua")
st.caption(
    "Herramienta de apoyo para operadores tecnicos de sistemas de tratamiento de agua. "
    "No reemplaza el analisis de laboratorio certificado."
)

st.markdown("### Ingresa los valores de la muestra")

col1, col2 = st.columns(2)

with col1:
    ph = st.number_input("pH", min_value=0.0, max_value=14.0, value=7.0, step=0.1)
    hardness = st.number_input("Dureza (Hardness, mg/L)", min_value=0.0, value=196.0)
    solids = st.number_input("Solidos disueltos (Solids, ppm)", min_value=0.0, value=21900.0)
    chloramines = st.number_input("Cloraminas (Chloramines, ppm)", min_value=0.0, value=7.1)
    sulfate = st.number_input("Sulfatos (Sulfate, mg/L)", min_value=0.0, value=333.0)

with col2:
    conductivity = st.number_input("Conductividad (Conductivity, µS/cm)", min_value=0.0, value=426.0)
    organic_carbon = st.number_input("Carbono organico (Organic_carbon, ppm)", min_value=0.0, value=14.3)
    trihalomethanes = st.number_input("Trihalometanos (Trihalomethanes, µg/L)", min_value=0.0, value=66.4)
    turbidity = st.number_input("Turbidez (Turbidity, NTU)", min_value=0.0, value=3.97)

if st.button("Evaluar muestra", type="primary"):
    valores = {
        "ph": ph,
        "Hardness": hardness,
        "Solids": solids,
        "Chloramines": chloramines,
        "Sulfate": sulfate,
        "Conductivity": conductivity,
        "Organic_carbon": organic_carbon,
        "Trihalomethanes": trihalomethanes,
        "Turbidity": turbidity,
    }

    try:
        resultado = predecir_muestra(valores)
    except FileNotFoundError:
        st.error(
            "No se encontro el modelo entrenado. Ejecuta primero:\n\n"
            "1. python src/generate_synthetic_data.py\n"
            "2. python src/model.py\n\n"
            "(o coloca el dataset real en data/raw/ y luego entrena el modelo)"
        )
        st.stop()

    if resultado["potable"]:
        st.success(resultado["mensaje"])
    else:
        st.error(resultado["mensaje"])

    st.metric("Probabilidad de ser potable", f"{resultado['probabilidad_potable']*100:.1f}%")

    # Persistencia: guardar cada evaluacion en un historial CSV
    fila_historial = {**valores, **{
        "prediccion": "Potable" if resultado["potable"] else "No potable",
        "probabilidad_potable": resultado["probabilidad_potable"],
        "fecha": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }}

    HISTORIAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    if HISTORIAL_PATH.exists():
        historial = pd.read_csv(HISTORIAL_PATH)
        historial = pd.concat([historial, pd.DataFrame([fila_historial])], ignore_index=True)
    else:
        historial = pd.DataFrame([fila_historial])
    historial.to_csv(HISTORIAL_PATH, index=False)

st.markdown("---")
st.markdown("### Historial de muestras evaluadas")

if HISTORIAL_PATH.exists():
    historial = pd.read_csv(HISTORIAL_PATH)
    st.dataframe(historial.sort_values("fecha", ascending=False), use_container_width=True)
else:
    st.info("Aun no hay muestras evaluadas en esta sesion.")
