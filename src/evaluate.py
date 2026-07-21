"""
evaluate.py

Evalua el modelo final guardado: metricas, matriz de confusion e
importancia de variables. Guarda todo en results/ para dejar evidencia
del desempeno (requisito del alcance minimo del proyecto).
"""

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
GRAFICOS_DIR = RESULTS_DIR / "graficos"
PROCESSED_DIR = BASE_DIR / "data" / "processed"


def evaluar_modelo():
    modelo = joblib.load(MODELS_DIR / "modelo_final.pkl")
    feature_names = joblib.load(MODELS_DIR / "feature_names.pkl")

    test_df = pd.read_csv(PROCESSED_DIR / "test_set.csv")
    X_test = test_df.drop(columns=["Potability"])
    y_test = test_df["Potability"]

    y_pred = modelo.predict(X_test)

    metricas = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
    }

    print("Metricas del modelo final:")
    for k, v in metricas.items():
        print(f"  {k}: {v:.4f}")
    print("\nReporte de clasificacion:")
    print(classification_report(y_test, y_pred))

    GRAFICOS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Matriz de confusion
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No potable", "Potable"],
                yticklabels=["No potable", "Potable"])
    plt.xlabel("Prediccion")
    plt.ylabel("Real")
    plt.title("Matriz de confusion - Modelo final")
    plt.tight_layout()
    plt.savefig(GRAFICOS_DIR / "matriz_confusion.png", dpi=150)
    plt.close()

    # Importancia de variables (si el modelo lo soporta)
    if hasattr(modelo, "feature_importances_"):
        importancias = pd.Series(modelo.feature_importances_, index=feature_names)
        importancias = importancias.sort_values(ascending=True)
        plt.figure(figsize=(7, 5))
        importancias.plot(kind="barh", color="steelblue")
        plt.title("Importancia de variables")
        plt.xlabel("Importancia")
        plt.tight_layout()
        plt.savefig(GRAFICOS_DIR / "importancia_variables.png", dpi=150)
        plt.close()

    with open(RESULTS_DIR / "metricas.json", "w") as f:
        json.dump(metricas, f, indent=2)

    print(f"\nGraficos y metricas guardados en: {RESULTS_DIR}")
    return metricas


if __name__ == "__main__":
    evaluar_modelo()
