"""
model.py

Entrena y compara varios modelos de clasificacion para predecir potabilidad
del agua, y guarda el mejor como modelo final.
"""

import json
from pathlib import Path

import joblib
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from preprocessing import preparar_datos

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"


def entrenar_y_comparar():
    X_train, X_test, y_train, y_test = preparar_datos()

    modelos = {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=42),
        "random_forest": RandomForestClassifier(n_estimators=300, random_state=42),
        "gradient_boosting": GradientBoostingClassifier(random_state=42),
    }

    resultados = {}
    mejores = {}

    for nombre, modelo in modelos.items():
        modelo.fit(X_train, y_train)
        y_pred = modelo.predict(X_test)
        f1 = f1_score(y_test, y_pred)
        resultados[nombre] = f1
        mejores[nombre] = modelo
        print(f"{nombre}: F1-score = {f1:.4f}")

    mejor_nombre = max(resultados, key=resultados.get)
    mejor_modelo = mejores[mejor_nombre]
    print(f"\nMejor modelo: {mejor_nombre} (F1 = {resultados[mejor_nombre]:.4f})")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(mejor_modelo, MODELS_DIR / "modelo_final.pkl")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "comparacion_modelos.json", "w") as f:
        json.dump({
            "resultados_f1": resultados,
            "modelo_seleccionado": mejor_nombre,
        }, f, indent=2)

    return mejor_nombre, mejor_modelo, X_test, y_test


if __name__ == "__main__":
    entrenar_y_comparar()
