# Clasificador de Potabilidad de Agua

Proyecto final — Fundamentos de IA + Machine Learning (UNIMAG)

Sistema de apoyo para clasificar si una muestra de agua es potable o no, a partir de parámetros fisicoquímicos, pensado para operadores técnicos de sistemas de tratamiento de agua en comunidades con recursos limitados (contexto: Nueva Venecia, Ciénaga Grande de Santa Marta).

---

## 🧭 Guía rápida (primera vez en VS Code)

### Paso 1 — Instalar Python (si no lo tienes)
Verifica en una terminal si ya tienes Python instalado:
```
python3 --version
```
Si no aparece nada, descárgalo de https://www.python.org/downloads/ (marca la opción "Add Python to PATH" durante la instalación en Windows).

### Paso 2 — Abrir el proyecto en VS Code
1. Abre VS Code.
2. Ve a **Archivo → Abrir carpeta...** y selecciona la carpeta `proyecto-ml-agua` (esta que descargaste).
3. Si VS Code te sugiere instalar la extensión **Python** (de Microsoft), acéptalo — la necesitas para ejecutar el código.

### Paso 3 — Abrir una terminal dentro de VS Code
Menú superior: **Terminal → Nueva terminal** (o `Ctrl + ñ` / `` Ctrl + ` ``). Se abrirá una terminal ya ubicada dentro de la carpeta del proyecto.

### Paso 4 — Crear un entorno virtual (recomendado)
Esto evita conflictos con otros proyectos de Python que tengas.
```bash
python3 -m venv venv
```
Activarlo:
- **Windows (PowerShell):** `venv\Scripts\Activate.ps1`
- **Mac/Linux:** `source venv/bin/activate`

Sabrás que está activo porque el nombre `(venv)` aparece al inicio de la línea en la terminal. VS Code normalmente detecta el entorno solo y te preguntará si quieres usarlo como intérprete — di que sí.

### Paso 5 — Instalar las dependencias
```bash
pip install -r requirements.txt
```

### Paso 6 — Generar los datos y entrenar el modelo
```bash
cd src
python generate_synthetic_data.py
python model.py
python evaluate.py
cd ..
```
Esto crea el dataset, entrena y compara 3 modelos, guarda el mejor en `models/modelo_final.pkl`, y genera métricas + gráficos en `results/`.

> ⚠️ **Antes de la entrega final:** reemplaza el dataset sintético por el real. Descarga "Water Potability Dataset" de Kaggle y colócalo como `data/raw/water_potability.csv` (mismo nombre, mismas columnas). Luego repite el Paso 6.

### Paso 7 — Ejecutar la aplicación
```bash
streamlit run app/app.py
```
Se abrirá automáticamente en tu navegador (usualmente en `http://localhost:8501`). Ahí puedes ingresar los valores de una muestra y ver la predicción.

---

## 📁 Estructura del proyecto

```
proyecto-ml-agua/
├── data/
│   ├── raw/                     # dataset original (sintético o real)
│   └── processed/               # datos ya procesados (se genera solo)
├── src/
│   ├── generate_synthetic_data.py
│   ├── preprocessing.py
│   ├── model.py
│   ├── evaluate.py
│   └── predict.py
├── models/                      # modelo entrenado y artefactos (se genera solo)
├── app/
│   └── app.py                   # interfaz Streamlit
├── results/                     # métricas, gráficos e historial (se genera solo)
├── docs/
│   └── informe_tecnico.md       # documento técnico del proyecto
└── requirements.txt
```

## 🔁 Reproducibilidad
Todo el pipeline es reproducible ejecutando en orden los scripts del Paso 6. Los artefactos (scaler, nombres de columnas, modelo) se guardan en `models/` para que la app de inferencia no dependa de volver a entrenar cada vez.

## ⚠️ Limitaciones
Este sistema es una herramienta de **apoyo a la decisión**, no reemplaza el análisis de laboratorio certificado. Ver `docs/informe_tecnico.md`, sección 4.3 y 5, para el detalle completo de limitaciones y consideraciones éticas.
# clasificador-potabilidad-agua
