# Informe Técnico

## Clasificador de Potabilidad de Agua para Apoyo a Operadores de Sistemas de Tratamiento

**Curso:** Fundamentos de IA + Machine Learning — Ingeniería Electrónica, UNIMAG
**Profesor:** Rafael David Linero Ramos, PhD(c).

---

## 1. Definición del problema y del usuario objetivo

### 1.1 Título del proyecto
Sistema de apoyo a la decisión para clasificación de potabilidad de agua, orientado a operadores técnicos de sistemas de tratamiento de aguas domésticas en contextos de recursos limitados.

### 1.2 Descripción del caso de uso
En comunidades como Nueva Venecia (Ciénaga Grande de Santa Marta), el monitoreo continuo de la calidad del agua tratada suele depender de análisis de laboratorio, que no siempre están disponibles con la frecuencia deseada. Este proyecto propone una herramienta que, a partir de parámetros fisicoquímicos que un operador técnico puede medir con instrumentos básicos y de bajo costo (kit de pH, medidor TDS/conductividad, turbidímetro portátil, kits colorimétricos de sulfatos y cloraminas), entregue una clasificación preliminar de potabilidad como primera alerta.

### 1.3 Perfil del usuario objetivo
Operador o encargado técnico de un sistema comunitario de tratamiento de aguas domésticas, con acceso a instrumentación básica de medición pero sin acceso constante a un laboratorio certificado.

### 1.4 Justificación académica y técnica
El proyecto integra las unidades de preprocesamiento de datos, evaluación de modelos y modelos supervisados vistas en el curso, aplicadas a un problema de clasificación binaria con relevancia social directa. Se prioriza la interpretabilidad del modelo (importancia de variables) para que sea útil como herramienta de apoyo, no como caja negra.

---

## 2. Diseño funcional y arquitectura

### 2.1 Diagrama de arquitectura (descripción textual)

```
[Usuario] 
   ↓ (ingresa valores fisicoquímicos)
[Interfaz Streamlit - app/app.py]
   ↓
[Módulo de inferencia - src/predict.py]
   ↓                              ↑
[Scaler + Modelo entrenado]  [Artefactos - models/]
   ↓
[Predicción + probabilidad]
   ↓
[Historial persistido - results/historial_predicciones.csv]
```

Pipeline de entrenamiento (offline, ejecutado una vez):

```
[Dataset crudo - data/raw/] 
   → [Preprocesamiento - src/preprocessing.py: imputación, escalado, SMOTE]
   → [Entrenamiento y comparación de modelos - src/model.py]
   → [Modelo final serializado - models/modelo_final.pkl]
   → [Evaluación - src/evaluate.py: métricas + gráficos]
```

### 2.2 Flujo de usuario
1. El operador abre la aplicación web.
2. Ingresa los valores medidos de la muestra de agua.
3. El sistema devuelve: clasificación (potable/no potable), probabilidad y un mensaje de recomendación.
4. La muestra queda registrada en el historial para trazabilidad.

### 2.3 Requerimientos funcionales y no funcionales
Ver secciones correspondientes en el enunciado del proyecto; cubiertos por: carga de datos, preprocesamiento documentado, modelo integrado, entrenamiento/evaluación, visualización de métricas, persistencia de historial y esta documentación.

---

## 3. Datos y componente inteligente

### 3.1 Fuente de datos
Dataset de referencia: **Water Potability Dataset** (Kaggle, dominio público), con variables fisicoquímicas y etiqueta binaria de potabilidad.

> **Nota de transparencia:** para el desarrollo y prueba de este proyecto se utilizó un dataset **sintético** (`src/generate_synthetic_data.py`) que replica la estructura, rangos de valores y proporción de clases del dataset real, dado que no se contó con acceso directo de descarga en el entorno de desarrollo. Se recomienda sustituir por el dataset real antes de la entrega final, colocándolo en `data/raw/water_potability.csv` — el pipeline lo detecta automáticamente sin cambios de código.

### 3.2 Variables utilizadas
pH, Dureza, Sólidos disueltos, Cloraminas, Sulfatos, Conductividad, Carbono orgánico, Trihalometanos, Turbidez.

### 3.3 Pipeline de preprocesamiento
1. Imputación de nulos por mediana.
2. Escalado estándar (`StandardScaler`).
3. Balanceo de clases con SMOTE (solo sobre el conjunto de entrenamiento).
4. División train/test 80/20 estratificada.

### 3.4 Modelo
Se entrenaron y compararon tres modelos: Regresión Logística, Random Forest y Gradient Boosting, seleccionando automáticamente el de mejor F1-score sobre el conjunto de prueba.

---

## 4. Validación técnica y funcional

### 4.1 Métricas obtenidas
_(Completar con los valores reales al ejecutar `src/evaluate.py` sobre el dataset final)_

Ver `results/metricas.json` y `results/graficos/` para la matriz de confusión y la importancia de variables.

### 4.2 Pruebas funcionales
- Verificación de que la interfaz maneja campos vacíos o fuera de rango.
- Prueba de inferencia con casos límite (valores extremos de turbidez y pH).
- Verificación de persistencia correcta del historial entre sesiones.

### 4.3 Limitaciones identificadas
- El modelo no detecta contaminación biológica (bacterias, virus) ni metales pesados — solo los parámetros fisicoquímicos incluidos.
- El dataset de entrenamiento (sintético o real de Kaggle) no proviene específicamente de Nueva Venecia, por lo que las distribuciones reales de la zona podrían diferir.
- Es una herramienta de apoyo a la decisión, no un sustituto del análisis de laboratorio certificado.

---

## 5. Consideraciones éticas y de uso responsable

- **Riesgo de falsos negativos:** una muestra clasificada como "potable" que en realidad no lo sea podría generar falsa confianza. La interfaz incluye advertencia explícita en cada predicción.
- **Sesgo de datos:** si el dataset de entrenamiento no representa las condiciones reales de la zona de despliegue, el modelo puede tener desempeño degradado en campo.
- **Accesibilidad:** el caso de uso asume que el operador cuenta con instrumentos básicos de medición (pH, TDS, turbidímetro); en contextos donde ni siquiera esto está disponible, el sistema no es aplicable aún — se documenta como línea futura de trabajo (ej. adquisición de kit básico de bajo costo).
- **Uso responsable:** el sistema debe presentarse siempre como herramienta de primera alerta, nunca como certificación de potabilidad.

## 6. Proyección futura
- Reentrenar con datos reales medidos en campo en Nueva Venecia.
- Explorar un módulo complementario de clasificación por imagen (turbidez visual) como capa adicional, no como reemplazo del análisis fisicoquímico.
- Incorporar alertas automáticas cuando una muestra sea clasificada como no potable de forma recurrente.
