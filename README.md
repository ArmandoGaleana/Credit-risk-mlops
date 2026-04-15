# Credit Risk MLOps - German Credit Dataset

Proyecto de Machine Learning aplicado a riesgo crediticio usando el dataset German Credit.

## Objetivo
Predecir si un cliente representa un riesgo crediticio alto o bajo a partir de variables demográficas y financieras.

## Dataset
El proyecto utiliza el German Credit Dataset.  
La variable objetivo es:

- `risk = good` → 0
- `risk = bad` → 1

## Tecnologías
- Python
- pandas
- scikit-learn
- FastAPI
- joblib

## Estructura del proyecto
- `src/`: entrenamiento, preprocessing y predicción
- `app/`: API de inferencia
- `models/`: modelo entrenado y métricas
- `data/raw/`: dataset original

## Modelos usados
- Logistic Regression
- Random Forest

## Métricas evaluadas
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

## Ejecutar entrenamiento
```bash
python src/train.py