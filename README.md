# Credit Risk MLOps

Proyecto de Machine Learning para predecir riesgo crediticio utilizando el German Credit Dataset.

## Objetivo
Desarrollar un modelo de clasificación para identificar clientes con alto riesgo de impago y desplegarlo como API.

## Tecnologías
- Python
- pandas
- scikit-learn
- FastAPI
- MLflow
- Docker

## Modelos
- Logistic Regression
- Random Forest

## Métricas
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

## Estructura
- `src/`: entrenamiento y preprocessing
- `app/`: API
- `models/`: modelo entrenado (no incluido en repo)
- `data/`: dataset (no incluido)

## Ejecución

Entrenamiento:
```bash
python src/train.py