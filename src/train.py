import json
import joblib
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from config import (
    DATA_PATH,
    METRICS_PATH,
    MODEL_DIR,
    MODEL_PATH,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
)
from data_preprocessing import (
    build_preprocessor,
    clean_column_names,
    drop_unnecessary_columns,
)


def load_data(path):
    df = pd.read_csv(path)
    df = clean_column_names(df)
    df = drop_unnecessary_columns(df)
    return df


def validate_target(df: pd.DataFrame, target_column: str):
    if target_column not in df.columns:
        raise ValueError(
            f"No se encontró la columna objetivo '{target_column}'. "
            f"Columnas disponibles: {list(df.columns)}"
        )


def prepare_target(y: pd.Series) -> pd.Series:
    y = y.astype(str).str.strip().str.lower()

    mapping = {
        "good": 0,
        "bad": 1,
    }

    unique_values = set(y.unique())
    expected_values = set(mapping.keys())

    if not unique_values.issubset(expected_values):
        raise ValueError(
            "Valores inesperados en la variable objetivo. "
            f"Valores encontrados: {unique_values}"
        )

    return y.map(mapping).astype(int)


def evaluate_model(model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1_score": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
    }

    return metrics


def log_model_to_mlflow(model_name, model, metrics, params):
    with mlflow.start_run(run_name=model_name):
        mlflow.log_param("model_name", model_name)

        for param_name, param_value in params.items():
            mlflow.log_param(param_name, param_value)

        for metric_name in ["accuracy", "precision", "recall", "f1_score", "roc_auc"]:
            mlflow.log_metric(metric_name, metrics[metric_name])

        mlflow.sklearn.log_model(model, artifact_path="model")


def main():
    print("Configurando MLflow...")
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    print("Cargando dataset...")
    df = load_data(DATA_PATH)

    print("\nColumnas del dataset:")
    print(df.columns.tolist())

    validate_target(df, TARGET_COLUMN)

    print("\nDistribución del target:")
    print(df[TARGET_COLUMN].value_counts())

    X = df.drop(columns=[TARGET_COLUMN])
    y = prepare_target(df[TARGET_COLUMN])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    preprocessor = build_preprocessor(X_train)

    models = {
        "logistic_regression": {
            "model": LogisticRegression(
                max_iter=1000,
                random_state=RANDOM_STATE
            ),
            "params": {
                "max_iter": 1000,
                "random_state": RANDOM_STATE,
            },
        },
        "random_forest": {
            "model": RandomForestClassifier(
                n_estimators=300,
                max_depth=10,
                min_samples_split=10,
                min_samples_leaf=4,
                random_state=RANDOM_STATE
            ),
            "params": {
                "n_estimators": 300,
                "max_depth": 10,
                "min_samples_split": 10,
                "min_samples_leaf": 4,
                "random_state": RANDOM_STATE,
            },
        },
    }

    results = {}
    trained_pipelines = {}

    print("\nEntrenando modelos...\n")

    for model_name, model_info in models.items():
        model = model_info["model"]
        params = model_info["params"]

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )

        pipeline.fit(X_train, y_train)
        metrics = evaluate_model(pipeline, X_test, y_test)

        results[model_name] = metrics
        trained_pipelines[model_name] = pipeline

        log_model_to_mlflow(
            model_name=model_name,
            model=pipeline,
            metrics=metrics,
            params=params,
        )

        print(f"Modelo: {model_name}")
        print(f"  accuracy:  {metrics['accuracy']}")
        print(f"  precision: {metrics['precision']}")
        print(f"  recall:    {metrics['recall']}")
        print(f"  f1_score:  {metrics['f1_score']}")
        print(f"  roc_auc:   {metrics['roc_auc']}")
        print(f"  confusion_matrix: {metrics['confusion_matrix']}")
        print()

    best_model_name = max(results, key=lambda name: results[name]["roc_auc"])
    best_model = trained_pipelines[best_model_name]

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)

    serializable_results = {}
    for model_name, metrics in results.items():
        serializable_results[model_name] = {
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1_score": metrics["f1_score"],
            "roc_auc": metrics["roc_auc"],
            "confusion_matrix": metrics["confusion_matrix"],
            "classification_report": metrics["classification_report"],
        }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_model": best_model_name,
                "results": serializable_results,
            },
            f,
            indent=4,
            ensure_ascii=False,
        )

    print("Entrenamiento finalizado.")
    print(f"Mejor modelo: {best_model_name}")
    print(f"Modelo guardado en: {MODEL_PATH}")
    print(f"Métricas guardadas en: {METRICS_PATH}")
    print("Experimentos registrados en MLflow.")


if __name__ == "__main__":
    main()
