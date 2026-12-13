import json
import os
import sys

import joblib
import mlflow
import pandas as pd
from mlflow import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import FEATURES, REPORTS, STATE, change_prices, split

NAME = "telco-churn"


def tracking():
    mlflow.set_tracking_uri(f"sqlite:///{STATE}/mlflow.db")
    mlflow.set_experiment(NAME)


def register(model, version, score):
    with mlflow.start_run(run_name=version) as run:
        mlflow.log_metric("validation_f1", score)
        mlflow.log_params({"version": version, "features": len(FEATURES)})
        mlflow.sklearn.log_model(
            model,
            "pipeline",
            pip_requirements=[
                "pycaret==3.3.2",
                "scikit-learn==1.4.2",
                "joblib==1.3.2",
                "scipy==1.11.4",
            ],
        )
        uri = f"runs:/{run.info.run_id}/pipeline"
        registered = mlflow.register_model(uri, NAME)
        stage = "Production" if version == "A" else "Staging"
        MlflowClient().transition_model_version_stage(
            NAME, registered.version, stage, archive_existing_versions=True
        )
    joblib.dump(model, STATE / f"{version}.tmp")
    os.replace(STATE / f"{version}.tmp", STATE / f"{version}.joblib")
    (REPORTS / f"{version}.json").write_text(
        json.dumps(
            {
                "version": registered.version,
                "stage": stage,
                "validation_f1": score,
                "run_id": run.info.run_id,
            },
            indent=2,
        )
    )


def baseline(history):
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    prep = ColumnTransformer(
        [
            ("numeric", numeric, FEATURES[:3]),
            ("category", OneHotEncoder(handle_unknown="ignore"), FEATURES[3:]),
        ]
    )
    model = make_pipeline(prep, LogisticRegression(max_iter=500))
    from sklearn.model_selection import cross_val_score

    score = cross_val_score(model, history[FEATURES], history.Churn, cv=3, scoring="f1").mean()
    register(model.fit(history[FEATURES], history.Churn), "A", score)


def retrain(history, batch):
    from pycaret.classification import ClassificationExperiment

    data = pd.concat([history, batch], ignore_index=True)
    exp = ClassificationExperiment()
    exp.setup(
        data=data[FEATURES + ["Churn"]],
        target="Churn",
        session_id=42,
        fold=3,
        n_jobs=1,
        html=False,
        verbose=False,
        system_log=False,
        normalize=True,
    )
    models = exp.compare_models(
        include=["lr", "dt", "rf", "gbc"], sort="F1", n_select=4, verbose=False, errors="raise"
    )
    table = exp.pull()
    table.to_csv(REPORTS / "comparison.csv")
    for (_, row), model in zip(table.iterrows(), models):
        with mlflow.start_run(run_name=row["Model"]):
            mlflow.log_params(model.get_params(deep=False))
            mlflow.log_metrics(
                {
                    m: float(row[m])
                    for m in [
                        "F1",
                        "Recall",
                        "Precision" if "Precision" in table else "Prec.",
                        "Accuracy",
                        "AUC",
                    ]
                }
            )
    best = models[0]
    predicted = exp.predict_model(best, verbose=False)
    score = f1_score(exp.get_config("y_test"), predicted.prediction_label)
    if score < 0.45:
        raise ValueError(f"F1 {score:.3f} below the staging threshold")
    register(exp.finalize_model(best), "B", score)


if __name__ == "__main__":
    tracking()
    history, batch, _ = split()
    if sys.argv[1:] == ["baseline"]:
        baseline(history)
    elif sys.argv[1:] == ["retrain"]:
        retrain(history, change_prices(batch, float(os.getenv("PRICE_FACTOR", "1.30"))))
    else:
        raise SystemExit("Use baseline or retrain")
