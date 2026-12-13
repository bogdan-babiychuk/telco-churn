import json
import os

import joblib
import pandas as pd
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report
from scipy.stats import ks_2samp
from sklearn.metrics import f1_score, precision_score, recall_score

from .data import FEATURES, REPORTS, STATE, change_prices, split


def drift(reference, current):
    return float(ks_2samp(reference.MonthlyCharges, current.MonthlyCharges).statistic)


def score(model, frame):
    y = frame.Churn
    pred = model.predict(frame[FEATURES])
    return {
        "n": len(frame),
        "f1": f1_score(y, pred),
        "precision": precision_score(y, pred),
        "recall": recall_score(y, pred),
        "positive_rate": pred.mean(),
    }


def monitor(factor):
    history, batch, _ = split()
    current = change_prices(batch, factor)
    report = Report(metrics=[DataDriftPreset(drift_share=0.1)])
    report.run(reference_data=history[FEATURES].copy(), current_data=current[FEATURES].copy())
    report.save_html(str(REPORTS / "drift.html"))
    result = report.as_dict()["metrics"][1]["result"]["drift_by_columns"]
    model = joblib.load(STATE / "A.joblib")
    rows = {"before": score(model, batch), "after": score(model, current)}
    for gender, group in current.groupby("gender"):
        rows[gender] = score(model, group)
    pd.DataFrame(rows).T.to_csv(REPORTS / "fairness.csv")
    summary = {
        "factor": factor,
        "ks": drift(history, current),
        "threshold": 0.15,
        "changed": [name for name, stats in result.items() if stats["drift_detected"]],
        "f1": rows["after"]["f1"],
    }
    (REPORTS / "monitor.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    monitor(float(os.getenv("PRICE_FACTOR", "1.30")))
