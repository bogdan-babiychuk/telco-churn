"""Replay held-out requests over HTTP. Labels stay outside the API."""

import json
import sys

import httpx
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from .data import FEATURES, REPORTS, change_prices, split


def replay(url):
    _, _, test = split()
    test = change_prices(test)
    payloads = json.loads(test[["customerID", *FEATURES]].to_json(orient="records"))
    rows = []
    with httpx.Client(timeout=60, trust_env=False) as client:
        for payload in payloads:
            response = client.post(url + "/predict", json=payload)
            response.raise_for_status()
            rows.append(response.json())
    results = pd.DataFrame(rows)
    results["actual"] = test.Churn.to_numpy()
    results.to_csv(REPORTS / "predictions.csv", index=False)
    summary = []
    for group, frame in results.groupby("group"):
        y = frame.actual
        pred = frame.prediction
        summary.append(
            {
                "group": group,
                "version": frame.version.iloc[0],
                "n": len(frame),
                "positives": y.sum(),
                "f1": f1_score(y, pred),
                "precision": precision_score(y, pred),
                "recall": recall_score(y, pred),
                "auc": roc_auc_score(y, frame.risk),
            }
        )
    table = pd.DataFrame(summary)
    print(table)
    table.to_csv(REPORTS / "ab.csv", index=False)


if __name__ == "__main__":
    replay(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:18080")
