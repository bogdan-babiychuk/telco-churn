"""Generate a confidence interval from the saved API responses."""

import numpy as np
import pandas as pd

from .data import REPORTS


def bootstrap_delta(results, repeats=3000):
    rng = np.random.default_rng(42)
    scores = {}
    for group, frame in results.groupby("group"):
        actual = frame.actual.to_numpy()
        predictions = frame.prediction.to_numpy()
        indices = rng.integers(len(frame), size=(repeats, len(frame)))
        y = actual[indices]
        p = predictions[indices]
        scores[group] = 2 * (y * p).sum(axis=1) / (y + p).sum(axis=1)
    return np.quantile(scores["B"] - scores["A"], [0.025, 0.975])


if __name__ == "__main__":
    print(bootstrap_delta(pd.read_csv(REPORTS / "predictions.csv")))
