import hashlib
import json
import os
from datetime import UTC, datetime
from functools import lru_cache
from typing import Literal

import joblib
import pandas as pd
from prometheus_client import CollectorRegistry, Gauge, generate_latest
from pydantic import BaseModel, ConfigDict, Field

from .data import FEATURES, REPORTS, STATE


class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customerID: str = Field(min_length=1)
    tenure: int = Field(ge=0)
    MonthlyCharges: float = Field(ge=0, allow_inf_nan=False)
    TotalCharges: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    Contract: Literal["Month-to-month", "One year", "Two year"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal[
        "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
    ]


def route(customer_id, fraction):
    if not 0 <= fraction <= 1:
        raise ValueError("B_SHARE must be between 0 and 1")
    digest = hashlib.sha256(customer_id.encode()).hexdigest()
    return "B" if int(digest[:8], 16) / 2**32 < fraction else "A"


@lru_cache(maxsize=4)
def load_version(group, version):
    return joblib.load(STATE / f"{group}.joblib")


def predict(customer):
    group = route(customer.customerID, float(os.getenv("B_SHARE", "0.5")))
    version = json.loads((REPORTS / f"{group}.json").read_text())["version"]
    features = customer.model_dump(exclude={"customerID"})
    frame = pd.DataFrame([features], columns=FEATURES).astype({"TotalCharges": float})
    model = load_version(group, version)
    probability = float(model.predict_proba(frame)[0, 1])
    result = {
        "group": group,
        "version": version,
        "risk": probability,
        "prediction": int(probability >= 0.5),
    }
    with (STATE / "requests.jsonl").open("a") as log:
        event = dict(time=datetime.now(UTC).isoformat(), features=features, **result)
        log.write(json.dumps(event) + "\n")
    return result


def metrics():
    stats = json.loads((REPORTS / "monitor.json").read_text())
    registry = CollectorRegistry()
    Gauge("churn_f1", "F1 on labeled batch", registry=registry).set(stats["f1"])
    Gauge("churn_price_ks", "Monthly charge KS", registry=registry).set(stats["ks"])
    return generate_latest(registry)
