from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
STATE = ROOT / "runtime"
STATE.mkdir(exist_ok=True)
FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "Contract",
    "InternetService",
    "TechSupport",
    "OnlineSecurity",
    "PaperlessBilling",
    "PaymentMethod",
]


def load():
    data = pd.read_csv(ROOT / "data/telco.csv")
    data["TotalCharges"] = pd.to_numeric(data.TotalCharges, errors="coerce")
    data["Churn"] = data.Churn.map({"Yes": 1, "No": 0})
    assert data.customerID.is_unique and data.Churn.notna().all()
    return data


def split():
    data = load()
    history, rest = train_test_split(data, test_size=0.4, stratify=data.Churn, random_state=42)
    batch, test = train_test_split(rest, test_size=0.5, stratify=rest.Churn, random_state=42)
    return history, batch, test


def change_prices(data, factor=1.30):
    changed = data.copy()
    changed["MonthlyCharges"] = (data.MonthlyCharges * factor).round(2)
    return changed
