import json

from fastapi.testclient import TestClient

from churn.api import app
from churn.data import FEATURES, change_prices, split
from churn.flask_api import app as flask
from churn.monitor import drift
from churn.service import route


def test_separate_clients():
    sets = [set(frame.customerID) for frame in split()]
    assert len(set.union(*sets)) == sum(map(len, sets)) == 7043
    assert "gender" not in FEATURES and "Churn" not in FEATURES


def test_drift():
    history, batch, _ = split()
    assert drift(history, batch) < 0.15 < drift(history, change_prices(batch))


def test_routing():
    assert route("client", 0) == "A"
    assert route("client", 1) == "B"
    assert route("client", 0.5) == route("client", 0.5)


def test_api_parity():
    client = TestClient(app)
    assert client.post("/predict", json={}).status_code == 422
    _, _, test = split()
    for group in ["A", "B"]:
        row = next(
            row
            for row in json.loads(test[["customerID", *FEATURES]].to_json(orient="records"))
            if route(row["customerID"], 0.5) == group
        )
        fast = client.post("/predict", json=row).json()
        assert fast["group"] == group and 0 <= fast["risk"] <= 1
        assert fast == flask.test_client().post("/predict", json=row).get_json()
    assert "churn_f1" in client.get("/metrics").text
