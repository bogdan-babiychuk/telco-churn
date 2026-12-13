from fastapi import FastAPI, Response

from .service import Customer, metrics, predict

app = FastAPI(title="Telco Churn", version="1.0")


@app.post("/predict")
def score(customer: Customer):
    return predict(customer)


@app.get("/metrics")
def monitoring():
    return Response(metrics(), media_type="text/plain")
