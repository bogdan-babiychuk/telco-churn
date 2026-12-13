from flask import Flask, Response, request
from pydantic import ValidationError

from .service import Customer, metrics, predict

app = Flask(__name__)


@app.post("/predict")
def score():
    try:
        customer = Customer.model_validate(request.get_json())
    except ValidationError as error:
        return {"error": str(error)}, 400
    return predict(customer)


@app.get("/metrics")
def monitoring():
    return Response(metrics(), mimetype="text/plain")
