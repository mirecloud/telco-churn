import os
from typing import Literal

import fastapi
import joblib
import pandas as pd

from fastapi import Query
from pydantic import BaseModel, Field, ConfigDict

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor


# --- Validation du schéma ---

class Client(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customerID: str
    gender: str
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: str
    Dependents: str
    tenure: int = Field(ge=0)
    PhoneService: str
    MultipleLines: str

    InternetService: Literal["DSL", "Fiber optic", "No"]

    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str

    Contract: Literal["Month-to-month", "One year", "Two year"]

    PaperlessBilling: str

    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]

    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


# Literal protège le contrat de l'API en refusant
# les catégories non autorisées.
# handle_unknown="ignore" protège le pipeline ML
# contre les catégories inconnues lors de l'encodage.


# --- Initialisation de FastAPI ---

app = fastapi.FastAPI()


# --- OpenTelemetry ---

if (
    os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
    and os.getenv("OTEL_SDK_DISABLED", "false").lower() != "true"
):
    resource = Resource.create({
        "service.name": "telco-churn-api"
    })

    provider = TracerProvider(resource=resource)

    provider.add_span_processor(
        BatchSpanProcessor(OTLPSpanExporter())
    )

    trace.set_tracer_provider(provider)

    FastAPIInstrumentor.instrument_app(app)


# --- Chargement du modèle ---

MODEL_PATH = os.environ.get(
    "TELCO_MODEL",
    "artifacts/model.joblib",
)

model = joblib.load(MODEL_PATH)


# --- Endpoints ---

@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/score")
def score(data: Client):

    df = pd.DataFrame([data.model_dump()])

    probability = model.predict_proba(df)

    return {
        "customerID": data.customerID,
        "proba": float(probability[0, 1]),
    }


@app.post("/liste")
def score_batch(
    data: list[Client],
    k: int = Query(200, ge=1, le=200),
):

    if not data:
        return {
            "nombre_selectionnes": 0,
            "predictions": [],
        }

    df = pd.DataFrame([
        client.model_dump() for client in data
    ])

    df["probabilite_depart"] = model.predict_proba(df)[:, 1]

    selection = df.nlargest(k, "probabilite_depart")

    return {
        "nombre_selectionnes": len(selection),
        "predictions": selection[
            ["customerID", "probabilite_depart"]
        ].to_dict(orient="records"),
    }