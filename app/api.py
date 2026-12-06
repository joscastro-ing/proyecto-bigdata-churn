"""API REST del modelo de riesgo de abandono (Telco).

Local:   uvicorn app.api:app --reload            (desde la raíz del repositorio)
Render:  uvicorn app.api:app --host 0.0.0.0 --port $PORT
Documentación interactiva en /docs.
"""
import sys
from pathlib import Path
from typing import List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from joblib import load
from pydantic import BaseModel, Field

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from churn_modelos import puntuar, validar_entrada  # noqa: E402

ART = load(sorted((RAIZ / "models").glob("modelo_churn_v*.joblib"))[-1])

app = FastAPI(
    title="API de riesgo de abandono — Telco",
    version=ART["version"],
    description=(
        "Estima la probabilidad de abandono de clientes con el modelo "
        f"{ART['nombre_modelo']} (umbral operativo {ART['umbral']:.3f}). "
        "Herramienta de apoyo para priorizar campañas de retención; "
        "no debe usarse para negar servicios ni tomar decisiones automáticas sin revisión humana."
    ),
)

EJEMPLO = {
    "customerID": "7590-VHVEG", "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes",
    "Dependents": "No", "tenure": 1, "PhoneService": "No", "MultipleLines": "No phone service",
    "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "Yes", "DeviceProtection": "No",
    "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month",
    "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check", "MonthlyCharges": 29.85,
    "TotalCharges": 29.85,
}


class Cliente(BaseModel):
    customerID: Optional[str] = None
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float

    model_config = {"json_schema_extra": {"examples": [EJEMPLO]}}


class Resultado(BaseModel):
    customerID: Optional[str] = None
    prob_abandono: float = Field(description="Probabilidad estimada de abandono (0–1)")
    clasificacion: str = Field(description="'Riesgo de abandono' si la probabilidad supera el umbral")
    prioridad: int = Field(description="1 = mayor riesgo dentro del lote enviado")


@app.get("/", include_in_schema=False)
def inicio():
    return RedirectResponse(url="/docs")


@app.get("/salud")
def salud():
    """Estado del servicio y versión del modelo."""
    return {"estado": "ok", "modelo": ART["nombre_modelo"], "version": ART["version"],
            "umbral": ART["umbral"], "metricas_test": ART["metricas_test"]}


@app.post("/puntuar", response_model=List[Resultado])
def puntuar_clientes(clientes: List[Cliente]):
    """Puntúa una lista de clientes y la devuelve ordenada de mayor a menor riesgo."""
    if not clientes:
        raise HTTPException(status_code=422, detail=["La lista de clientes está vacía."])
    if len(clientes) > 5000:
        raise HTTPException(status_code=413, detail=["Máximo 5 000 clientes por solicitud."])
    datos, errores, _ = validar_entrada(pd.DataFrame([c.model_dump() for c in clientes]))
    if errores:
        raise HTTPException(status_code=422, detail=errores)
    res = puntuar(ART, datos)
    cols = ["customerID", "prob_abandono", "clasificacion", "prioridad"]
    return res[[c for c in cols if c in res]].to_dict(orient="records")
