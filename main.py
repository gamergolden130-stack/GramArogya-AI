"""
GramArogya AI - FastAPI Backend
Serves the offline triage engine (REST) and the single-page frontend.
Runs with zero API keys; no network dependency for core triage.
"""

from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import Dict, Optional, List

from .triage_engine import triage

app = FastAPI(title="GramArogya AI", version="0.1.0")

# Serve the frontend (single-page app)
STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def root():
    return FileResponse(str(STATIC_DIR / "index.html"))


class TriageRequest(BaseModel):
    complaint: str = Field(..., description="Free-text symptoms in any language")
    age: Optional[int] = Field(None, ge=0, description="Patient age in years")
    sex: Optional[str] = Field(None, description="'M', 'F', 'O'")
    vitals: Optional[Dict] = Field(None, description="Vitals like temp, spo2, hr")


class TriageResponse(BaseModel):
    tier: str
    score: int
    max_score: int
    headline: str
    reasoning: List[str]
    red_flags: List[str]
    recommended_actions: List[str]
    matched_symptoms: List[str]
    differential: List[str]
    referral_facility: Optional[str]
    call_emergency: bool
    engine: str
    disclaimer: str


@app.post("/triage", response_model=TriageResponse)
def run_triage(request: TriageRequest):
    try:
        result = triage(
            complaint=request.complaint,
            age=request.age,
            sex=request.sex,
            vitals=request.vitals,
        )
        return TriageResponse(**result.to_dict())
    except Exception as e:  # noqa: BLE001 - surface as 500 for the client
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
def health():
    return {"status": "OK", "service": "GramArogya AI triage engine"}


@app.get("/version")
def version():
    return {"version": "0.1.0", "engine": "offline-rules-v1"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
