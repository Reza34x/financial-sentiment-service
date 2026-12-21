import json
import os
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

from sentiment.drift import drift_report
from sentiment.predict import Predictor

MODEL_DIR = os.environ.get("MODEL_DIR", "models/distilbert-fpb")
RECENT_WINDOW = 1000  # number of recent predictions kept for the drift check


class PredictRequest(BaseModel):
    text: str = Field(min_length=1)

    @field_validator("text")
    @classmethod
    def not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("text must not be blank")
        return value


@asynccontextmanager
async def lifespan(app: FastAPI):
    # a missing model raises here, so the server refuses to start instead of failing per request
    app.state.predictor = Predictor(MODEL_DIR)
    app.state.baseline = json.loads((Path(MODEL_DIR) / "baseline.json").read_text())
    app.state.recent_labels = deque(maxlen=RECENT_WINDOW)
    yield


app = FastAPI(title="Financial Sentiment Service", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(request: PredictRequest):
    result = app.state.predictor.predict(request.text)
    app.state.recent_labels.append(result["label"])
    return result


@app.get("/drift")
def drift():
    return drift_report(app.state.baseline, list(app.state.recent_labels))