import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

from sentiment.predict import Predictor

MODEL_DIR = os.environ.get("MODEL_DIR", "models/distilbert-fpb")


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
    yield


app = FastAPI(title="Financial Sentiment Service", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(request: PredictRequest):
    return app.state.predictor.predict(request.text)