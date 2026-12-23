import logging
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "sber_model.pkl"

app = FastAPI(
    title="SberAutopodpiska Prediction API",
    description="Predicts the probability of a target action during a website visit.",
    version="1.0.0",
)
model = joblib.load(MODEL_PATH)

FEATURE_COLUMNS = [
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_adcontent",
    "utm_keyword",
    "device_category",
    "device_os",
    "device_brand",
    "device_model",
    "device_screen_resolution",
    "device_browser",
    "geo_country",
    "geo_city",
    "visit_number",
    "visit_hour",
    "visit_dayofweek",
    "visit_month",
    "is_weekend",
]

EXAMPLE_VISIT = {
    "utm_source": "yandex",
    "utm_medium": "cpc",
    "utm_campaign": "campaign_1",
    "utm_adcontent": "ad_text",
    "utm_keyword": "auto",
    "device_category": "desktop",
    "device_os": "Windows",
    "device_brand": "missing",
    "device_model": "missing",
    "device_screen_resolution": "1920x1080",
    "device_browser": "Chrome",
    "geo_country": "Russia",
    "geo_city": "Moscow",
    "visit_number": 2,
    "visit_hour": 14,
    "visit_dayofweek": 2,
    "visit_month": 5,
    "is_weekend": 0,
}


class VisitFeatures(BaseModel):
    utm_source: Optional[str] = "missing"
    utm_medium: Optional[str] = "missing"
    utm_campaign: Optional[str] = "missing"
    utm_adcontent: Optional[str] = "missing"
    utm_keyword: Optional[str] = "missing"
    device_category: Optional[str] = "missing"
    device_os: Optional[str] = "missing"
    device_brand: Optional[str] = "missing"
    device_model: Optional[str] = "missing"
    device_screen_resolution: Optional[str] = "missing"
    device_browser: Optional[str] = "missing"
    geo_country: Optional[str] = "missing"
    geo_city: Optional[str] = "missing"
    visit_number: int = Field(default=1, ge=1)
    visit_hour: int = Field(default=12, ge=0, le=23)
    visit_dayofweek: int = Field(default=0, ge=0, le=6)
    visit_month: int = Field(default=1, ge=1, le=12)
    is_weekend: int = Field(default=0, ge=0, le=1)

    model_config = ConfigDict(json_schema_extra={"example": EXAMPLE_VISIT})


@app.get("/", tags=["service"])
def root():
    return {
        "message": "SberAutopodpiska prediction API",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", tags=["service"])
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", tags=["prediction"])
def predict(features: VisitFeatures):
    try:
        input_data = features.model_dump()
        frame = pd.DataFrame([input_data], columns=FEATURE_COLUMNS)
        probability = float(model.predict_proba(frame)[0, 1])
        prediction = int(probability >= 0.5)
        return {
            "prediction": prediction,
            "probability": round(probability, 4),
            "class": "target" if prediction else "non_target",
        }
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed") from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
