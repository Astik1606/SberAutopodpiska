from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
from typing import Optional

app = FastAPI(title="SberAutopodpiska Prediction API")

model = joblib.load('sber_model.pkl')

feature_columns = [
    'utm_source', 'utm_medium', 'utm_campaign', 'utm_adcontent', 'utm_keyword',
    'device_category', 'device_os', 'device_brand', 'device_model',
    'device_screen_resolution', 'device_browser', 'geo_country', 'geo_city',
    'visit_number', 'visit_hour', 'visit_dayofweek', 'visit_month', 'is_weekend'
]

class VisitFeatures(BaseModel):
    utm_source: Optional[str] = 'missing'
    utm_medium: Optional[str] = 'missing'
    utm_campaign: Optional[str] = 'missing'
    utm_adcontent: Optional[str] = 'missing'
    utm_keyword: Optional[str] = 'missing'
    device_category: Optional[str] = 'missing'
    device_os: Optional[str] = 'missing'
    device_brand: Optional[str] = 'missing'
    device_model: Optional[str] = 'missing'
    device_screen_resolution: Optional[str] = 'missing'
    device_browser: Optional[str] = 'missing'
    geo_country: Optional[str] = 'missing'
    geo_city: Optional[str] = 'missing'
    visit_number: Optional[int] = 1
    visit_hour: Optional[int] = 12
    visit_dayofweek: Optional[int] = 0
    visit_month: Optional[int] = 1
    is_weekend: Optional[int] = 0

    class Config:
        schema_extra = {
            "example": {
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
                "is_weekend": 0
            }
        }

@app.get("/")
def root():
    return {"message": "SberAutopodpiska prediction API. Use /predict endpoint with POST."}

@app.post("/predict")
def predict(features: VisitFeatures):
    try:
        input_dict = features.dict()
        df = pd.DataFrame([input_dict], columns=feature_columns)
        proba = model.predict_proba(df)[0, 1]
        proba = float(proba)  
        pred = int(proba >= 0.5)
        return {
            "prediction": pred,
            "probability": round(proba, 4),
            "class": "target" if pred == 1 else "non_target"
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)