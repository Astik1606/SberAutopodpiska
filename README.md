# Website Conversion Prediction API

Machine learning project for predicting a target action during a SberAutopodpiska website visit. It includes exploratory analysis, model comparison, a serialized scikit-learn pipeline with XGBoost, and a FastAPI inference service.

## Results

The dataset contains 1,860,042 sessions. A target action occurred in 50,314 sessions (2.70%), so class imbalance was included in model training.

Models were compared on a stratified 80/20 hold-out split:

| Model | Test ROC-AUC |
|---|---:|
| Logistic regression | 0.6062 |
| Random forest | 0.6266 |
| XGBoost | **0.7123** |

The selected XGBoost pipeline was then refitted on all available data and saved as `sber_model.pkl`. These values come from the executed cells in `final.ipynb`; the previous README value of 0.67 was outdated.

## Pipeline

- Build the target from eight defined target events in `ga_hits.pkl`.
- Engineer visit features from date and time fields.
- Impute numeric values and apply scaling.
- Impute categorical values and apply ordinal encoding with explicit handling of unseen categories.
- Compare three classifiers using ROC-AUC.
- Serve the selected pipeline through a typed FastAPI endpoint.

The service accepts 18 features: 13 categorical attributes and five visit-related numeric attributes.

## Run locally

Python 3.12 is recommended. The scikit-learn version is pinned because the serialized model was created with scikit-learn 1.8.0.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app:app --reload
```

Open `http://127.0.0.1:8000/docs` for interactive Swagger documentation.

### Example request

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "utm_source": "yandex",
    "utm_medium": "cpc",
    "utm_campaign": "campaign_1",
    "device_category": "desktop",
    "device_os": "Windows",
    "device_browser": "Chrome",
    "geo_country": "Russia",
    "geo_city": "Moscow",
    "visit_number": 2,
    "visit_hour": 14,
    "visit_dayofweek": 2,
    "visit_month": 5,
    "is_weekend": 0
  }'
```

Omitted categorical fields default to `"missing"`.

Example response:

```json
{
  "prediction": 0,
  "probability": 0.0123,
  "class": "non_target"
}
```

The probability value above is illustrative, not a fixed model output.

## Run with Docker

```bash
docker build -t sber-conversion-api .
docker run --rm -p 8000:8000 sber-conversion-api
```

The image installs only the inference dependencies; Jupyter and plotting libraries are kept in a separate requirements file.

## API endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Service information |
| GET | `/health` | Health check |
| POST | `/predict` | Target-action prediction |
| GET | `/docs` | Swagger UI |

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

Tests cover service endpoints, a real inference request using the saved model, and request validation.

## Repository structure

```text
final.ipynb                   EDA, feature engineering, training, and evaluation
app.py                        FastAPI inference service
sber_model.pkl                Serialized preprocessing and XGBoost pipeline
requirements.txt             Runtime dependencies
requirements-notebook.txt    Training and analysis dependencies
requirements-dev.txt         Test dependencies
tests/test_api.py            API integration and validation tests
Dockerfile                   Containerized inference service
```

## Reproduce training

The source data is not stored in this repository. Place `ga_sessions.pkl` and `ga_hits.pkl` in the repository root, install the notebook dependencies, and run `final.ipynb` sequentially.

```bash
pip install -r requirements-notebook.txt
jupyter notebook final.ipynb
```

Only load pickled model artifacts from trusted sources.

## Limitations and next steps

- The current hold-out split is random and stratified. An out-of-time evaluation would better estimate performance on future traffic.
- The 0.5 classification threshold is not calibrated to business costs. Threshold selection should use precision, recall, and the expected value of each decision.
- Ordinal encoding is simple and reproducible, but target-aware or native categorical boosting approaches may perform better.
- Model and data drift monitoring are not yet implemented.
- The next deployment step is a cloud-hosted demo with a public health endpoint and request monitoring.

## Tech stack

Python, pandas, scikit-learn, XGBoost, FastAPI, Pydantic, Joblib, Docker, pytest.
