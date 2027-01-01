# Telco Customer Churn Prediction (End-to-End AI Deployment)

FastAPI backend + Streamlit frontend for a trained XGBoost churn model.

## Live URLs

- API: https://persevex-churn-api.onrender.com
- API docs: https://persevex-churn-api.onrender.com/docs
- UI: https://persevex-churn-ui.onrender.com

Free Render services sleep when idle. The first request can take about 30 seconds.

## Project structure

```
model/            # churn_model.pkl, preprocessor.pkl, metadata.json
app/main.py       # FastAPI API (GET /health, POST /predict)
frontend/app.py   # Streamlit UI
features.py       # Shared feature code for train and API
tests/test_api.py # API tests
train.py          # Retrain and save model + preprocessors
Dockerfile
requirements.txt
render.yaml
```

## Run locally

1. Create venv and install deps:

```bash
uv venv .venv --python 3.12
uv pip install -r requirements.txt
```

2. (Optional) Retrain the model:

```bash
.venv/Scripts/python train.py
```

3. Start the API:

```bash
.venv/Scripts/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Health check: `GET http://127.0.0.1:8000/health`

4. Start the frontend (new terminal):

```bash
set API_URL=http://localhost:8000
.venv/Scripts/streamlit run frontend/app.py
```

## API usage

`POST /predict` accepts JSON with customer fields. `tenure` must be an integer (Pydantic validates). Category fields must use the allowed values listed in `/docs`.

Example:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"gender":"Male","SeniorCitizen":0,"Partner":"Yes","Dependents":"No","tenure":12,"PhoneService":"Yes","MultipleLines":"No","InternetService":"Fiber optic","OnlineSecurity":"No","OnlineBackup":"Yes","DeviceProtection":"No","TechSupport":"No","StreamingTV":"Yes","StreamingMovies":"No","Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":70.35,"TotalCharges":844.2}'
```

Response:

```json
{"churn_prediction":1,"churn_label":"Yes","churn_probability":0.81,"risk_level":"High"}
```

## Tests

```bash
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

## Docker

```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```

## Deploy on Render

1. Push this repo to GitHub.
2. Create a Render account and connect GitHub.
3. New > Blueprint, select this repo (uses render.yaml).
4. Render builds the API (Docker) and the Streamlit UI.
5. Set `API_URL` on the UI service to the API public URL if needed.

## Demo video

Record a screen capture showing:
- Postman: GET /health (200) and POST /predict (request + response).
- Browser: Streamlit form predicting churn.
