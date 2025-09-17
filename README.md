# Loan Default Prediction

End-to-end loan default prediction on the Kaggle Home Credit dataset. Ships
with a Streamlit dashboard for exploration and model training, plus a FastAPI
service for programmatic scoring.

## What's in the box

- `app.py` — Streamlit entry point. Wires the views together; the heavy
  lifting lives in `core/`, `ml/`, `ui/`, and `views/`.
- `api.py` / `api_server/` — FastAPI service. `/predict` and `/predict/batch`
  back the same `ModelBundle` used by the Streamlit registry.
- `core/` — data loading, preprocessing, and model persistence.
- `ml/` — pure scikit-learn training pipeline. No Streamlit imports here, so
  it's safe to call from tests or notebooks.
- `views/` — one module per Streamlit page.
- `notebooks/exploration.py` — original Colab export, kept for reference.

## Quick start

```bash
pip install -r requirements.txt
streamlit run app.py
```

The dataset is too big to ship with the repo. You have three options:

1. Drop `application_train.csv` (from
   [Kaggle Home Credit](https://www.kaggle.com/c/home-credit-default-risk/data))
   in the project root.
2. Set a `dataset_url` in `.streamlit/secrets.toml` pointing at a public CSV
   (Dropbox direct links work best — Google Drive's >100MB virus-scan page is
   handled but flaky). See `DEPLOYMENT.md` for details.
3. Toggle **Use Demo Mode** in the sidebar to fall back on synthetic data.

## Running the API

```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```

Train a model in the Streamlit app first and save it from the **Model
Registry** page — the API picks up the newest pickle from `models/` on
startup.

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
        "amt_income_total": 200000,
        "amt_credit": 400000,
        "amt_annuity": 25000,
        "cnt_children": 0,
        "ext_source_2": 0.5,
        "ext_source_3": 0.5,
        "age": 35,
        "employ_years": 5
      }'
```

Open `http://localhost:8000/docs` for the interactive Swagger UI.

## Tests

```bash
pip install -r requirements.txt
pytest
```

## Project layout

```
.
├── app.py                  Streamlit entry point
├── api.py                  FastAPI entry point
├── api_server/             schemas, service, routes, app factory
├── core/                   data + preprocessing + model_io
├── ml/                     scoring + trainers + training_pipeline
├── ui/                     theme, sidebar, widgets, optional libs
├── views/                  one module per Streamlit page
├── utils/                  pre-existing helpers (kept as-is)
├── notebooks/              Colab export
├── tests/                  pytest suite
└── models/                 saved bundles (created at runtime)
```
