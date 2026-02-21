# Deployment

Notes for getting the Streamlit app and FastAPI service running somewhere
other than your laptop.

## Streamlit Cloud

1. Push the repo to GitHub.
2. On [share.streamlit.io](https://share.streamlit.io), point a new app at
   `app.py`.
3. Add a `dataset_url` secret in **App settings → Secrets** so the app can
   fetch `application_train.csv` at runtime. Example:

   ```toml
   dataset_url = "https://www.dropbox.com/s/your-file/application_train.csv?dl=1"
   ```

   Dropbox direct-download links (`?dl=1`) are the smoothest. Google Drive
   works for files under 100MB; for larger files Drive shows a virus-scan
   interstitial — `core/data_loader.py` handles it but the flow is brittle.

4. The first cold start takes a minute while Streamlit installs the wheels in
   `requirements.txt`.

## FastAPI

```bash
uvicorn api:app --host 0.0.0.0 --port 8000 --workers 2
```

The service loads the newest `*.pkl` from `models/` on startup. To deploy a
new model, save it from the Streamlit **Model Registry** page (or via
`core.model_io.save_model_bundle`) and restart the worker.

A minimal `Dockerfile` is enough:

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
```

## Dataset gotchas

- **File size.** `application_train.csv` is ~166 MB. Don't commit it to git.
- **Sampling.** When the local file is large, `core/data_loader.py` reads it
  in 50k-row chunks and samples; this keeps the dashboard interactive on
  small machines.
- **TARGET column.** The cleaned frame must include `TARGET` for any of the
  modeling pages to work — i.e. use `application_train.csv`, not
  `application_test.csv`.
- **Demo mode.** If neither a local CSV nor a `dataset_url` is configured,
  toggle **Use Demo Mode** in the sidebar to score against synthetic data.

## Production checklist

- Pin a model version. The API serves whatever bundle has the newest mtime
  in `models/`. For real traffic, save with an explicit version string and
  pin it in your deploy.
- Enable HTTPS in front of FastAPI (nginx, Caddy, a managed PaaS — anything).
- Restrict CORS. The default is `allow_origins=["*"]` which is convenient for
  local dev but should be tightened for production.
- Bump `--workers` to match your CPU count if you're serving meaningful load.
