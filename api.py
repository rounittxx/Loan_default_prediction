"""FastAPI entry point. Run with: `uvicorn api:app --host 0.0.0.0 --port 8000`."""
from __future__ import annotations

from api_server import create_app

app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
