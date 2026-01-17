"""
Save/load trained models with a small JSON sidecar for metadata.

Keeping things on disk in plain pickle + json for now — it's simple
and works fine for the kind of models this app trains. If we ever
end up serving from a real registry (MLflow, S3, etc.) this is the
seam we'd swap.
"""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

MODEL_DIR = Path("models")

@dataclass
class ModelBundle:
    """Everything we need to reproduce a prediction at inference time."""

    model: Any
    scaler: Any = None
    imputer: Any = None
    feature_names: List[str] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)
    name: str = "model"
    version: str = "1.0.0"

def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def save_model_bundle(bundle: ModelBundle, directory: Path = MODEL_DIR) -> Path:
    """Pickle the model and write a metadata JSON next to it."""
    directory.mkdir(parents=True, exist_ok=True)
    stamp = _timestamp()
    base = directory / f"{bundle.name}_{stamp}"

    pkl_path = base.with_suffix(".pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump(
            {
                "model": bundle.model,
                "scaler": bundle.scaler,
                "imputer": bundle.imputer,
                "feature_names": bundle.feature_names,
            },
            f,
        )

    meta = {
        "name": bundle.name,
        "version": bundle.version,
        "created": datetime.now().isoformat(),
        "model_type": type(bundle.model).__name__,
        "feature_count": len(bundle.feature_names),
        **bundle.metrics,
    }
    meta_path = directory / f"{bundle.name}_{stamp}_metadata.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    return pkl_path

def list_saved_models(directory: Path = MODEL_DIR) -> List[Path]:
    """Newest first."""
    if not directory.exists():
        return []
    return sorted(directory.glob("*.pkl"), key=lambda p: p.stat().st_mtime, reverse=True)

def load_bundle(path: Path) -> ModelBundle:
    with open(path, "rb") as f:
        payload = pickle.load(f)
    meta = _read_metadata(path)
    return ModelBundle(
        model=payload.get("model"),
        scaler=payload.get("scaler"),
        imputer=payload.get("imputer"),
        feature_names=payload.get("feature_names", []),
        metrics={k: v for k, v in meta.items() if isinstance(v, (int, float))},
        name=meta.get("name", path.stem),
        version=meta.get("version", "unknown"),
    )

def load_latest_bundle(directory: Path = MODEL_DIR) -> Optional[ModelBundle]:
    models = list_saved_models(directory)
    return load_bundle(models[0]) if models else None

def _read_metadata(pkl_path: Path) -> Dict[str, Any]:
    meta_path = pkl_path.parent / f"{pkl_path.stem}_metadata.json"
    if not meta_path.exists():
        return {}
    try:
        with open(meta_path) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}
