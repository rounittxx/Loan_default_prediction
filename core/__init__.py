"""Core package: data loading, preprocessing, model persistence."""

from core.data_loader import load_application_data
from core.demo_data import build_demo_frame
from core.preprocessing import clean_frame, encode_for_model
from core.model_data import split_features_target, scale_features
from core.model_io import save_model_bundle, load_latest_bundle, list_saved_models

__all__ = [
    "load_application_data",
    "build_demo_frame",
    "clean_frame",
    "encode_for_model",
    "split_features_target",
    "scale_features",
    "save_model_bundle",
    "load_latest_bundle",
    "list_saved_models",
]
