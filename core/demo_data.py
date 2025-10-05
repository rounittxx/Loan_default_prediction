"""
Synthetic data for when the real Kaggle CSV isn't available.

The shape mirrors application_train.csv so the rest of the app
doesn't need to know whether it's running on real or demo data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

_DEFAULT_RATE = 0.08

_CATEGORICAL_CHOICES = {
    "CODE_GENDER": ["M", "F"],
    "FLAG_OWN_CAR": ["Y", "N"],
    "FLAG_OWN_REALTY": ["Y", "N"],
    "NAME_CONTRACT_TYPE": ["Cash loans", "Revolving loans"],
    "NAME_EDUCATION_TYPE": [
        "Higher education",
        "Secondary / secondary special",
        "Incomplete higher",
        "Lower secondary",
    ],
    "NAME_FAMILY_STATUS": [
        "Married",
        "Single / not married",
        "Civil marriage",
        "Separated",
    ],
    "NAME_HOUSING_TYPE": ["House / apartment", "Rented apartment", "With parents"],
    "OCCUPATION_TYPE": ["Laborers", "Core staff", "Sales staff", "Managers"],
    "ORGANIZATION_TYPE": ["Business Entity Type 3", "Self-employed", "Other"],
}

def build_demo_frame(n_samples: int = 5000, random_state: int = 42) -> pd.DataFrame:
    """Generate a synthetic application_train-style frame.

    The numbers are drawn from log-normal / beta / poisson distributions
    that vaguely resemble the real columns. Good enough to demo the app,
    not good enough to draw real conclusions from.
    """
    rng = np.random.default_rng(random_state)
    n = n_samples

    data = {
        "SK_ID_CURR": np.arange(n),
        "TARGET": rng.choice([0, 1], size=n, p=[1 - _DEFAULT_RATE, _DEFAULT_RATE]),
        "AMT_INCOME_TOTAL": rng.lognormal(11, 0.5, n),
        "AMT_CREDIT": rng.lognormal(12, 0.5, n),
        "AMT_ANNUITY": rng.lognormal(9, 0.5, n),
        "AMT_GOODS_PRICE": rng.lognormal(11.5, 0.5, n),
        "CNT_CHILDREN": rng.poisson(0.5, n),
        "CNT_FAM_MEMBERS": rng.poisson(2, n),
        "EXT_SOURCE_1": rng.beta(2, 5, n),
        "EXT_SOURCE_2": rng.beta(2, 5, n),
        "EXT_SOURCE_3": rng.beta(2, 5, n),
        "DAYS_BIRTH": -rng.integers(8000, 20000, n),
        "DAYS_EMPLOYED": -rng.integers(0, 5000, n),
        "DAYS_REGISTRATION": -rng.integers(1000, 5000, n),
        "DAYS_ID_PUBLISH": -rng.integers(500, 3000, n),
    }
    for col, choices in _CATEGORICAL_CHOICES.items():
        data[col] = rng.choice(choices, n)

    return pd.DataFrame(data)
