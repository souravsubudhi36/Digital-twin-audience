"""Person feature matrix z_i for the statistical twins: trait scores + demographics.

Built only from non-holdout tables (`trait_scores`, `persons`). Missing trait values
(a few unanswered value items) are imputed with the column median. Standardization
is done inside each model using training persons only (`Standardizer`).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ORDINAL = ["age_band_code", "education_code", "income_band_code", "ideology_code", "household_size_code"]
NOMINAL = ["region", "sex", "race", "marital_status", "party", "employment", "religion", "citizen"]

# Curated subset for the hierarchical Bayesian model (S3): consumer-relevant traits and
# demographics. Keeps the trait->parameter regression small and interpretable.
S3_FEATURES = [
    "spendthrift", "green_values", "minimalism", "need_for_uniqueness", "maximization",
    "big5_extraversion", "big5_agreeableness", "big5_conscientiousness", "big5_neuroticism", "big5_openness",
    "need_for_cognition", "impatience", "present_bias", "risk_aversion_gains", "loss_aversion",
    "financial_literacy", "numeracy", "crt", "cognitive_total", "depression_bdi", "dieting",
    "value_1", "value_2",  # wealth, pleasure
    "age_band_code", "education_code", "income_band_code", "ideology_code", "household_size_code",
    "sex=Female", "employment=Retired", "employment=Full-time employment",
    "marital_status=Married", "race=White",
]


def build_person_features(processed_dir: Path) -> pd.DataFrame:
    traits = pd.read_parquet(processed_dir / "trait_scores.parquet").set_index("pid").sort_index()
    persons = pd.read_parquet(processed_dir / "persons.parquet").set_index("pid").sort_index()
    traits = traits.fillna(traits.median())
    ordinal = persons[ORDINAL].astype(float)
    # religious attendance: 1 = most often .. 6 = never -> reverse so higher = more often
    ordinal["religious_attendance"] = 7 - persons["religious_attendance_code"].astype(float)
    nominal = pd.get_dummies(persons[NOMINAL].astype(str), prefix_sep="=", dtype=float)
    nominal = nominal.loc[:, nominal.sum() >= 20]  # drop very rare categories
    feats = pd.concat([traits, ordinal, nominal], axis=1)
    assert feats.notna().all().all()
    return feats


class Standardizer:
    """Mean/SD from training persons only."""

    def fit(self, X: pd.DataFrame) -> "Standardizer":
        self.mean_ = X.mean()
        self.sd_ = X.std().replace(0, 1.0)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return (X - self.mean_) / self.sd_


def feature_matrix(feats: pd.DataFrame, pids, columns: list[str] | None = None) -> np.ndarray:
    X = feats.loc[np.asarray(pids)]
    return (X if columns is None else X[columns]).to_numpy(float)
