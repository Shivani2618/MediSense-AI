"""Shared feature engineering transformer for MediSense AI ML pipelines."""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from ml.prepare_data import SYSTEM_SYMPTOM_GROUPS


class SymptomFeatureTransformer(BaseEstimator, TransformerMixin):
    """Transforms binary symptom indicators into binary + body-system engineered features."""

    def __init__(self, symptom_cols: List[str]):
        self.symptom_cols = symptom_cols

    def fit(self, X, y=None):
        self.feature_names_out_ = list(self.symptom_cols) + ["eng_symptom_count"]
        for group_name in SYSTEM_SYMPTOM_GROUPS:
            self.feature_names_out_.append(f"eng_count_{group_name}")
            self.feature_names_out_.append(f"eng_ratio_{group_name}")
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            df = X.reindex(columns=self.symptom_cols, fill_value=0).copy()
        else:
            arr = np.asarray(X, dtype=float)
            df = pd.DataFrame(arr, columns=self.symptom_cols)

        df = df.apply(pd.to_numeric, errors="coerce").fillna(0.0).clip(0.0, 1.0)
        total_active = df.sum(axis=1)
        denom = total_active.clip(lower=1.0)

        out = df.copy()
        out["eng_symptom_count"] = total_active
        for group_name, cols in SYSTEM_SYMPTOM_GROUPS.items():
            valid_cols = [c for c in cols if c in df.columns]
            grp_sum = df[valid_cols].sum(axis=1) if valid_cols else pd.Series(0.0, index=df.index)
            out[f"eng_count_{group_name}"] = grp_sum
            out[f"eng_ratio_{group_name}"] = grp_sum / denom

        return out.to_numpy(dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_out_, dtype=object)
