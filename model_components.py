"""Reusable preprocessing components for the purchase prediction pipeline."""

import numpy as np


class IQRCapper:
    """Winsorize numeric columns using IQR bounds learned from training data."""

    def __init__(self, factor: float = 1.5):
        self.factor = factor

    def fit(self, X, y=None):
        values = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(values, 25, axis=0)
        q3 = np.nanpercentile(values, 75, axis=0)
        spread = q3 - q1
        self.lower_ = q1 - self.factor * spread
        self.upper_ = q3 + self.factor * spread
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)
