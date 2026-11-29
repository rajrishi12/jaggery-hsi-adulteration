"""
Step 4 - Classical ML models: SVM, Random Forest, XGBoost
  classification : sugar level (0 / 10 / 30 / 50 / 70 / 100 %)
  regression     : sugar % (continuous)
"""
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC, SVR

from config import RANDOM_STATE, SVM_MAX_TRAIN
from feature_extraction import pca_features

try:
    from xgboost import XGBClassifier, XGBRegressor
except ImportError:
    sys.exit("XGBoost is not installed. Install it with:\n"
             "    python -m pip install xgboost")

XGB_PARAMS = dict(n_estimators=300, max_depth=6, learning_rate=0.1,
                  subsample=0.8, colsample_bytree=0.5, tree_method="hist",
                  n_jobs=-1, random_state=RANDOM_STATE)


class XGBClf:
    """XGBoost classifier; maps sugar levels (0, 10, 30 ...) to 0..k-1."""
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.m = XGBClassifier(**XGB_PARAMS)
        self.m.fit(X, np.searchsorted(self.classes_, y))
        self.feature_importances_ = self.m.feature_importances_
        return self

    def predict(self, X):
        return self.classes_[self.m.predict(X).astype(int)]


class Capped:
    """Train on a random subset (keeps SVM/SVR fast)."""
    def __init__(self, m):
        self.m = m

    def fit(self, X, y):
        if len(X) > SVM_MAX_TRAIN:
            i = np.random.default_rng(RANDOM_STATE).choice(
                len(X), SVM_MAX_TRAIN, replace=False)
            X, y = X[i], y[i]
        self.m.fit(X, y)
        return self

    def predict(self, X):
        return self.m.predict(X)


def classifiers():
    return {
        "SVM": Capped(make_pipeline(pca_features(),
                                    SVC(C=10, gamma="scale",
                                        random_state=RANDOM_STATE))),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, n_jobs=-1, random_state=RANDOM_STATE),
        "XGBoost": XGBClf(),
    }


def regressors():
    return {
        "SVR": Capped(make_pipeline(pca_features(), SVR(C=10))),
        "RandomForest": RandomForestRegressor(
            n_estimators=300, n_jobs=-1, random_state=RANDOM_STATE),
        "XGBoost": XGBRegressor(**XGB_PARAMS),
    }
