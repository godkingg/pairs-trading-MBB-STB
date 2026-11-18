"""Họ mô hình ML cố định (siêu tham số khai báo trước, không dò lưới trên OOS)."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C

ORDER = ["simple", "rf", "gb"]  # thứ tự đơn giản → phức tạp, dùng khi hoà
CLASSIFIERS = {
    "simple": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)),
    "rf": lambda: RandomForestClassifier(n_estimators=200, max_depth=4, min_samples_leaf=20,
                                         random_state=C.SEED, n_jobs=-1),
    "gb": lambda: GradientBoostingClassifier(n_estimators=100, max_depth=2, learning_rate=0.05,
                                             subsample=0.8, random_state=C.SEED),
}
REGRESSORS = {
    "simple": lambda: make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
    "rf": lambda: RandomForestRegressor(n_estimators=200, max_depth=4, min_samples_leaf=20,
                                        random_state=C.SEED, n_jobs=-1),
    "gb": lambda: GradientBoostingRegressor(n_estimators=100, max_depth=2, learning_rate=0.05,
                                            subsample=0.8, random_state=C.SEED),
}


def fit_predict_clf(name: str, Xtr, ytr, Xte) -> np.ndarray:
    ytr = np.asarray(ytr)
    if len(np.unique(ytr)) == 1:  # chỉ một lớp: dự đoán hằng
        return np.full(len(Xte), ytr[0])
    return CLASSIFIERS[name]().fit(Xtr, ytr).predict(Xte)


def fit_predict_reg(name: str, Xtr, ytr, Xte) -> np.ndarray:
    return REGRESSORS[name]().fit(Xtr, ytr).predict(Xte)
