"""Kiểm định đồng liên kết Engle–Granger cho mọi cặp + hiệu chỉnh đa kiểm định.

Backend: statsmodels.coint (p-value MacKinnon) nếu có; nếu không, dùng phương án DỰ PHÒNG
(mô phỏng phân phối null, lag cố định = 1) chỉ để chạy thử. `BACKEND` ghi rõ backend đang dùng —
kết quả CHÍNH THỨC phải chạy với statsmodels.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from . import config as C

try:
    from statsmodels.tsa.stattools import coint as _sm_coint
    BACKEND = "statsmodels"
except ImportError:  # sandbox
    _sm_coint = None
    BACKEND = "fallback-simulated-null"

_NULL: dict[int, np.ndarray] = {}


def _eg_tstat(y: np.ndarray, x: np.ndarray) -> float:
    """OLS y ~ 1 + x, rồi ADF (không hằng số, 1 trễ) trên phần dư; trả t-stat của hệ số u_{t-1}."""
    A = np.column_stack([np.ones_like(x), x])
    u = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    du, ul, dl = np.diff(u)[1:], u[1:-1], np.diff(u)[:-1]
    Z = np.column_stack([ul, dl])
    coef = np.linalg.lstsq(Z, du, rcond=None)[0]
    res = du - Z @ coef
    s2 = res @ res / (len(du) - 2)
    cov = s2 * np.linalg.inv(Z.T @ Z)
    return float(coef[0] / np.sqrt(cov[0, 0]))


def _null_dist(n: int, reps: int = 5000) -> np.ndarray:
    key = int(round(n / 50) * 50)
    if key not in _NULL:
        rng = np.random.default_rng(C.SEED + key)
        _NULL[key] = np.sort([_eg_tstat(np.cumsum(rng.normal(size=key)), np.cumsum(rng.normal(size=key)))
                              for _ in range(reps)])
    return _NULL[key]


def engle_granger(y: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    """(t-stat, p-value). Kiểm định y theo x (thứ tự có ảnh hưởng nhẹ tới p-value)."""
    if _sm_coint is not None:
        t, p, _ = _sm_coint(y, x, trend="c", autolag="aic")
        return float(t), float(p)
    t = _eg_tstat(y, x)
    null = _null_dist(len(y))
    return t, float((np.searchsorted(null, t, side="right") + 1) / (len(null) + 1))


def bonferroni(p: np.ndarray) -> np.ndarray:
    return np.minimum(np.asarray(p) * len(p), 1.0)


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    m, prev = len(p), 1.0
    for rank, i in zip(range(m, 0, -1), order[::-1]):
        prev = min(prev, p[i] * m / rank)
        adj[i] = prev
    return adj


def screen_pairs(close: pd.DataFrame, n_is: int, min_obs: int = 250) -> pd.DataFrame:
    """Engle–Granger trên IS cho mọi cặp (Y = mã đứng trước theo thứ tự chữ cái). Chỉ dùng dữ liệu IS."""
    syms = sorted(close.columns)
    rows = []
    for a, b in combinations(syms, 2):
        d = close[[a, b]].iloc[:n_is].dropna()
        if len(d) < min_obs:
            continue
        t, p = engle_granger(d[a].to_numpy(float), d[b].to_numpy(float))
        rows.append({"pair": f"{a}-{b}", "sym_y": a, "sym_x": b, "n_obs": len(d), "t_stat": t, "p_value": p})
    df = pd.DataFrame(rows).sort_values(["p_value", "t_stat"]).reset_index(drop=True)
    df["p_bonf"], df["p_bh"] = bonferroni(df["p_value"]), benjamini_hochberg(df["p_value"])
    return df
