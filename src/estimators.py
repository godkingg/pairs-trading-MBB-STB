"""Ước lượng (α, β) TRƯỚC KHI thấy giá ngày t (prior): mọi hàm trả DataFrame[beta, alpha]
trên toàn lịch chung; giá trị ở hàng t chỉ dùng dữ liệu ≤ t−1.

Quy ước: y = α + β·x (mức giá); spread_t = y_t − α_t − β_t·x_t.
`space='level'`: hồi quy mức giá. `space='diff'`: hồi quy Δy = β·Δx (không hằng số),
α lấy từ trung bình trượt của (y − β·x).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


# -------------------------------------------------------------------- OLS
def alpha_from_rolling_mean(y: pd.Series, x: pd.Series, beta: pd.Series, window: int = C.OLS_WINDOW) -> pd.Series:
    """α_t = mean_{s∈[t−w, t−1]}(y_s − β_t·x_s) = ȳ − β_t·x̄ (vector hoá)."""
    return y.rolling(window).mean().shift(1) - beta * x.rolling(window).mean().shift(1)


def ols_static(y: pd.Series, x: pd.Series, n_is: int, space: str = "level") -> pd.DataFrame:
    """Fit MỘT lần trên toàn bộ IS (lạc quan trong IS vì fit trên chính IS; OOS là công bằng).
    `diff`: β = Σ ΔyΔx / Σ Δx² trên IS, α = trung bình (y − β·x) trên IS."""
    d = pd.concat([y.iloc[:n_is], x.iloc[:n_is]], axis=1).dropna()
    if space == "level":
        b, a = np.polyfit(d.iloc[:, 1], d.iloc[:, 0], 1)
    else:
        dy, dx = d.iloc[:, 0].diff().dropna(), d.iloc[:, 1].diff().dropna()
        b = float((dx * dy).sum() / (dx * dx).sum())
        a = float((d.iloc[:, 0] - b * d.iloc[:, 1]).mean())
    return pd.DataFrame({"beta": b, "alpha": a}, index=y.index)


def ols_rolling(y: pd.Series, x: pd.Series, window: int = C.OLS_WINDOW, space: str = "level") -> pd.DataFrame:
    if space == "level":
        beta = (y.rolling(window).cov(x) / x.rolling(window).var()).shift(1)
        alpha = y.rolling(window).mean().shift(1) - beta * x.rolling(window).mean().shift(1)
    elif space == "diff":
        dy, dx = y.diff(), x.diff()
        beta = ((dy * dx).rolling(window).sum() / (dx * dx).rolling(window).sum()).shift(1)
        alpha = alpha_from_rolling_mean(y, x, beta, window)
    else:
        raise ValueError(space)
    return pd.DataFrame({"beta": beta, "alpha": alpha})


# ----------------------------------------------------------------- Kalman
def kalman_scales(y: pd.Series, x: pd.Series, n_is: int, space: str = "level") -> dict:
    """Hằng số chuẩn hoá (chỉ từ IS): giá trung bình mỗi chân + R = phương sai phần dư OLS (đã chuẩn hoá).
    Chuẩn hoá làm Q, R có cùng ý nghĩa với mọi cặp bất kể mức giá (VCB ~70 vs MBB ~15)."""
    d = pd.concat([y.iloc[:n_is], x.iloc[:n_is]], axis=1).dropna()
    sy, sx = float(d.iloc[:, 0].mean()), float(d.iloc[:, 1].mean())
    yn, xn = d.iloc[:, 0] / sy, d.iloc[:, 1] / sx
    if space == "level":
        b, a = np.polyfit(xn, yn, 1)
        res = yn - (a + b * xn)
    else:
        dy, dx = yn.diff().dropna(), xn.diff().dropna()
        res = dy - (dx * dy).sum() / (dx * dx).sum() * dx
    return {"sy": sy, "sx": sx, "R": max(float(res.var()), 1e-12)}


def _kf_level(y, x, q, R, th0, P0):
    n = len(y)
    b, a = th0
    p00, p01, p11 = P0
    out = np.full((n, 6), np.nan)  # prior_b, prior_a, innov_std, post_b, post_a, K_b
    for t in range(n):
        if np.isnan(y[t]) or np.isnan(x[t]):
            continue
        p00, p11 = p00 + q[t], p11 + q[t]
        e = y[t] - (b * x[t] + a)
        h0, h1 = p00 * x[t] + p01, p01 * x[t] + p11
        S = x[t] * h0 + h1 + R
        k0, k1 = h0 / S, h1 / S
        out[t, 0], out[t, 1], out[t, 2] = b, a, e / np.sqrt(S)
        b, a = b + k0 * e, a + k1 * e
        p00, p01, p11 = p00 - k0 * h0, p01 - k0 * h1, p11 - k1 * h1
        out[t, 3], out[t, 4], out[t, 5] = b, a, k0
    return out


def _kf_diff(dy, dx, q, R, b, p):
    n = len(dy)
    out = np.full((n, 6), np.nan)
    for t in range(n):
        if np.isnan(dy[t]) or np.isnan(dx[t]):
            continue
        p += q[t]
        e = dy[t] - b * dx[t]
        S = dx[t] ** 2 * p + R
        k = p * dx[t] / S
        out[t, 0], out[t, 2] = b, e / np.sqrt(S)
        b += k * e
        p -= k * dx[t] * p
        out[t, 3], out[t, 5] = b, k
    return out


def kalman(y: pd.Series, x: pd.Series, scales: dict, delta: float = C.KALMAN_DELTA,
           qmult: np.ndarray | float = 1.0, space: str = "level",
           theta0=None, P0=None) -> pd.DataFrame:
    """Kalman với β (và α) là bước ngẫu nhiên. Q = δ/(1−δ)·qmult·I (qmult có thể đổi theo ngày).

    Trả về cả prior (beta, alpha — dùng để giao dịch, KHÔNG nhìn y_t) lẫn posterior
    (post_beta, post_alpha — chỉ dùng cho chẩn đoán/tái hiện cách làm cũ), innov_std, k_beta."""
    sy, sx, R = scales["sy"], scales["sx"], scales["R"]
    n = len(y)
    q = np.broadcast_to(np.asarray(qmult, float), (n,)) * delta / (1 - delta)
    yn, xn = (y / sy).to_numpy(float), (x / sx).to_numpy(float)
    ok = np.isfinite(yn) & np.isfinite(xn)
    s0 = int(np.argmax(ok)) if ok.any() else n
    conv_b, conv_a = sy / sx, sy
    if space == "level":
        th0 = (1.0, 0.0) if theta0 is None else theta0
        o = _kf_level(yn[s0:], xn[s0:], q[s0:], R, th0, (1.0, 0.0, 1.0) if P0 is None else P0)
    else:
        dyn, dxn = np.diff(yn[s0:], prepend=np.nan), np.diff(xn[s0:], prepend=np.nan)
        o = _kf_diff(dyn, dxn, q[s0:], R, 1.0 if theta0 is None else theta0, 1.0 if P0 is None else P0)
    full = np.full((n, 6), np.nan)
    full[s0:] = o
    df = pd.DataFrame(full, index=y.index, columns=["beta", "alpha", "innov_std", "post_beta", "post_alpha", "k_beta"])
    df["beta"], df["post_beta"] = df["beta"] * conv_b, df["post_beta"] * conv_b
    if space == "level":
        df["alpha"], df["post_alpha"] = df["alpha"] * conv_a, df["post_alpha"] * conv_a
    else:
        df["alpha"] = alpha_from_rolling_mean(y, x, df["beta"])
    return df
