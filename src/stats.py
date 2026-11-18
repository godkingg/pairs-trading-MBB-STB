"""Suy luận thống kê: bootstrap theo MÃ (lớp 1), stationary bootstrap + kiểm định Sharpe (lớp 2)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

from . import config as C
from .pnl import sharpe


# ------------------------------------------------------------ lớp 1: theo mã
def _pair_index(pairs: pd.Index):
    syms = sorted({s for p in pairs for s in p.split("-")})
    pos = {s: i for i, s in enumerate(syms)}
    a = np.array([pos[p.split("-")[0]] for p in pairs])
    b = np.array([pos[p.split("-")[1]] for p in pairs])
    return len(syms), a, b


def ticker_bootstrap(per_pair: pd.Series, stat=np.nanmedian, B: int = C.N_BOOT, alpha: float = 0.05,
                     seed: int = C.SEED) -> dict:
    """Bootstrap theo mã: bốc T mã có hoàn lại, giữ các cặp mà cả hai mã đều được bốc (không nhân trọng số).
    Các cặp chung mã không độc lập, nên CI này trung thực hơn bootstrap theo cặp."""
    T, a, b = _pair_index(per_pair.index)
    v = per_pair.to_numpy(float)
    rng, draws = np.random.default_rng(seed), []
    for _ in range(B):
        inU = np.zeros(T, bool)
        inU[rng.integers(0, T, T)] = True
        m = inU[a] & inU[b] & np.isfinite(v)
        if m.any():
            draws.append(stat(v[m]))
    d = np.asarray(draws)
    return {"point": float(stat(v[np.isfinite(v)])), "lo": float(np.quantile(d, alpha / 2)),
            "hi": float(np.quantile(d, 1 - alpha / 2)), "n_pairs": int(np.isfinite(v).sum()), "draws": d}


def sign_prob(per_pair: pd.Series, stat=np.nanmedian, B: int = C.N_BOOT, seed: int = C.SEED) -> float:
    """P(thống kê bootstrap > 0)."""
    return float((ticker_bootstrap(per_pair, stat, B, seed=seed)["draws"] > 0).mean())


# ------------------------------------------------- lớp 2: chuỗi thời gian
def stationary_indices(n: int, B: int, mean_block: int, rng) -> np.ndarray:
    """Chỉ số Politis–Romano: mỗi bước, xác suất 1/mean_block bắt đầu khối mới."""
    idx = np.empty((B, n), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, B)
    for t in range(1, n):
        new = rng.random(B) < 1.0 / mean_block
        idx[:, t] = np.where(new, rng.integers(0, n, B), (idx[:, t - 1] + 1) % n)
    return idx


def sharpe_diff_bootstrap(r1, r2, B: int = C.N_BOOT, mean_block: int = C.BOOT_BLOCK, alpha: float = 0.05,
                          seed: int = C.SEED) -> dict:
    """CI của Sharpe(r1) − Sharpe(r2) (năm hoá) bằng stationary bootstrap, cùng chỉ số cho hai chuỗi."""
    r1, r2 = np.asarray(r1, float), np.asarray(r2, float)
    idx = stationary_indices(len(r1), B, mean_block, np.random.default_rng(seed))
    d = np.array([sharpe(r1[i]) - sharpe(r2[i]) for i in idx])
    return {"point": sharpe(r1) - sharpe(r2), "lo": float(np.quantile(d, alpha / 2)),
            "hi": float(np.quantile(d, 1 - alpha / 2)), "draws": d}


def lw_sharpe_test(r1, r2) -> dict:
    """Kiểm định SR1 = SR2 theo phương pháp delta + HAC (Bartlett) của Ledoit & Wolf (2008, mục 3).
    Lưu ý: đây là xấp xỉ tiệm cận, KHÔNG phải studentized bootstrap trong bài gốc. Sharpe theo ngày."""
    r1, r2 = np.asarray(r1, float), np.asarray(r2, float)
    T = len(r1)
    V = np.column_stack([r1, r2, r1 ** 2, r2 ** 2])
    mu = V.mean(0)
    U = V - mu
    L = int(4 * (T / 100) ** (2 / 9))
    Psi = U.T @ U / T
    for j in range(1, L + 1):
        G = U[j:].T @ U[:-j] / T
        Psi += (1 - j / (L + 1)) * (G + G.T)
    v1, v2 = mu[2] - mu[0] ** 2, mu[3] - mu[1] ** 2
    grad = np.array([mu[2] / v1 ** 1.5, -mu[3] / v2 ** 1.5, -mu[0] / (2 * v1 ** 1.5), mu[1] / (2 * v2 ** 1.5)])
    var = float(grad @ Psi @ grad / T)
    se = float(np.sqrt(var)) if var > 1e-18 else 0.0
    diff = mu[0] / np.sqrt(v1) - mu[1] / np.sqrt(v2)
    if se == 0.0:  # hai chuỗi trùng nhau: không có khác biệt để kiểm định
        return {"diff_daily": float(diff), "diff_annual": float(diff * np.sqrt(252)), "se": 0.0, "z": 0.0, "p": 1.0}
    z = diff / se
    return {"diff_daily": float(diff), "diff_annual": float(diff * np.sqrt(252)), "se": se, "z": float(z),
            "p": float(2 * (1 - sps.norm.cdf(abs(z))))}


def bonferroni_p(p: float, m: int = C.N_MAIN_COMPARISONS) -> float:
    return min(1.0, p * m)


def ticker_bootstrap_frame(df: pd.DataFrame, stat, B: int = C.N_BOOT, alpha: float = 0.05, seed: int = C.SEED,
                           min_pairs: int = 5) -> dict:
    """Như `ticker_bootstrap` nhưng cho thống kê dùng nhiều cột (vd tương quan Spearman giữa hai cột).
    `df` có index là tên cặp 'A-B'; `stat(df_con) -> float`."""
    T, a, b = _pair_index(df.index)
    rng, draws = np.random.default_rng(seed), []
    for _ in range(B):
        inU = np.zeros(T, bool)
        inU[rng.integers(0, T, T)] = True
        m = inU[a] & inU[b]
        if m.sum() >= min_pairs:
            v = stat(df[m])
            if np.isfinite(v):
                draws.append(v)
    d = np.asarray(draws)
    return {"point": float(stat(df)), "lo": float(np.quantile(d, alpha / 2)), "hi": float(np.quantile(d, 1 - alpha / 2)),
            "n_pairs": len(df), "n_draws": len(d)}
