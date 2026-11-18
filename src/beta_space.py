"""Notebook 02 / A0 — hai không gian β (mức giá vs thay đổi giá), chỉ trên IS."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .data import first_valid_row, pair_frame
from .estimators import ols_rolling
from .ml_kalman import _spearman, hedged_fwd_return
from .pnl import zscore
from .stats import ticker_bootstrap


def compare_spaces(close: pd.DataFrame, pairs: list[tuple[str, str]], n_is: int) -> pd.DataFrame:
    """Mỗi cặp × hai không gian (OLS trượt 60 phiên), các hàng IS sau burn-in:
    he = Σ(ΔY − β_t ΔX)² (β prior); ic = Spearman(−z, hedged return 5 phiên tới);
    turnover = mean|Δβ| / mean|β|; neg = tỉ lệ ngày β ≤ 0."""
    rows = []
    for a, b in pairs:
        f = pair_frame(close, a, b)
        y, x = f["y"], f["x"]
        lo = first_valid_row(y, x) + C.BURN_IN
        sl = slice(lo, n_is)
        r = {"pair": f"{a}-{b}"}
        for sp in ["level", "diff"]:
            est = ols_rolling(y, x, space=sp)
            beta = est["beta"]
            z = zscore(y - est["alpha"] - beta * x)
            z.iloc[:lo] = np.nan
            res = (y.diff() - beta * x.diff()).iloc[sl]
            r[f"he_{sp}"] = float((res ** 2).sum())
            r[f"ic_{sp}"] = _spearman(-z.iloc[sl].to_numpy(), hedged_fwd_return(y, x, beta).iloc[sl].to_numpy())
            bs = beta.iloc[sl]
            r[f"turn_{sp}"] = float(bs.diff().abs().mean() / bs.abs().mean())
            r[f"neg_{sp}"] = float((bs <= 0).mean())
        rows.append(r)
    df = pd.DataFrame(rows).set_index("pair")
    df["log_he_ratio"] = np.log(df["he_diff"] / df["he_level"])
    df["d_ic"] = df["ic_diff"] - df["ic_level"]
    return df


def decide_space(df: pd.DataFrame) -> dict:
    """Quy tắc khai báo trước: mặc định 'level'; chọn 'diff' CHỈ KHI diff thắng cả (1) hedge efficiency
    (log tỉ số < 0, CI trên < 0) và (2) IC (chênh > 0, CI dưới > 0), CI bootstrap theo mã."""
    he, ic = ticker_bootstrap(df["log_he_ratio"], np.nanmean), ticker_bootstrap(df["d_ic"], np.nanmean)
    win = he["hi"] < 0 and ic["lo"] > 0
    return {"space": "diff" if win else "level", "he": {k: he[k] for k in ["point", "lo", "hi"]},
            "ic": {k: ic[k] for k in ["point", "lo", "hi"]}, "diff_wins_hedge": bool(he["hi"] < 0),
            "diff_wins_signal": bool(ic["lo"] > 0)}
