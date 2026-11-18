"""Tái hiện CÁCH LÀM CŨ chỉ để chẩn đoán (bảng 2×2): trạng thái Kalman posterior (đã thấy y_t) và
P&L = vị thế × spread.diff() tính bằng đơn vị giá. KHÔNG dùng cho so sánh phương pháp."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .data import first_valid_row
from .estimators import kalman
from .pnl import positions_from_z, run_true_pnl, sharpe, zscore


def legacy_vs_causal(y: pd.Series, x: pd.Series, n_is: int, fee: float = C.FEE) -> pd.DataFrame:
    """Sharpe ròng IS: hàng = tín hiệu từ spread posterior (cũ) / prior (nhân quả);
    cột = P&L spread.diff() đơn vị giá (cũ) / P&L thật theo cổ phiếu từng chân (β hedge luôn là prior)."""
    raw = kalman(y, x, {"sy": 1.0, "sx": 1.0, "R": 1.0}, theta0=(0.0, 0.0), P0=(1.0, 1.0, 1.0))  # Kalman gốc v1
    lo = first_valid_row(y, x) + C.BURN_IN
    can = (raw["beta"].shift(-1) > 0).fillna(False).to_numpy()
    out = {}
    for name, (a, b) in {"posterior (cũ, đã thấy y_t)": (raw["post_alpha"], raw["post_beta"]),
                         "prior (nhân quả)": (raw["alpha"], raw["beta"])}.items():
        spread = y - a - b * x
        z = zscore(spread)
        z.iloc[:lo] = np.nan
        pos, _ = positions_from_z(z.to_numpy(), can)
        p = pd.Series(pos, index=y.index)
        dpos = p.diff().abs()
        dpos.iloc[0] = abs(p.iloc[0])
        gross_old = p.shift(1) * spread.diff()
        net_old = gross_old - fee * dpos * (y + b.abs() * x)
        true = run_true_pnl(y, x, pos, raw["beta"], fee)
        sl = slice(lo, n_is)
        out[name] = {"spread.diff, gộp": sharpe(gross_old.iloc[sl].fillna(0)),
                     "spread.diff, ròng": sharpe(net_old.iloc[sl].fillna(0)),
                     "P&L thật, gộp": sharpe(true["gross"].iloc[sl]), "P&L thật, ròng": sharpe(true["net"].iloc[sl])}
    return pd.DataFrame(out).T
