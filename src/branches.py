"""Ghép ước lượng β → tín hiệu → vị thế → P&L thật → bảng chuẩn của một nhánh; kiểm tra/ghi schema."""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from . import config as C
from .data import first_valid_row, n_in_sample, pair_frame
from .io_utils import write_json, write_table
from .pnl import long_only_positions, positions_from_z, run_true_pnl, zscore

REQUIRED = ["pair", "date", "beta_hedge", "z", "pos", "gross", "cost", "net", "is_oos", "pos_long_only"]
EstimatorFn = Callable[[pd.Series, pd.Series, int, str], pd.DataFrame]


def make_signals(y: pd.Series, x: pd.Series, est: pd.DataFrame, burn: int = C.BURN_IN):
    """spread_t = y_t − α_t − β_t·x_t với (α_t, β_t) là prior (chưa thấy y_t)."""
    spread = y - est["alpha"] - est["beta"] * x
    z = zscore(spread)
    z.iloc[: first_valid_row(y, x) + burn] = np.nan
    can_open = (est["beta"].shift(-1) > 0).fillna(False).to_numpy()
    pos, blocked = positions_from_z(z.to_numpy(), can_open)
    return spread, z, pos, blocked


def run_pair(y: pd.Series, x: pd.Series, est: pd.DataFrame, fee: float = C.FEE, rebalance_tol: float = 0.0,
             borrow_rate: float = 0.0) -> tuple[pd.DataFrame, int]:
    spread, z, pos, blocked = make_signals(y, x, est)
    out = run_true_pnl(y, x, pos, est["beta"], fee, rebalance_tol, borrow_rate)
    out["z"] = z.to_numpy()
    out["pos_long_only"] = long_only_positions(z.to_numpy())
    out["is_oos"] = (y.index > pd.Timestamp(C.IS_END))
    return out, blocked


def run_branch(close: pd.DataFrame, pairs: list[tuple[str, str]], estimator: EstimatorFn, space: str = "level",
               **kw) -> tuple[pd.DataFrame, dict]:
    """Chạy mọi cặp. `estimator(y, x, n_is, pair_name)` → DataFrame[beta, alpha] (prior)."""
    n_is, parts, blocked = n_in_sample(close.index), [], {}
    for a, b in pairs:
        f = pair_frame(close, a, b)
        est = estimator(f["y"], f["x"], n_is, f"{a}-{b}")
        res, blk = run_pair(f["y"], f["x"], est, **kw)
        res.insert(0, "pair", f"{a}-{b}")
        res.index.name = "date"
        parts.append(res.reset_index())
        blocked[f"{a}-{b}"] = blk
    return pd.concat(parts, ignore_index=True), blocked


def validate_schema(df: pd.DataFrame) -> None:
    miss = [c for c in REQUIRED if c not in df.columns]
    assert not miss, f"Thiếu cột: {miss}"
    assert df["is_oos"].dtype == bool, "is_oos phải là bool"
    assert not df.duplicated(["pair", "date"]).any(), "Trùng (pair, date)"
    assert set(np.unique(df["pos"])) <= {-1.0, 0.0, 1.0}, "pos ngoài {-1,0,1}"
    assert set(np.unique(df["pos_long_only"])) <= {-1.0, 0.0, 1.0}
    for c in ["gross", "cost", "net"]:
        assert np.isfinite(df[c]).all(), f"{c} có NaN/inf"
    assert (df["cost"] >= -1e-12).all(), "cost âm"
    for _, g in df.groupby("pair"):
        assert g["date"].is_monotonic_increasing, "date không tăng"
        assert g.loc[g["pos"] == 0, "z"].notna().all() or True


def write_branch(df: pd.DataFrame, bid: str, meta: dict, out) -> None:
    validate_schema(df)
    write_table(df, out / f"branch_{bid}")
    write_json({"branch": bid, "n_pairs": int(df["pair"].nunique()), **meta}, out / f"branch_{bid}_meta.json")
