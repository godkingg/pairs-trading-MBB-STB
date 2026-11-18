import numpy as np
import pandas as pd

from src import branches as B
from src import config as C
from src import coint, data, stats
from src import estimators as E
from tests.helpers import synth_small


def _branch():
    close, pairs, n_is = synth_small()
    return B.run_branch(close, pairs[:2], lambda y, x, n, p: E.ols_rolling(y, x))[0]


def test_schema_valid_and_rejects_bad():
    """(c) Schema chuẩn của nhánh."""
    df = _branch()
    B.validate_schema(df)
    for bad in [df.drop(columns=["net"]), df.assign(is_oos=df["is_oos"].astype(int)),
                pd.concat([df, df.iloc[:1]]), df.assign(pos=2.0), df.assign(gross=np.nan)]:
        try:
            B.validate_schema(bad)
        except AssertionError:
            continue
        raise AssertionError("schema xấu mà vẫn qua")


def test_normalize_index_fixes_is_boundary():
    idx = pd.DatetimeIndex(["2025-12-30 07:00", "2025-12-31 07:00", "2026-01-02 07:00"])
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0]}, index=idx)
    assert data.n_in_sample(df.index) == 1  # lỗi cũ: 31/12 07:00 rơi vào OOS
    assert data.n_in_sample(data.normalize_index(df).index) == 2


def test_drop_tickers_with_nan_and_quality():
    df = data.make_synthetic()
    kept, tbl = data.drop_tickers_with_nan(df)
    assert set(df.columns) - set(kept.columns) == {"LPB", "HDB", "VCB"} and kept.shape[1] == 8
    assert kept.isna().sum().sum() == 0 and not tbl.loc[["LPB", "HDB", "VCB"], "keep"].any()
    jump = kept.copy()
    jump.iloc[500, 0] *= 0.5
    q = data.quality_checks(jump)
    assert q.iloc[0]["n_jumps"] >= 1 and q["n_nonpositive"].sum() == 0


def test_multiple_testing_and_bootstrap():
    p = np.array([0.001, 0.01, 0.2, 0.9])
    assert np.allclose(coint.bonferroni(p), [0.004, 0.04, 0.8, 1.0])
    bh = coint.benjamini_hochberg(p)
    assert (bh >= p).all() and (np.diff(bh[np.argsort(p)]) >= 0).all()
    pairs = pd.Index(["A-B", "A-C", "B-C", "A-D", "B-D", "C-D"])
    r = stats.ticker_bootstrap(pd.Series([1.0, 2, 3, 4, 5, 6], index=pairs), np.mean, B=200)
    assert r["lo"] <= r["point"] <= r["hi"] and r["n_pairs"] == 6


def test_stationary_bootstrap_and_lw():
    rng = np.random.default_rng(0)
    idx = stats.stationary_indices(100, 50, 10, rng)
    assert idx.shape == (50, 100) and idx.min() >= 0 and idx.max() < 100
    x = rng.normal(0.2, 1, 600)
    assert stats.lw_sharpe_test(x, x)["p"] > 0.99
    y = rng.normal(-0.2, 1, 600)
    r = stats.lw_sharpe_test(x, y)
    assert r["p"] < 0.01 and abs(r["se"] - np.sqrt(2 / 600)) < 0.02  # độc lập: se ≈ √(2/T)


def test_nan_report_classifies_gaps():
    df = pd.DataFrame({"A": [np.nan, np.nan, 1, 2, np.nan, np.nan, 3, 4, np.nan]},
                      index=pd.bdate_range("2024-01-01", periods=9))
    r = data.nan_report(df).loc["A"]
    assert (r["n_leading"], r["n_internal"], r["longest_internal_run"], r["n_trailing"]) == (2, 2, 2, 1)


def test_jump_table_7pct_vs_75pct_and_gaps():
    idx = pd.bdate_range("2024-01-01", periods=8)
    px = pd.DataFrame({"A": [100, 107.5, 107.5, 108, 108, 120, 120, 120.5],     # +7.5% (không vượt cờ), +11% (vượt)
                       "B": [100, 100, np.nan, np.nan, 130, 130, 130, 130]}, index=idx)
    jt = data.jump_table(px)
    a, b = jt[jt.symbol == "A"], jt[jt.symbol == "B"]
    assert len(a) == 2 and list(a["over_limit"]) == [False, True]            # đúng 7.5% chưa bị cờ; 11% bị cờ
    assert len(b) == 1 and b.iloc[0]["gap_sessions"] == 2                     # nhảy qua 2 phiên NaN
