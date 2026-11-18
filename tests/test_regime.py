import numpy as np
import pandas as pd
import pytest

from src import regime as RG
from src.pnl import sharpe


def idx(n, start="2021-01-04"):
    return pd.bdate_range(start, periods=n)


def test_se_iid_matches_textbook_value_for_162_sessions():
    assert RG.se_sharpe_iid(0.0, 162) == pytest.approx(np.sqrt(252 / 162))          # ≈ 1,247
    assert 1.24 < RG.se_sharpe_iid(0.0, 162) < 1.26
    assert RG.se_sharpe_iid(2.0, 162) > RG.se_sharpe_iid(0.0, 162)                  # Sharpe lớn thì sai số lớn hơn
    assert RG.se_sharpe_iid(0.5, 1419) < RG.se_sharpe_iid(0.5, 162)


def test_iid_se_agrees_with_simulation():
    rng = np.random.default_rng(0)
    s = [sharpe(rng.normal(0.0004, 0.01, 162)) for _ in range(4000)]
    assert np.std(s, ddof=1) == pytest.approx(RG.se_sharpe_iid(np.mean(s), 162), rel=0.06)


def test_rolling_sharpe_matches_direct_and_has_right_length():
    r = pd.Series(np.random.default_rng(1).normal(0.0005, 0.01, 400), index=idx(400))
    out = RG.rolling_sharpe(r, 162)
    assert len(out) == 400 - 162 + 1 and out.index[0] == r.index[161]
    for k in (0, 100, len(out) - 1):
        assert out.iloc[k] == pytest.approx(sharpe(r.iloc[k:k + 162].to_numpy()))


def test_rolling_sharpe_drops_flat_windows():
    r = pd.Series(np.r_[np.zeros(200), np.random.default_rng(2).normal(0, 0.01, 200)], index=idx(400))
    out = RG.rolling_sharpe(r, 162)
    assert out.index[0] > r.index[161]                                          # cửa sổ toàn 0 bị bỏ, không biến thành Sharpe = 0 giả


def test_block_sharpes_are_nonoverlapping_and_anchored_at_end():
    r = pd.Series(np.random.default_rng(3).normal(0, 0.01, 500), index=idx(500))
    b = RG.block_sharpes(r, 162)
    assert len(b) == 3 and b.index[-1] == r.index[-1]
    assert b.iloc[-1] == pytest.approx(sharpe(r.iloc[-162:].to_numpy())) and b.iloc[0] == pytest.approx(sharpe(r.iloc[500 - 3 * 162:500 - 2 * 162].to_numpy()))


def test_yearly_sharpe_groups_by_calendar_year():
    r = pd.Series(np.random.default_rng(4).normal(0.0003, 0.01, 600), index=idx(600, "2021-01-04"))
    y = RG.yearly_sharpe(r)
    assert list(y.index) == [2021, 2022, 2023] and y["n"].sum() == 600
    assert y.loc[2021, "sharpe"] == pytest.approx(sharpe(r[r.index.year == 2021].to_numpy()))
    assert y.loc[2022, "total_pct"] == pytest.approx(100 * r[r.index.year == 2022].sum())


def test_percentile_of_and_range():
    d = np.arange(1, 101, dtype=float)
    p = RG.percentile_of(d, 95.0)
    assert p["share_ge"] == pytest.approx(0.06) and p["share_le"] == pytest.approx(0.95) and p["within_range"]
    assert not RG.percentile_of(d, 101.0)["within_range"] and not RG.percentile_of(d, 0.0)["within_range"]
    assert RG.percentile_of(np.r_[d, np.nan], 50.0)["n"] == 100


def test_z_difference_symmetric_and_pvalue_sane():
    a = RG.z_difference(1.4, 162, -0.7, 1419)
    assert a["z"] == pytest.approx(a["diff"] / a["se"]) and 0 < a["p_two_sided"] < 1
    assert RG.z_difference(0.5, 162, 0.5, 162)["p_two_sided"] == pytest.approx(1.0)
    assert RG.z_difference(5.0, 1000, 0.0, 1000)["p_two_sided"] < 1e-6


def test_valid_start_and_split():
    n = 300
    d = pd.DataFrame({"net": np.r_[np.zeros(100), np.random.default_rng(5).normal(0, 0.01, 200)],
                      "z": np.r_[[np.nan] * 100, np.random.default_rng(6).normal(size=200)],
                      "is_oos": np.r_[[False] * 250, [True] * 50]}, index=idx(n))
    isn, oos = RG.split_is_oos(d)
    assert len(isn) == 150 and len(oos) == 50 and isn.index[0] == d.index[100] and oos.index[0] == d.index[250]
    assert RG.valid_start(pd.Series([np.nan, np.nan])) == 2


def test_count_trades_by_year():
    i = pd.DatetimeIndex(["2021-12-29", "2021-12-30", "2022-01-03", "2022-01-04", "2022-01-05", "2022-01-06"])
    pos = pd.Series([0, 1, 1, 0, -1, 0.0], index=i)
    t = RG.count_trades(pos)
    assert t.to_dict() == {2021: 1, 2022: 1}


def test_bootstrap_se_is_close_to_iid_for_iid_data():
    r = np.random.default_rng(7).normal(0.0004, 0.01, 162)
    assert RG.se_sharpe_bootstrap(r, B=400) == pytest.approx(RG.se_sharpe_iid(sharpe(r), 162), rel=0.25)
