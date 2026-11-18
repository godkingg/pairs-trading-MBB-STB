import numpy as np
import pandas as pd

from src import branches as B
from src import config as C
from src import estimators as E
from src import threshold as TH
from tests.helpers import synth_small


def test_pair_nets_reproduces_branch_at_standard_threshold():
    close, pairs, n_is = synth_small()
    res, _ = B.run_branch(close, pairs[:2], lambda y, x, n, p: E.ols_rolling(y, x))
    d = res[res["pair"] == "CTG-STB"].reset_index(drop=True)
    net, pos = TH.pair_nets(d, close, "CTG-STB", entries=(1.5, C.ENTRY_Z))
    assert np.allclose(net[C.ENTRY_Z].to_numpy(), d["net"].to_numpy(), atol=1e-12)
    assert (pos[1.5] != 0).sum() >= (pos[C.ENTRY_Z] != 0).sum()          # ngưỡng thấp hơn → vào lệnh nhiều hơn


def test_select_threshold_prefers_plateau_min_trades_and_standard():
    e = pd.Index(TH.ENTRY_GRID)
    sh = pd.Series(0.0, index=e)
    sh[1.0] = 3.0                                    # đỉnh nhọn, ít lệnh -> bị loại
    sh[2.0] = sh[2.25] = sh[1.75] = 1.0               # vùng phẳng quanh 2
    tr = pd.Series(30, index=e)
    tr[1.0] = 2
    k, sm, _ = TH.select_threshold(sh, tr, min_trades=15, standard=2.0)
    assert k == 2.0
    k0, _, note = TH.select_threshold(sh, pd.Series(1, index=e), min_trades=15, standard=2.0)
    assert k0 == 2.0 and "chuẩn" in note


def test_walk_forward_uses_only_past_years():
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2020-01-01", "2022-12-31")
    net = pd.DataFrame(rng.normal(0, 0.001, (len(idx), 3)), index=idx, columns=[1.0, 2.0, 3.0])
    net.loc[idx.year == 2020, 3.0] += 0.0008          # năm đầu: 3.0 tốt hơn
    net.loc[idx.year == 2021, 1.0] += 0.003           # năm 2021: 1.0 tốt hơn (chưa ai biết khi chọn cho 2021)
    pos = pd.DataFrame(1.0, index=idx, columns=[1.0, 2.0, 3.0])
    pos.iloc[::20] = 0.0                              # nhiều lần vào lệnh
    wf = TH.walk_forward(net, pos, np.ones(len(idx), bool), standard=2.0, min_trades=1)
    ks = wf.groupby(wf.index.year)["k"].first()
    assert ks[2021] == 3.0 and ks[2022] == 1.0 and 2020 not in ks.index   # 2021 dùng 2020; 2022 dùng 2020–2021


def test_reality_check_null_vs_planted_edge():
    rng = np.random.default_rng(0)
    T = 600
    null = pd.DataFrame(rng.normal(0, 0.01, (T, 6)), columns=[1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
    p_null = TH.reality_check(null, 2.0, B=200)["p"]
    planted = null.copy()
    planted[1.5] += 0.002
    r = TH.reality_check(planted, 2.0, B=200)
    assert p_null > 0.1 and r["p"] < 0.05 and r["best"] == 1.5


def test_is_interior_flags_boundary_optimum():
    e = pd.Index(TH.ENTRY_GRID)
    tr = pd.Series([100, 90, 80, 70, 60, 40, 20, 5, 2], index=e)      # đủ lệnh (≥15): 1.0 … 2.5 (7 ngưỡng đầu cho 2.75 là 5)
    assert TH.is_interior(2.0, tr) and not TH.is_interior(2.5, tr) and not TH.is_interior(1.0, tr)
    assert not TH.is_interior(2.0, pd.Series([100, 50] + [1] * 7, index=e))   # chưa đủ 3 ngưỡng để nói có cực trị nội tại
