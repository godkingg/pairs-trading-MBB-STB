import numpy as np
import pandas as pd

from src import branches as B
from src import data, live
from src import estimators as E
from tests.helpers import synth_small

PAIR = "MBB-STB"


def _research(close, pairs, n_is, space="level"):
    est = {"0a": lambda y, x, n, p: E.ols_static(y, x, n, space),
           "0b": lambda y, x, n, p: E.ols_rolling(y, x, space=space),
           "1": lambda y, x, n, p: E.kalman(y, x, E.kalman_scales(y, x, n, space), space=space)[["beta", "alpha"]]}
    return {m: B.run_branch(close, pairs, fn)[0] for m, fn in est.items()}


def test_extend_adds_next_business_day():
    close, _, _ = synth_small()
    e = live.extend(close)
    assert len(e) == len(close) + 1 and e.iloc[-1].isna().all() and e.index[-1] > close.index[-1]
    assert e.index[-1].weekday() < 5


def test_live_matches_research_except_last_row():
    """Mọi phiên trừ phiên cuối: z, β, vị thế giống hệt pipeline nghiên cứu."""
    close, pairs, n_is = synth_small()
    res = live.compute(close, pairs, PAIR, "level", None)
    ref = _research(close, pairs, n_is)
    assert set(res) == {"0a", "0b", "1"}
    for m, d in res.items():
        old = ref[m][ref[m]["pair"] == PAIR].set_index("date")
        assert len(d) == len(old)
        np.testing.assert_allclose(d["z"].to_numpy(), old["z"].to_numpy(), atol=1e-9, equal_nan=True)
        np.testing.assert_allclose(d["beta"].to_numpy(), old["beta_hedge"].to_numpy(), atol=1e-9, equal_nan=True)
        assert (d["pos"].to_numpy()[:-1] == old["pos"].to_numpy()[:-1]).all()


def test_live_last_row_can_hold_position():
    """Pipeline gốc ép vị thế phiên cuối về 0 (β_{t+1} chưa có). Live phải giữ/mở được lệnh."""
    close, pairs, n_is = synth_small()
    y, x = close["MBB"], close["STB"]
    d0 = live.compute(close, pairs, PAIR, "level", None)["0b"]
    k = int(np.where(d0["pos"].to_numpy() != 0)[0][-1])        # một phiên đang giữ lệnh
    cut = close.iloc[: k + 1]
    d = live.compute(cut, pairs, PAIR, "level", None)["0b"]
    ref = _research(cut, pairs, data.n_in_sample(cut.index))["0b"]
    assert d["pos"].iloc[-1] == d0["pos"].iloc[k] != 0
    assert ref[ref["pair"] == PAIR]["pos"].iloc[-1] == 0          # xác nhận artifact của bản gốc
    assert np.isfinite(d["beta_next"].iloc[-1]) and y.notna().all() and x.notna().all()


def test_live_ignores_future():
    close, pairs, _ = synth_small()
    full = live.compute(close, pairs, PAIR, "level", None)
    cut = live.compute(close.iloc[:-30], pairs, PAIR, "level", None)
    for m in full:
        a, b = full[m].iloc[: len(cut[m]) - 1], cut[m].iloc[:-1]
        np.testing.assert_allclose(a["z"].to_numpy(), b["z"].to_numpy(), atol=1e-9, equal_nan=True)
        assert (a["pos"].to_numpy() == b["pos"].to_numpy()).all()


def test_live_ml_beta_runs_and_partial_block_predicted():
    close, pairs, _ = synth_small()
    res = live.compute(close, pairs, PAIR, "level", "simple")
    d = res["3"]
    assert set(res) == set(live.METHODS) and np.isfinite(d["beta"].iloc[-1]) and set(np.unique(d["pos"])) <= {-1.0, 0.0, 1.0}
    ds = live.live_dataset(close, pairs, "level", data.n_in_sample(close.index))
    last = ds[ds["e"] == len(close)]
    assert len(last) > 0 and last["valid"].any()


def test_events_transitions():
    dates = pd.bdate_range("2026-01-05", periods=7)
    pos = np.array([0, 0, 1, 1, 0, -1, 0.0])
    z = np.array([np.nan, 0.1, -2.3, -1.0, 0.0, 2.2, -0.1])
    ev = live.events(pos, z, dates)
    assert [e["type"] for e in ev] == ["LONG", "EXIT", "SHORT", "EXIT"]
    assert ev[0]["date"] == "2026-01-07" and abs(ev[0]["z"] + 2.3) < 1e-12


def test_legs_weights():
    lg = live.legs(20.0, 70.0, 0.1, 1, "MBB", "STB")
    assert [g["side"] for g in lg] == ["MUA", "BÁN"] and abs(sum(g["weight"] for g in lg) - 1) < 1e-12
    assert [g["side"] for g in live.legs(20.0, 70.0, 0.1, -1, "MBB", "STB")] == ["BÁN", "MUA"]
    assert live.legs(20.0, 70.0, 0.1, 0, "MBB", "STB") == [] and live.legs(20.0, 70.0, np.nan, 1, "MBB", "STB") == []


def test_integrity_detects_adjusted_history():
    close, _, _ = synth_small()
    assert live.integrity(close, close.copy())["ok"]
    adj = close.copy()
    adj.iloc[:100, 0] *= 0.97
    r = live.integrity(close, adj)
    assert not r["ok"] and r["max_rel_diff"] > 0.02
    assert not live.integrity(close, close.drop(columns=close.columns[0]))["ok"]
