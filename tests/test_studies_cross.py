import numpy as np
import pandas as pd

from src import branches as B
from src import compare as CP
from src import coint, cross, data, ml_beta, ml_kalman, studies
from src import estimators as E
from src import stats
from tests.helpers import synth_small


def test_universes_disjoint_and_modes():
    studies.check_disjoint(list(studies.UNIVERSES))
    studies.check_disjoint(["synthetic", "synth_stable", "synth_drift"])
    assert studies.is_real("real_sec") and not studies.is_real("synth_drift")
    assert studies.universe("real")[0] == "ACB" and len(studies.universe("real_re")) == 10


def test_synthetic_study_is_clean_and_cointegrated():
    df = data.make_synthetic_for("synth_stable")
    assert df.isna().sum().sum() == 0 and df.shape[1] == 8
    s = studies.universe("synth_stable")
    t, p = coint.engle_granger(df[s[0]].to_numpy(), df[s[1]].to_numpy())  # cặp ghép 0-1 đồng liên kết
    assert p < 0.05


def test_ticker_bootstrap_frame():
    pairs = pd.Index([f"{a}-{b}" for i, a in enumerate("ABCDEF") for b in "ABCDEF"[i + 1:]])
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"x": rng.normal(size=len(pairs))}, index=pairs)
    d["y"] = d["x"] * 2 + rng.normal(0, .2, len(pairs))
    r = stats.ticker_bootstrap_frame(d, lambda t: t["x"].corr(t["y"], method="spearman"), B=200)
    assert r["point"] > 0.8 and r["lo"] <= r["point"] <= r["hi"]


def test_sharpe_mdd_tables():
    close, pairs, n_is = synth_small()
    dfs = {"0a": B.run_branch(close, pairs[:3], lambda y, x, n, p: E.ols_static(y, x, n))[0],
           "0b": B.run_branch(close, pairs[:3], lambda y, x, n, p: E.ols_rolling(y, x))[0]}
    dd = CP.metric_table(dfs, "max_dd")
    assert (dd.to_numpy() <= 1e-12).all() and dd.shape == (3, 2)
    mp = CP.main_pair_metrics(dfs, "CTG-STB")
    assert {"sharpe_net", "max_dd(%)", "calmar"} <= set(mp.columns) and (mp["max_dd(%)"] <= 1e-9).all()
    pdiff = CP.paired_diff(dd, [("0a", "0b")], B=50)
    assert pdiff.loc["0a − 0b", "n_pairs"] == 3


def test_moderators_and_feature_docs():
    close, pairs, n_is = synth_small()
    m = cross.pair_moderators(close, pairs[:2], n_is)
    assert (m["beta_cv"] >= 0).all() and np.isfinite(m.loc["CTG-STB", "half_life"]) and m.loc["CTG-STB", "half_life"] < 60
    assert set(ml_kalman.FEATURE_DOC) == set(ml_kalman.FEATS) and set(ml_beta.FEATURE_DOC) == set(ml_beta.FEATS)
