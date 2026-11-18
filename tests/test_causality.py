import numpy as np
import pandas as pd

from src import branches as B
from src import cv, data, ml_beta, ml_kalman
from src import estimators as E
from tests.helpers import synth_small, toy_close


def _same(a, b, tol=1e-9):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    assert (np.isfinite(a) == np.isfinite(b)).all() and np.allclose(a[m], b[m], atol=tol)


def test_estimators_prior_ignore_future():
    """(b) Cắt dữ liệu tại T: (α, β) prior của các ngày ≤ T không đổi."""
    c = toy_close()
    y, x, T = c["CTG"], c["STB"], 400
    for space in ["level", "diff"]:
        sc = E.kalman_scales(y, x, 300, space)
        full, cut = E.kalman(y, x, sc, space=space), E.kalman(y.iloc[:T], x.iloc[:T], sc, space=space)
        _same(full["beta"].iloc[:T], cut["beta"])
        _same(full["alpha"].iloc[:T], cut["alpha"])
        fo, co = E.ols_rolling(y, x, space=space), E.ols_rolling(y.iloc[:T], x.iloc[:T], space=space)
        _same(fo["beta"].iloc[:T], co["beta"])
        _same(fo["alpha"].iloc[:T], co["alpha"])


def test_posterior_differs_from_prior():
    c = toy_close()
    k = E.kalman(c["CTG"], c["STB"], E.kalman_scales(c["CTG"], c["STB"], 300))
    assert not np.allclose(k["beta"].iloc[100:], k["post_beta"].iloc[100:])  # post đã thấy y_t


def test_signals_and_positions_ignore_future():
    c = toy_close()
    y, x, T = c["CTG"], c["STB"], 450
    sc = E.kalman_scales(y, x, 300)
    s_full = B.make_signals(y, x, E.kalman(y, x, sc)[["beta", "alpha"]])
    s_cut = B.make_signals(y.iloc[:T], x.iloc[:T], E.kalman(y.iloc[:T], x.iloc[:T], sc)[["beta", "alpha"]])
    _same(s_full[1].iloc[:T], s_cut[1])                    # z
    _same(s_full[2][: T - 2], s_cut[2][: T - 2])           # vị thế (trừ 2 ngày cuối: can_open cần β_{t+1})


def test_ml_features_and_walkforward_ignore_future():
    close, pairs, n_is = synth_small()
    cut = n_is + 100
    sub = close.iloc[:cut]
    for build, wf, key in [(ml_kalman.build_gain_dataset, lambda d: ml_kalman.walkforward_gain(d, "simple"), ml_kalman.FEATS),
                           (ml_beta.build_beta_dataset, lambda d: ml_beta.walkforward_beta(d, "simple"), ml_beta.FEATS)]:
        full, part = build(close, pairs, "level", n_is), build(sub, pairs, "level", n_is)
        f = full[(full["e"] <= cut) & (full["e"] - full["s"] == 20)].reset_index(drop=True)
        p = part[(part["e"] <= cut) & (part["e"] - part["s"] == 20)].reset_index(drop=True)
        assert len(f) == len(p) > 50
        for k in key:
            _same(f[k], p[k])
        cf, cp = wf(full), wf(part)
        grid = cv.block_grid(len(close))
        common = {k: v for k, v in cp.items() if grid[k[1]][1] <= cut - 25}
        assert common and all(np.isclose(cf[k], v) for k, v in common.items())


def test_purge_gap():
    for b in range(5, 30):
        assert max(cv.train_blocks_for(b), default=-1) <= b - 1 - cv.PURGE_BLOCKS
        assert cv.PURGE_BLOCKS * 20 >= 25
    ids = list(range(30))
    for tr, te in cv.purged_block_folds(ids, 5):
        assert min(abs(t - e) for t in tr for e in te) > cv.PURGE_BLOCKS


def test_ols_static_spaces():
    c = toy_close()
    y, x = c["CTG"], c["STB"]
    for sp in ["level", "diff"]:
        e = E.ols_static(y, x, 300, sp)
        assert e["beta"].nunique() == 1 and 0.2 < e["beta"].iloc[0] < 0.9


def test_forced_ml_branches_run_and_validate():
    """Đường ML thật (không phải quay về baseline) chạy được và cho file nhánh hợp lệ — cả hai không gian β."""
    close, pairs, n_is = synth_small()
    for space in ["level", "diff"]:
        dsk = ml_kalman.build_gain_dataset(close, pairs, space, n_is)
        ck = ml_kalman.walkforward_gain(dsk, "simple")
        rk, _ = B.run_branch(close, pairs, ml_kalman.make_estimator(ck, space))
        dsb = ml_beta.build_beta_dataset(close, pairs, space, n_is)
        cb = ml_beta.walkforward_beta(dsb, "rf")
        rb, _ = B.run_branch(close, pairs, ml_beta.make_estimator(cb, space))
        for r in (rk, rb):
            B.validate_schema(r)
        assert len(cb) > 0
        assert np.isfinite(dsk[ml_kalman.FEATS].to_numpy()).all() and np.abs(dsk["beta_dev"]).max() <= 1.0 + 1e-9
        v = dsb[dsb["valid"]]
        assert np.abs(v[["r20", "r120", "kal_dev", "space_dev"]].to_numpy()).max() <= 1.0 + 1e-9
