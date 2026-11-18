"""Nhánh 2 — ML chọn mức 'gain' của Kalman (nhân Q ∈ {0.1, 1, 10}) theo từng khối 20 phiên.

Nhãn khối b của một cặp: mức nhân cho IC(−z, hedged return 5 phiên tới) cao nhất trong khối đó,
nếu hơn mức công thức (×1) ≥ IC_MARGIN; ngược lại giữ ×1. IC của mỗi mức tính từ một lần chạy Kalman
với mức nhân HẰNG cho cả lịch sử (xấp xỉ: trạng thái thật phụ thuộc đường đi các mức đã chọn).
Đặc trưng chỉ dùng dữ liệu ≤ s−1 (s = ngày đầu khối)."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.metrics import f1_score

from . import config as C
from . import cv, ml_models
from .data import first_valid_row, pair_frame
from .estimators import kalman, kalman_scales, ols_rolling
from .pnl import zscore
from .stats import ticker_bootstrap

FEATS = ["beta_dev", "innov_ac1", "vol_ratio", "abs_z", "corr20"]
FEATURE_DOC = {
    "beta_dev": "(β_Kalman − β_OLS60)/(|β_Kalman| + |β_OLS60|) ∈ [−1,1]: Kalman (gain ×1) đang lệch khỏi OLS trượt bao nhiêu",
    "innov_ac1": "tự tương quan lag-1 của innovation chuẩn hoá (20 phiên trước khối): Kalman có đang bám trễ/sai có cấu trúc không",
    "vol_ratio": "std20/std60 của Δspread (spread Kalman ×1): biến động ngắn hạn so với dài hạn",
    "abs_z": "|z| của spread Kalman (×1) ở phiên cuối ngay trước khối",
    "corr20": "tương quan 20 phiên giữa log-return của hai chân",
}
IC_COLS = [f"ic_{m:g}" for m in C.GAIN_GRID]


def hedged_fwd_return(y: pd.Series, x: pd.Series, beta: pd.Series, h: int = C.FWD) -> pd.Series:
    """Lợi suất đã phòng hộ h phiên tới, hedge bằng β_{t+1} (đã biết cuối ngày t), chuẩn hoá theo vốn gộp."""
    bn = beta.shift(-1)
    return ((y.shift(-h) - y) - bn * (x.shift(-h) - x)) / (y + bn.abs() * x)


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 10:
        return np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(sps.spearmanr(a[m], b[m])[0])


def _ac1(v: np.ndarray) -> float:
    v = v[np.isfinite(v)]
    return float(np.corrcoef(v[:-1], v[1:])[0, 1]) if len(v) > 5 and v.std() > 0 else np.nan


def build_gain_dataset(close: pd.DataFrame, pairs: list[tuple[str, str]], space: str, n_is: int) -> pd.DataFrame:
    """Một dòng / (cặp, khối): đặc trưng + IC của từng mức nhân + cờ in_is (cả khối nằm trong IS)."""
    grid, rows = cv.block_grid(len(close)), []
    for a, b in pairs:
        f = pair_frame(close, a, b)
        y, x = f["y"], f["x"]
        first = first_valid_row(y, x)
        sc = kalman_scales(y, x, n_is, space)
        z_m, hr_m, runs = {}, {}, {}
        for m in C.GAIN_GRID:
            runs[m] = kalman(y, x, sc, qmult=m, space=space)
            z = zscore(y - runs[m]["alpha"] - runs[m]["beta"] * x)
            z.iloc[: first + C.BURN_IN] = np.nan
            z_m[m], hr_m[m] = z.to_numpy(), hedged_fwd_return(y, x, runs[m]["beta"]).to_numpy()
        k1 = runs[1.0]
        spread1 = (y - k1["alpha"] - k1["beta"] * x).to_numpy()
        dsp = np.r_[np.nan, np.diff(spread1)]
        ols_b = ols_rolling(y, x, space=space)["beta"].to_numpy()
        ry, rx = np.log(y).diff().to_numpy(), np.log(x).diff().to_numpy()
        innov, kb = k1["innov_std"].to_numpy(), k1["beta"].to_numpy()
        for bi, (s, e) in enumerate(grid):
            if s < first + 120:
                continue
            ic = {f"ic_{m:g}": _spearman(-z_m[m][s:e], hr_m[m][s:e]) for m in C.GAIN_GRID}
            w20, w60 = slice(s - 20, s), slice(s - 60, s)
            den = abs(kb[s]) + abs(ols_b[s])
            feat = {"beta_dev": (kb[s] - ols_b[s]) / den if den > 0 else np.nan,  # bị chặn trong [−1, 1]
                    "innov_ac1": _ac1(innov[w20]),
                    "vol_ratio": np.nanstd(dsp[w20]) / np.nanstd(dsp[w60]),
                    "abs_z": abs(z_m[1.0][s - 1]),
                    "corr20": np.corrcoef(ry[w20], rx[w20])[0, 1]}
            rows.append({"pair": f"{a}-{b}", "block": bi, "s": s, "e": e, "in_is": e <= n_is, **feat, **ic})
    ds = pd.DataFrame(rows)
    return ds.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATS).reset_index(drop=True)


def make_labels(ds: pd.DataFrame, margin: float = C.IC_MARGIN) -> pd.Series:
    """Nhãn lớp 0/1/2 (chỉ số trong GAIN_GRID); NaN nếu thiếu IC của bất kỳ mức nào."""
    ic = ds[IC_COLS].to_numpy()
    ok = np.isfinite(ic).all(1)
    best = np.where(ok, np.nanargmax(np.where(np.isfinite(ic), ic, -9), axis=1), 0)
    base = C.GAIN_GRID.index(1.0)
    gain = np.where(ok, ic[np.arange(len(ic)), best] - ic[:, base], 0)
    lab = np.where(gain >= margin, best, base).astype(float)
    lab[~ok] = np.nan
    return pd.Series(lab, index=ds.index)


# --------------------------------------------------------------- cổng oracle
def oracle_gate(ds_is: pd.DataFrame, B: int = 2000, seed: int = C.SEED) -> dict:
    """Cổng 8.2: có 'cái để học' không? Oracle = IC tốt nhất trong 3 mức (biết trước đáp án).
    Vì oracle ≥ công thức theo cấu trúc (max của 3 số nhiễu có độ lệch dương), thêm 2 đối chứng:
    (i) hoán vị 3 mức IC trong từng khối -> phân phối null của (oracle − 'công thức');
    (ii) mức nhân HẰNG tốt nhất: nếu một mức hằng ≠ 1 đã thắng công thức thì vấn đề là hiệu chuẩn Q, không phải ML."""
    d = ds_is.dropna(subset=IC_COLS)
    ic, base = d[IC_COLS].to_numpy(), C.GAIN_GRID.index(1.0)
    gain = ic.max(1) - ic[:, base]
    per_pair = pd.Series(gain, index=d.index).groupby(d["pair"]).mean()
    boot = ticker_bootstrap(per_pair, np.nanmean)
    rng = np.random.default_rng(seed)
    null = np.array([(lambda p: (p.max(1) - p[:, base]).mean())(rng.permuted(ic, axis=1)) for _ in range(B)])
    obs = float(gain.mean())
    const = pd.Series(ic.mean(0), index=[f"x{m:g}" for m in C.GAIN_GRID])
    return {"oracle_gain": obs, "ci": (boot["lo"], boot["hi"]), "null_mean": float(null.mean()),
            "null_p95": float(np.quantile(null, 0.95)), "null": null, "p_perm": float((null >= obs).mean()),
            "mean_ic_by_const_gain": const, "best_const": const.idxmax(), "n_rows": len(d),
            "pass_v2": bool(obs >= C.IC_MARGIN and boot["lo"] > 0),
            "pass": bool(obs >= C.IC_MARGIN and boot["lo"] > 0 and obs > np.quantile(null, 0.95))}


# ----------------------------------------------------------- CV chọn mô hình
def gain_metrics(d: pd.DataFrame, pred: np.ndarray, lab: pd.Series, ref_pred: np.ndarray | None = None) -> dict:
    """ref_pred: dự đoán của đối chứng 'mức hằng tốt nhất' để tính skill_vs_const."""
    ok = d[IC_COLS].notna().all(axis=1).to_numpy()
    d, pred, lab = d[ok], np.asarray(pred)[ok], lab[ok]
    ic, base = d[IC_COLS].to_numpy(), C.GAIN_GRID.index(1.0)
    got = ic[np.arange(len(ic)), pred.astype(int)]
    per_pair = pd.Series(got - ic[:, base], index=d.index).groupby(d["pair"].to_numpy()).mean()
    ref = ic[np.arange(len(ic)), np.asarray(ref_pred)[ok].astype(int)] if ref_pred is not None else ic[:, base]
    pp_ref = pd.Series(got - ref, index=d.index).groupby(d["pair"].to_numpy()).mean()
    sw = [(np.diff(g.sort_values("block")["p"].to_numpy()) != 0).mean()
          for _, g in pd.DataFrame({"pair": d["pair"].to_numpy(), "block": d["block"].to_numpy(), "p": pred}).groupby("pair")
          if len(g) > 1]
    return {"regret": float((ic.max(1) - got).mean()), "skill_vs_formula": float((got - ic[:, base]).mean()),
            "skill_vs_const": float((got - ref).mean()), "per_pair_skill_const": pp_ref,
            "acc": float((pred == lab.to_numpy()).mean()),
            "f1_macro": float(f1_score(lab.to_numpy(), pred, average="macro", zero_division=0)),
            "ordinal_err": float(np.abs(pred - lab.to_numpy()).mean()), "switch_rate": float(np.mean(sw)),
            "per_pair_skill": per_pair}


def cv_models(ds_is: pd.DataFrame, names=ml_models.ORDER, n_splits: int = 5) -> tuple[pd.DataFrame, dict]:
    """Purged CV theo khối trên IS. Hai đối chứng: 'always_formula' (×1) và 'best_const' (mức hằng có IC
    trung bình cao nhất trên tập huấn luyện của từng fold). ML chỉ đáng dùng nếu thắng cả hai:
    skill_vs_formula > 0 VÀ skill_vs_const > 0 (CI bootstrap theo mã không chứa 0)."""
    lab = make_labels(ds_is)
    X, folds = ds_is[FEATS].to_numpy(), list(cv.purged_block_folds(ds_is["block"].unique(), n_splits))
    base = C.GAIN_GRID.index(1.0)
    ref = np.full(len(ds_is), float(base))
    for tr_b, te_b in folds:
        tr = ds_is["block"].isin(tr_b).to_numpy()
        ref[ds_is["block"].isin(te_b).to_numpy()] = np.nanargmax(np.nanmean(ds_is.loc[tr, IC_COLS].to_numpy(), 0))
    summary, oof_all = [], {"best_const": ref}
    for name in names:
        oof = np.full(len(ds_is), float(base))
        for tr_b, te_b in folds:
            tr = ds_is["block"].isin(tr_b).to_numpy() & lab.notna().to_numpy()
            te = ds_is["block"].isin(te_b).to_numpy()
            if tr.sum() > 50:
                oof[te] = ml_models.fit_predict_clf(name, X[tr], lab[tr].astype(int), X[te])
        oof_all[name] = oof
    for name, pred in [*oof_all.items(), ("always_formula", np.full(len(ds_is), float(base)))]:
        m = gain_metrics(ds_is, pred, lab, ref)
        b1, b2 = ticker_bootstrap(m["per_pair_skill"], np.nanmean), ticker_bootstrap(m["per_pair_skill_const"], np.nanmean)
        summary.append({"model": name, **{k: v for k, v in m.items() if not k.startswith("per_pair")},
                        "skill_ci_lo": b1["lo"], "skill_ci_hi": b1["hi"],
                        "skill_const_ci_lo": b2["lo"], "skill_const_ci_hi": b2["hi"]})
    return pd.DataFrame(summary).set_index("model"), oof_all


def pick_model(summary: pd.DataFrame, tie: float = 0.002) -> str:
    """Chọn mô hình có skill_vs_formula cao nhất (chênh < tie thì lấy mô hình đơn giản hơn).
    Trả về 'none' (không dùng ML) nếu mô hình đó không thắng CẢ 'công thức' lẫn 'mức hằng tốt nhất'."""
    cand = summary.loc[[m for m in ml_models.ORDER if m in summary.index]]
    best = cand["skill_vs_formula"].max()
    for m in ml_models.ORDER:
        if m in cand.index and cand.loc[m, "skill_vs_formula"] >= best - tie:
            r = cand.loc[m]
            ok = r["skill_vs_formula"] > 0 and r["skill_ci_lo"] > 0 and r["skill_vs_const"] > 0 and r["skill_const_ci_lo"] > 0
            return m if ok else "none"
    return "none"


# -------------------------------------------------------------- walk-forward
def walkforward_gain(ds: pd.DataFrame, model: str, min_rows: int = 300) -> dict[tuple[str, int], float]:
    """Mở rộng dần, refit mỗi khối; khối b chỉ học trên khối ≤ b−3. Trả về {(cặp, khối): mức nhân}."""
    lab, chosen = make_labels(ds), {}
    X = ds[FEATS].to_numpy()
    for b in sorted(ds["block"].unique()):
        tr = ds["block"].isin(cv.train_blocks_for(b)).to_numpy() & lab.notna().to_numpy()
        te = (ds["block"] == b).to_numpy()
        if tr.sum() < min_rows:
            continue
        pred = ml_models.fit_predict_clf(model, X[tr], lab[tr].astype(int), X[te])
        for pr, k in zip(ds.loc[te, "pair"], pred):
            chosen[(pr, b)] = C.GAIN_GRID[int(k)]
    return chosen


def qmult_vector(n: int, pair: str, chosen: dict) -> np.ndarray:
    q = np.ones(n)
    for (pr, b), m in chosen.items():
        if pr == pair:
            s, e = cv.block_grid(n)[b]
            q[s:e] = m
    return q


def make_estimator(chosen: dict, space: str):
    """Estimator cho `branches.run_branch`: Kalman với nhân Q theo khối do ML chọn."""
    def est(y, x, n_is, pair):
        return kalman(y, x, kalman_scales(y, x, n_is, space), qmult=qmult_vector(len(y), pair, chosen),
                      space=space)[["beta", "alpha"]]
    return est
