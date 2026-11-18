"""Nhánh 3 — ML dự đoán trực tiếp β của khối 20 phiên kế tiếp từ quá khứ.

Nhãn: δ = clip(β*/β_cơ_sở − 1, ±DELTA_CLIP), β* = β hồi quy trên chính 20 phiên của khối (look-ahead, chỉ
là NHÃN), β_cơ_sở = OLS trượt 60 phiên (persistence). Dự đoán: β̂ = β_cơ_sở·(1+δ̂), hằng trong khối.
Chỉ học/đánh giá trên các dòng β_cơ_sở > 0 (β ≤ 0 thì không mở lệnh, không có gì để cải thiện)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

from . import config as C
from . import cv, ml_models
from .data import first_valid_row, pair_frame
from .estimators import alpha_from_rolling_mean, kalman, kalman_scales, ols_rolling
from .pnl import zscore
from .stats import ticker_bootstrap

FEATS = ["r20", "r120", "kal_dev", "space_dev", "prev_delta", "vol_ratio_x", "corr20", "abs_z"]
FEATURE_DOC = {
    "r20": "(β_OLS20 − β_cơ_sở)/(|β_OLS20| + β_cơ_sở) ∈ [−1,1]: β ngắn hạn lệch khỏi OLS60 bao nhiêu",
    "r120": "như r20 nhưng với OLS 120 phiên (β dài hạn)",
    "kal_dev": "β Kalman (prior, gain ×1) lệch khỏi β cơ sở",
    "space_dev": "β OLS60 ở không gian còn lại (thay đổi giá nếu đã chọn mức giá, và ngược lại) lệch khỏi β cơ sở",
    "prev_delta": "δ của khối 20 phiên ngay trước (β thực hiện của khối đó / β cơ sở − 1, cắt ±0.5): đã biết ở đầu khối mới",
    "vol_ratio_x": "std20/std60 của log-return chân X: biến động ngắn hạn so với dài hạn",
    "corr20": "tương quan 20 phiên giữa log-return hai chân",
    "abs_z": "|z| của spread OLS60 ở phiên cuối ngay trước khối",
}


def _star(y: np.ndarray, x: np.ndarray, s: int, e: int, space: str) -> float:
    if space == "level":
        if e - s <= 10:                      # khối quá ngắn (khối dở dang ở live): không có nhãn; tránh phương sai trên 1 phần tử
            return np.nan
        yy, xx = y[s:e], x[s:e]
        v = np.var(xx, ddof=1)
        return float(np.cov(yy, xx)[0, 1] / v) if v > 0 else np.nan
    dy, dx = np.diff(y[s - 1:e]), np.diff(x[s - 1:e])
    d = (dx * dx).sum()
    return float((dx * dy).sum() / d) if d > 0 else np.nan


def build_beta_dataset(close: pd.DataFrame, pairs: list[tuple[str, str]], space: str, n_is: int,
                       min_len: int = 15) -> pd.DataFrame:
    """`min_len`: số phiên tối thiểu của một khối để được đưa vào (15 = nghiên cứu; live hạ xuống 1 để dự báo khối đang dở)."""
    other = "diff" if space == "level" else "level"
    grid, rows = cv.block_grid(len(close)), []
    for a, b in pairs:
        f = pair_frame(close, a, b)
        y, x = f["y"], f["x"]
        first, yv, xv = first_valid_row(y, x), y.to_numpy(float), x.to_numpy(float)
        base_est = ols_rolling(y, x, space=space)
        base = base_est["beta"].to_numpy()
        b20 = ols_rolling(y, x, 20, space)["beta"].to_numpy()
        b120 = ols_rolling(y, x, 120, space)["beta"].to_numpy()
        oth = ols_rolling(y, x, space=other)["beta"].to_numpy()
        kal = kalman(y, x, kalman_scales(y, x, n_is, space), space=space)["beta"].to_numpy()
        zb = zscore(y - base_est["alpha"] - base_est["beta"] * x).to_numpy()
        ry, rx = np.log(y).diff().to_numpy(), np.log(x).diff().to_numpy()
        dy, dx = np.r_[np.nan, np.diff(yv)], np.r_[np.nan, np.diff(xv)]
        for bi, (s, e) in enumerate(grid):
            if s < first + 140 or e - s < min_len:
                continue
            bs, bs_prev = base[s], base[s]
            star = _star(yv, xv, s, e, space)
            star_prev = _star(yv, xv, s - C.BLOCK, s, space)
            ok = bs > 0
            rel = lambda v: v / bs - 1 if ok else np.nan  # noqa: E731  (dùng cho nhãn)
            sym = lambda v: (v - bs) / (abs(v) + bs) if ok else np.nan  # noqa: E731  (đặc trưng, bị chặn [−1, 1])
            clip = lambda v: float(np.clip(v, -C.DELTA_CLIP, C.DELTA_CLIP))  # noqa: E731
            rows.append({
                "pair": f"{a}-{b}", "block": bi, "s": s, "e": e, "in_is": e <= n_is, "valid": bool(ok),
                "base": bs, "beta_star": star, "delta": clip(rel(star)) if ok else np.nan,
                "r20": sym(b20[s]), "r120": sym(b120[s]), "kal_dev": sym(kal[s]), "space_dev": sym(oth[s]),
                "prev_delta": clip(rel(star_prev)) if ok else np.nan,
                "vol_ratio_x": np.nanstd(rx[s - 20:s]) / np.nanstd(rx[s - 60:s]),
                "corr20": np.corrcoef(ry[s - 20:s], rx[s - 20:s])[0, 1], "abs_z": abs(zb[s - 1]),
                "sdd": float(np.nansum(dy[s:e] ** 2)), "sdx": float(np.nansum(dy[s:e] * dx[s:e])),
                "sxx": float(np.nansum(dx[s:e] ** 2))})
    ds = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)
    ds["valid"] &= ds[FEATS + ["delta"]].notna().all(axis=1)
    return ds.reset_index(drop=True)


def hedge_ss(ds: pd.DataFrame, beta) -> np.ndarray:
    """Σ(ΔY − β·ΔX)² trên các phiên của khối, tính bằng tổng bình phương/tích chéo đã lưu."""
    beta = np.asarray(beta, float)
    return ds["sdd"].to_numpy() - 2 * beta * ds["sdx"].to_numpy() + beta ** 2 * ds["sxx"].to_numpy()


def hedge_eff(ds: pd.DataFrame, beta_hat) -> pd.Series:
    """Hiệu quả hedge mỗi cặp = Σ ss(β̂)/Σ ss(β_cơ_sở) (< 1: tốt hơn persistence). Trả log tỉ số."""
    num, den = hedge_ss(ds, beta_hat), hedge_ss(ds, ds["base"])
    g = pd.DataFrame({"pair": ds["pair"].to_numpy(), "n": num, "d": den}).groupby("pair").sum()
    return np.log(g["n"] / g["d"])


def beta_from_delta(ds: pd.DataFrame, delta_hat) -> np.ndarray:
    return ds["base"].to_numpy() * (1 + np.clip(delta_hat, -C.DELTA_CLIP, C.DELTA_CLIP))


# ------------------------------------------------------------- cổng oracle
def oracle_gate(ds_is_valid: pd.DataFrame) -> dict:
    """Cổng 8.3 (phần hedge): β* của chính khối (oracle) có hedge tốt hơn persistence có ý nghĩa không?
    (Phần Sharpe ròng của oracle chạy ở notebook 04 bằng pipeline đầy đủ.)"""
    le = hedge_eff(ds_is_valid, ds_is_valid["beta_star"])
    boot = ticker_bootstrap(le, np.nanmean)
    return {"mean_log_he": boot["point"], "ci": (boot["lo"], boot["hi"]), "n_pairs": boot["n_pairs"],
            "pass_he": bool(boot["hi"] < 0)}


# ---------------------------------------------------------------- CV chọn mô hình
def cv_models(ds_is: pd.DataFrame, names=ml_models.ORDER, n_splits: int = 5) -> tuple[pd.DataFrame, dict]:
    d = ds_is[ds_is["valid"]].reset_index(drop=True)
    X, y = d[FEATS].to_numpy(), d["delta"].to_numpy()
    folds = list(cv.purged_block_folds(d["block"].unique(), n_splits))
    oof_all, rows = {}, []
    for name in names:
        oof = np.zeros(len(d))
        for tr_b, te_b in folds:
            tr, te = d["block"].isin(tr_b).to_numpy(), d["block"].isin(te_b).to_numpy()
            if tr.sum() > 50:
                oof[te] = ml_models.fit_predict_reg(name, X[tr], y[tr], X[te])
        oof_all[name] = oof
    oof_all["persistence"] = np.zeros(len(d))
    for name, p in oof_all.items():
        he = hedge_eff(d, beta_from_delta(d, p))
        bt = ticker_bootstrap(he, np.nanmean)
        bh = beta_from_delta(d, p)
        stab = (pd.Series(bh).groupby(d["pair"].to_numpy()).apply(lambda v: np.nanmean(np.abs(np.diff(v)) / np.abs(v[1:]))))
        rows.append({"model": name, "mean_log_he": bt["point"], "ci_lo": bt["lo"], "ci_hi": bt["hi"],
                     "mse_skill": 1 - np.mean((p - y) ** 2) / np.mean(y ** 2),
                     "rank_corr": float(sps.spearmanr(p, y)[0]) if np.std(p) > 0 else 0.0,
                     "beta_turnover": float(stab.mean())})
    return pd.DataFrame(rows).set_index("model"), {"data": d, "oof": oof_all}


def pick_model(summary: pd.DataFrame, tie: float = 0.002) -> str:
    """Hedge efficiency thấp nhất (chênh < tie → mô hình đơn giản hơn); 'none' nếu CI trên ≥ 0 (không thắng persistence)."""
    cand = summary.loc[[m for m in ml_models.ORDER if m in summary.index]]
    best = cand["mean_log_he"].min()
    for m in ml_models.ORDER:
        if m in cand.index and cand.loc[m, "mean_log_he"] <= best + tie:
            return m if cand.loc[m, "ci_hi"] < 0 else "none"
    return "none"


# -------------------------------------------------------------- walk-forward
def walkforward_beta(ds: pd.DataFrame, model: str, min_rows: int = 300) -> dict[tuple[str, int], float]:
    """Mở rộng dần, refit mỗi khối; khối b chỉ học trên khối ≤ b−3. Trả về {(cặp, khối): β̂}."""
    chosen, X = {}, ds[FEATS].to_numpy()
    y = ds["delta"].to_numpy()
    for b in sorted(ds["block"].unique()):
        tr = ds["block"].isin(cv.train_blocks_for(b)).to_numpy() & ds["valid"].to_numpy()
        te = ((ds["block"] == b) & ds["valid"]).to_numpy()
        if tr.sum() < min_rows or not te.any():
            continue
        pred = ml_models.fit_predict_reg(model, X[tr], y[tr], X[te])
        for pr, bh in zip(ds.loc[te, "pair"], beta_from_delta(ds[te], pred)):
            chosen[(pr, b)] = float(bh)
    return chosen


def oracle_dict(ds: pd.DataFrame) -> dict[tuple[str, int], float]:
    d = ds[ds["valid"] & ds["beta_star"].notna()]
    return {(p, b): v for p, b, v in zip(d["pair"], d["block"], d["beta_star"])}


def make_estimator(chosen: dict, space: str):
    """Estimator cho `branches.run_branch`: β = persistence, ghi đè bằng β̂ của ML trong từng khối."""
    by_pair: dict[str, list] = {}
    for (pr, b), v in chosen.items():
        by_pair.setdefault(pr, []).append((b, v))

    def est(y, x, n_is, pair):
        beta = ols_rolling(y, x, space=space)["beta"].copy()
        grid = cv.block_grid(len(y))
        for b, v in by_pair.get(pair, []):
            beta.iloc[grid[b][0]:grid[b][1]] = v
        return pd.DataFrame({"beta": beta, "alpha": alpha_from_rolling_mean(y, x, beta)})
    return est
