"""Notebook 05 — đọc các file nhánh, kiểm tra, lớp 1 (theo cặp), lớp 2 (cặp chính), tầng L2, độ nhạy."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

from . import config as C
from .branches import validate_schema
from .data import pair_frame
from .io_utils import read_json, read_table
from .pnl import bt_summary, episodes, long_only_pnl, run_true_pnl, sharpe
from .stats import (bonferroni_p, lw_sharpe_test, sharpe_diff_bootstrap, ticker_bootstrap)

BRANCHES = ["0a", "0b", "1", "2", "3"]
# Họ so sánh chính (Bonferroni ×4); Kalman vs OLS chỉ mô tả.
MAIN_COMPARISONS = [("2", "1"), ("2", "0b"), ("3", "1"), ("3", "0b")]
DESCRIPTIVE_COMPARISONS = [("1", "0b"), ("1", "0a"), ("0b", "0a")]


def load_branches(out) -> tuple[dict, dict]:
    dfs = {b: read_table(out / f"branch_{b}") for b in BRANCHES}
    metas = {b: read_json(out / f"branch_{b}_meta.json") for b in BRANCHES}
    for df in dfs.values():
        validate_schema(df)
    return dfs, metas


def check_consistency(dfs: dict) -> pd.DataFrame:
    """Cùng cặp, cùng ngày, cùng ranh giới IS/OOS ở mọi nhánh."""
    ref = dfs[BRANCHES[0]][["pair", "date", "is_oos"]].reset_index(drop=True)
    rows = []
    for b, d in dfs.items():
        same = d[["pair", "date", "is_oos"]].reset_index(drop=True).equals(ref)
        rows.append({"branch": b, "n_pairs": d["pair"].nunique(), "n_rows": len(d), "n_oos_days": int(d.loc[d["is_oos"], "date"].nunique()),
                     "same_grid_as_0a": same})
    t = pd.DataFrame(rows).set_index("branch")
    assert t["same_grid_as_0a"].all(), "Các nhánh không cùng lưới (pair, date, is_oos)"
    return t


def split(df: pd.DataFrame, oos: bool = True) -> pd.DataFrame:
    return df[df["is_oos"] == oos]


def per_pair_summary(df: pd.DataFrame, oos: bool = True) -> pd.DataFrame:
    return pd.DataFrame({p: bt_summary(g) for p, g in split(df, oos).groupby("pair")}).T


def sharpe_table(dfs: dict, col: str = "net", oos: bool = True) -> pd.DataFrame:
    """Sharpe theo cặp × nhánh (cặp không có lệnh → 0.0)."""
    return pd.DataFrame({b: {p: sharpe(g[col]) for p, g in split(d, oos).groupby("pair")} for b, d in dfs.items()})


def layer1(sh: pd.DataFrame, comps=MAIN_COMPARISONS, B: int = C.N_BOOT) -> pd.DataFrame:
    """Chênh lệch Sharpe ròng theo cặp: trung vị, tứ phân vị, CI bootstrap theo mã (95% và Bonferroni ×4), Wilcoxon (tham khảo)."""
    rows = []
    for a, b in comps:
        d = (sh[a] - sh[b]).dropna()
        c95 = ticker_bootstrap(d, np.nanmedian, B)
        cb = ticker_bootstrap(d, np.nanmedian, B, alpha=0.05 / C.N_MAIN_COMPARISONS)
        nz = d[d != 0]
        wp = float(sps.wilcoxon(nz)[1]) if len(nz) >= 6 else np.nan
        rows.append({"so sánh": f"{a} − {b}", "median": c95["point"], "q25": d.quantile(.25), "q75": d.quantile(.75),
                     "ci95_lo": c95["lo"], "ci95_hi": c95["hi"], "ciBonf_lo": cb["lo"], "ciBonf_hi": cb["hi"],
                     "frac_pairs_better": float((d > 0).mean()), "wilcoxon_p(tham khảo)": wp, "n_pairs": len(d)})
    return pd.DataFrame(rows).set_index("so sánh")


def layer2(dfs: dict, pair: str, comps=MAIN_COMPARISONS, B: int = C.N_BOOT) -> pd.DataFrame:
    """Cặp chính, OOS: stationary bootstrap CI cho chênh lệch Sharpe + kiểm định Ledoit–Wolf (xấp xỉ delta-HAC)."""
    ser = {b: split(d[d["pair"] == pair], True).set_index("date")["net"] for b, d in dfs.items()}
    rows = []
    for a, b in comps:
        x, y = ser[a].align(ser[b], join="inner")
        c95 = sharpe_diff_bootstrap(x, y, B)
        cb = sharpe_diff_bootstrap(x, y, B, alpha=0.05 / C.N_MAIN_COMPARISONS)
        lw = lw_sharpe_test(x.to_numpy(), y.to_numpy())
        rows.append({"so sánh": f"{a} − {b}", "sharpe_a": sharpe(x), "sharpe_b": sharpe(y), "diff": c95["point"],
                     "ci95_lo": c95["lo"], "ci95_hi": c95["hi"], "ciBonf_lo": cb["lo"], "ciBonf_hi": cb["hi"],
                     "LW_p": lw["p"], "LW_p_bonf": bonferroni_p(lw["p"]), "n_days": len(x)})
    return pd.DataFrame(rows).set_index("so sánh")


def verdict(l1: pd.DataFrame, l2: pd.DataFrame) -> pd.DataFrame:
    """Kết luận cơ học theo tiêu chí khai báo trước:
    'TỐT HƠN CÓ Ý NGHĨA' = lớp 1 (median > 0, CI Bonferroni dưới > 0) VÀ lớp 2 (diff > 0, LW p Bonferroni < 0.05);
    'GỢI Ý' = đúng một trong hai lớp; ngược lại 'KHÔNG PHÂN BIỆT ĐƯỢC' (hoặc 'KÉM HƠN' nếu một lớp có CI Bonferroni trên < 0)."""
    out = []
    for k in l1.index:
        a, b = l1.loc[k], l2.loc[k]
        s1 = a["median"] > 0 and a["ciBonf_lo"] > 0
        s2 = b["diff"] > 0 and b["LW_p_bonf"] < 0.05
        worse = a["ciBonf_hi"] < 0 or (b["diff"] < 0 and b["LW_p_bonf"] < 0.05)
        out.append({"so sánh": k, "lớp 1 ủng hộ": s1, "lớp 2 ủng hộ": s2,
                    "kết luận": "TỐT HƠN CÓ Ý NGHĨA" if s1 and s2 else "GỢI Ý (chỉ một lớp)" if s1 or s2
                    else "KÉM HƠN" if worse else "KHÔNG PHÂN BIỆT ĐƯỢC"})
    return pd.DataFrame(out).set_index("so sánh")


def secondary_table(dfs: dict) -> pd.DataFrame:
    """Metric phụ (OOS), trung vị qua các cặp."""
    rows = {}
    for b, d in dfs.items():
        s = per_pair_summary(d, True).astype(float)
        rows[b] = {"sharpe_gross": s["sharpe_gross"].median(), "sharpe_net": s["sharpe_net"].median(),
                   "total_net(%)": 100 * s["total_net"].median(), "max_dd(%)": 100 * s["max_dd"].median(),
                   "n_trades": s["n_trades"].median(), "hit_rate": s["hit_rate"].median(),
                   "days_in_market": s["days_in_market"].median(), "rebal_cost_share": s["rebal_cost_share"].median(),
                   "frac_pairs_no_trade": float((s["n_trades"] == 0).mean())}
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------- độ nhạy
def recompute(dfs: dict, close: pd.DataFrame, fee_mult: float = 1.0, rebalance_tol: float = 0.0,
              borrow: float = 0.0) -> dict:
    """Tính lại P&L thật từ pos và beta_hedge của từng file (tín hiệu không đổi) với giả định chi phí khác."""
    out = {}
    for b, d in dfs.items():
        parts = []
        for p, g in d.groupby("pair"):
            a, c = p.split("-")
            f = pair_frame(close, a, c).loc[g["date"]]
            r = run_true_pnl(f["y"], f["x"], g["pos"].to_numpy(), pd.Series(g["beta_hedge"].to_numpy(), index=f.index),
                             C.FEE * fee_mult, rebalance_tol, borrow)
            r["pair"], r["is_oos"] = p, g["is_oos"].to_numpy()
            parts.append(r.reset_index(names="date"))
        out[b] = pd.concat(parts, ignore_index=True)
    return out


def sensitivity(dfs: dict, close: pd.DataFrame, main_pair: str) -> pd.DataFrame:
    """Sharpe ròng OOS (trung vị qua cặp | cặp chính) theo từng giả định chi phí, từng nhánh."""
    scen = ([(f"phí ×{m:g}", dict(fee_mult=m)) for m in C.FEE_MULTS]
            + [("cân bằng lại theo ngưỡng 10%", dict(rebalance_tol=C.REBAL_TOL))]
            + [(f"phí vay {r:.0%}", dict(borrow=r)) for r in C.BORROW_RATES if r > 0])
    rows = []
    for name, kw in scen:
        rc = recompute(dfs, close, **kw)
        for b, d in rc.items():
            o = d[d["is_oos"]]
            sh = pd.Series({p: sharpe(g["net"]) for p, g in o.groupby("pair")})
            rows.append({"giả định": name, "nhánh": b, "median_pairs": sh.median(), "main_pair": sh[main_pair]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- tầng L2
def l2_returns(dfs: dict, close: pd.DataFrame, fee: float = C.FEE) -> dict:
    """Lợi suất ròng/ngày dài-hạn-only theo cặp, từng nhánh (dựa trên pos_long_only)."""
    out = {}
    for b, d in dfs.items():
        res = {}
        for p, g in d.groupby("pair"):
            a, c = p.split("-")
            f = pair_frame(close, a, c).loc[g["date"]]
            res[p] = long_only_pnl(f["y"], f["x"], g["pos_long_only"].to_numpy(), fee)
        out[b] = res
    return out


def l2_episode_test(d: pd.DataFrame, close: pd.DataFrame, B: int = 200, fee: float = C.FEE, seed: int = C.SEED) -> dict:
    """So lợi suất ròng trung bình mỗi lượt giữ (OOS) với mốc 'mua giữ ngẫu nhiên cùng số phiên':
    cùng độ dài từng lượt, điểm bắt đầu và mã (Y hay X) bốc ngẫu nhiên trong OOS. Gộp qua mọi cặp."""
    rng = np.random.default_rng(seed)
    actual, lens, rets = [], [], []
    for p, g in d.groupby("pair"):
        a, c = p.split("-")
        f = pair_frame(close, a, c).loc[g["date"]]
        ry, rx = f["y"].pct_change(fill_method=None).to_numpy(), f["x"].pct_change(fill_method=None).to_numpy()
        start = int(np.argmax(g["is_oos"].to_numpy()))
        n = len(g)
        for s, e, side in episodes(g["pos_long_only"].to_numpy()):
            if s < start or e <= s:
                continue
            actual.append(np.prod(1 + (ry if side == 1 else rx)[s + 1:e + 1]) - 1 - 2 * fee)
            lens.append((e - s, start, n, ry, rx))
    if not actual:
        return {"n_episodes": 0, "mean_actual": np.nan, "mean_control": np.nan, "p_control_ge_actual": np.nan}
    ctrl = np.zeros(B)
    for L, start, n, ry, rx in lens:
        for k in range(B):
            s = rng.integers(start, max(start + 1, n - L - 1))
            r = ry if rng.random() < 0.5 else rx
            ctrl[k] += np.prod(1 + np.nan_to_num(r[s + 1:s + L + 1])) - 1 - 2 * fee
    ctrl /= len(lens)
    ma = float(np.mean(actual))
    return {"n_episodes": len(actual), "mean_actual": ma, "mean_control": float(ctrl.mean()),
            "p_control_ge_actual": float(((ctrl >= ma).sum() + 1) / (B + 1))}


def hedge_ss_from_branch(d: pd.DataFrame, close: pd.DataFrame, oos: bool = False) -> pd.Series:
    """Σ(ΔY − β_t·ΔX)² theo cặp trên các ngày đã qua burn-in (z hợp lệ), β = beta_hedge (prior) của nhánh."""
    out = {}
    for p, g in split(d, oos).groupby("pair"):
        a, c = p.split("-")
        f = pair_frame(close, a, c)
        dy, dx = f["y"].diff().loc[g["date"]].to_numpy(), f["x"].diff().loc[g["date"]].to_numpy()
        m = g["z"].notna().to_numpy() & np.isfinite(dy) & np.isfinite(dx) & g["beta_hedge"].notna().to_numpy()
        out[p] = float(((dy - g["beta_hedge"].to_numpy() * dx)[m] ** 2).sum())
    return pd.Series(out)


# ------------------------------------------------- Sharpe và Max Drawdown (mô tả)
def metric_table(dfs: dict, metric: str, oos: bool = True) -> pd.DataFrame:
    """Bảng cặp × nhánh cho một metric của `bt_summary` (sharpe_net, max_dd, total_net, ...)."""
    return pd.DataFrame({b: per_pair_summary(d, oos)[metric].astype(float) for b, d in dfs.items()})


def main_pair_metrics(dfs: dict, pair: str) -> pd.DataFrame:
    """Sharpe ròng, Max Drawdown, tổng P&L ròng, Calmar (= tổng P&L / |MDD|), số lệnh — OOS, một cặp.
    max_dd và total_net tính trên P&L tích lũy (tổng lợi suất ngày trên vốn gộp): max_dd ≤ 0, càng gần 0 càng tốt."""
    rows = {}
    for b, d in dfs.items():
        s = bt_summary(split(d[d["pair"] == pair], True))
        rows[b] = {"sharpe_net": s["sharpe_net"], "max_dd(%)": 100 * s["max_dd"], "total_net(%)": 100 * s["total_net"],
                   "calmar": s["total_net"] / abs(s["max_dd"]) if s["max_dd"] < 0 else np.nan, "n_trades": s["n_trades"],
                   "days_in_market": s["days_in_market"]}
    return pd.DataFrame(rows).T


def paired_diff(tbl: pd.DataFrame, comps, B: int = C.N_BOOT) -> pd.DataFrame:
    """Chênh lệch theo cặp (a − b) của một bảng cặp × nhánh: trung vị, tứ phân vị, CI95 bootstrap theo mã,
    tỉ lệ cặp mà a hơn b (với max_dd: a − b > 0 nghĩa là a có drawdown NÔNG hơn)."""
    rows = []
    for a, b in comps:
        d = (tbl[a] - tbl[b]).dropna()
        c = ticker_bootstrap(d, np.nanmedian, B)
        rows.append({"so sánh": f"{a} − {b}", "median": c["point"], "q25": d.quantile(.25), "q75": d.quantile(.75),
                     "ci95_lo": c["lo"], "ci95_hi": c["hi"], "frac_pairs_a_better": float((d > 0).mean()), "n_pairs": len(d)})
    return pd.DataFrame(rows).set_index("so sánh")
