"""Phân tích backtest CHI TIẾT cho dashboard chạy trên máy. Mọi hàm ở đây thuần (không I/O, không mạng) để kiểm thử được.

Đầu vào là bảng P&L theo ngày của một nhánh (cùng định dạng `outputs/<mode>/branch_*`: pair, date, pos, gross, cost, net, borrow,
z, beta_hedge, is_oos...). Hai nguồn cho cùng một định dạng:
  * bản đóng băng: đọc thẳng file nhánh của nghiên cứu (không tính lại);
  * dữ liệu mới: `recompute` chạy lại ĐÚNG các hàm của pipeline trên chuỗi giá đã nối thêm phiên mới.

Quy ước lãi lỗ giống nghiên cứu: lợi suất ngày trên vốn gộp, cộng dồn (không lãi kép), Sharpe năm hóa 252 phiên, lãi suất phi rủi ro 0.
`pos` tại ngày t là vị thế QUYẾT ĐỊNH ở giá đóng cửa t; lợi suất ngày t+1 thuộc về vị thế đó; phí tính ở ngày đổi vị thế.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from . import estimators as E
from . import ml_beta as MB
from .branches import run_branch
from .data import n_in_sample
from .pnl import bt_summary, episodes, max_drawdown, sharpe

METHODS = ["0a", "0b", "1", "3"]
NAMES = {"0a": "OLS tĩnh", "0b": "OLS trượt", "1": "Kalman", "3": "ML-β"}
SEGMENTS = [("all", "Toàn bộ"), ("is", "Trong mẫu"), ("oos", "Ngoài mẫu"), ("new", "Phiên mới"), ("recent", "60 phiên gần nhất")]
RECENT_DAYS = 60
SIDE = {1: "LONG SPREAD", -1: "SHORT SPREAD"}


# ------------------------------------------------------------------ chia giai đoạn
def seg_masks(g: pd.DataFrame, frozen_last: pd.Timestamp | None = None, recent: int = RECENT_DAYS) -> dict[str, np.ndarray]:
    """Mặt nạ boolean theo hàng của `g` (một cặp, đã sắp theo ngày).

    all: mọi phiên; is: trong mẫu; oos: ngoài mẫu ĐẾN hết phiên đóng băng (nếu có dữ liệu mới); new: sau phiên đóng băng; recent: N phiên cuối."""
    d = pd.to_datetime(g["date"]).to_numpy()
    n = len(g)
    is_oos = g["is_oos"].to_numpy(bool)
    after = (d > np.datetime64(frozen_last)) if frozen_last is not None else np.zeros(n, bool)
    rec = np.zeros(n, bool)
    rec[max(0, n - recent):] = True
    return {"all": np.ones(n, bool), "is": ~is_oos, "oos": is_oos & ~after, "new": after & is_oos, "recent": rec}


# ------------------------------------------------------------------ danh sách lệnh
def trade_list(g: pd.DataFrame, frozen_last: pd.Timestamp | None = None) -> list[dict]:
    """Từng lệnh của MỘT cặp: (vào, ra, hướng, số phiên, lãi lỗ gộp/phí/ròng theo vốn gộp).

    Lợi suất của vị thế vào cuối ngày s được hưởng ở các ngày s+1..e; phí vào tính ở s, phí ra tính ở e (kể cả phí cân bằng lại giữa chừng).
    Lệnh còn mở ở phiên cuối: `open=True`, chưa có phí ra. Giai đoạn của lệnh theo NGÀY VÀO. Tổng lãi lỗ ròng của các lệnh bằng
    tổng lãi lỗ ròng của cặp (vị thế chỉ đổi qua 0, không đổi chiều trực tiếp)."""
    g = g.reset_index(drop=True)
    pos, dates = g["pos"].to_numpy(float), pd.to_datetime(g["date"])
    gross, cost, z = g["gross"].to_numpy(float), g["cost"].to_numpy(float), g["z"].to_numpy(float)
    borrow = g["borrow"].to_numpy(float) if "borrow" in g else np.zeros(len(g))
    masks = seg_masks(g, frozen_last)
    out = []
    for k, (s, e, side) in enumerate(episodes(pos), 1):
        closed = bool(pos[e] != side)
        gr = float(gross[s + 1:e + 1].sum())
        co = float(cost[s:e + 1].sum() + borrow[s + 1:e + 1].sum())      # phí vào ở s ... phí ra ở e (nếu đã đóng); đổi chiều trực tiếp không xảy ra
        seg = "is" if masks["is"][s] else "new" if masks["new"][s] else "oos"
        out.append({"n": k, "side": SIDE[side], "entry": dates.iloc[s].strftime("%Y-%m-%d"), "entry_z": _f(z[s]),
                    "exit": dates.iloc[e].strftime("%Y-%m-%d") if closed else None, "exit_z": _f(z[e]) if closed else None,
                    "days": int(e - s), "gross": gr, "cost": co, "net": gr - co, "open": not closed, "seg": seg})
    return out


def _f(v) -> float | None:
    return float(v) if np.isfinite(v) else None


def trade_stats(trades: list[dict]) -> dict:
    """Thống kê các lệnh ĐÃ ĐÓNG (lệnh còn mở chỉ được đếm riêng, vì chưa có kết quả cuối)."""
    cl = [t for t in trades if not t["open"]]
    net = np.array([t["net"] for t in cl], float)
    win, los = net[net > 0], net[net < 0]
    return {"n": len(cl), "n_open": len(trades) - len(cl), "win_rate": float((net > 0).mean()) if len(net) else None,
            "avg_win": float(win.mean()) if len(win) else None, "avg_loss": float(los.mean()) if len(los) else None,
            "profit_factor": float(win.sum() / -los.sum()) if len(los) and len(win) else None,
            "expectancy": float(net.mean()) if len(net) else None,
            "avg_days": float(np.mean([t["days"] for t in cl])) if cl else None,
            "best": float(net.max()) if len(net) else None, "worst": float(net.min()) if len(net) else None}


# ------------------------------------------------------------------ chỉ số theo giai đoạn
def seg_summary(g: pd.DataFrame, mask: np.ndarray) -> dict | None:
    """Chỉ số của một đoạn (dùng đúng `pnl.bt_summary` của nghiên cứu). None nếu đoạn rỗng."""
    d = g.loc[mask]
    if len(d) == 0:
        return None
    if "cost_rebal" not in d:
        d = d.assign(cost_rebal=0.0)
    s = bt_summary(d)
    s.update({"n_days": int(len(d)), "total_gross": float(d["gross"].sum()), "first": pd.Timestamp(d["date"].iloc[0]).strftime("%Y-%m-%d"),
              "last": pd.Timestamp(d["date"].iloc[-1]).strftime("%Y-%m-%d")})
    s["calmar"] = float(s["total_net"] / -s["max_dd"]) if s["max_dd"] < 0 else None
    return s


def pair_report(g: pd.DataFrame, frozen_last: pd.Timestamp | None = None) -> dict:
    """Mọi thứ cần để vẽ một cặp một phương pháp: chỉ số, lệnh, đường vốn, sụt giảm, bảng theo tháng."""
    g = g.sort_values("date").reset_index(drop=True)
    masks = seg_masks(g, frozen_last)
    trades = trade_list(g, frozen_last)
    segs = {k: seg_summary(g, m) for k, m in masks.items()}
    tstats = {"all": trade_stats(trades)}
    for k in ("is", "oos", "new"):
        tstats[k] = trade_stats([t for t in trades if t["seg"] == k])
    # "60 phiên gần nhất": lệnh có ngày vào nằm trong 60 phiên cuối
    cut = pd.Timestamp(g["date"].iloc[max(0, len(g) - RECENT_DAYS)]).strftime("%Y-%m-%d")
    tstats["recent"] = trade_stats([t for t in trades if t["entry"] >= cut])
    cum = np.cumsum(np.nan_to_num(g["net"].to_numpy(float)))
    dd = cum - np.maximum.accumulate(cum)
    return {"dates": [pd.Timestamp(x).strftime("%Y-%m-%d") for x in g["date"]], "cum": (100 * cum).tolist(), "dd": (100 * dd).tolist(),
            "z": [None if not np.isfinite(v) else float(v) for v in g["z"]], "pos": g["pos"].astype(float).tolist(),
            "segs": segs, "trades": trades, "tstats": tstats, "monthly": monthly(g), "dd_info": drawdown_info(g["date"], dd)}


def monthly(g: pd.DataFrame) -> dict:
    """Lãi lỗ ròng (% vốn gộp) theo năm và tháng: {năm: {"m": [12 giá trị hoặc None], "total": tổng}}."""
    d = pd.to_datetime(g["date"])
    s = pd.Series(np.nan_to_num(g["net"].to_numpy(float)), index=d)
    out = {}
    for (y, m), v in s.groupby([s.index.year, s.index.month]).sum().items():
        row = out.setdefault(int(y), {"m": [None] * 12, "total": 0.0})
        row["m"][int(m) - 1] = float(100 * v)
        row["total"] += float(100 * v)
    return out


def drawdown_info(dates, dd: np.ndarray) -> dict:
    """`dd`: sụt giảm của lãi lỗ cộng dồn, dạng phân số (≤ 0). Trả sụt giảm hiện tại và sâu nhất theo điểm phần trăm, cùng số phiên
    dài nhất liên tiếp chưa lập đỉnh mới."""
    d = [pd.Timestamp(x).strftime("%Y-%m-%d") for x in dates]
    if not len(dd):
        return {"current": 0.0, "max": 0.0, "max_date": None, "longest_days": 0}
    longest = cur = 0
    for v in dd:
        cur = cur + 1 if v < -1e-12 else 0
        longest = max(longest, cur)
    i = int(np.argmin(dd))
    return {"current": float(100 * dd[-1]), "max": float(100 * dd[i]), "max_date": d[i], "longest_days": int(longest)}


# ------------------------------------------------------------------ mọi cặp
def pairs_table(df: pd.DataFrame, frozen_last: pd.Timestamp | None = None) -> pd.DataFrame:
    """Mỗi cặp một dòng: Sharpe ròng theo giai đoạn, số lệnh vào trong giai đoạn, sụt giảm tối đa ngoài mẫu."""
    rows = []
    for p, g in df.groupby("pair", sort=True):
        g = g.sort_values("date").reset_index(drop=True)
        m = seg_masks(g, frozen_last)
        r = {"pair": p}
        for k, _ in SEGMENTS:
            s = seg_summary(g, m[k])
            r[f"sharpe_{k}"] = s["sharpe_net"] if s else np.nan
            r[f"trades_{k}"] = s["n_trades"] if s else 0
            r[f"net_{k}"] = 100 * s["total_net"] if s else np.nan
        r["mdd_oos"] = 100 * (seg_summary(g, m["oos"]) or {"max_dd": np.nan})["max_dd"]
        rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ tính lại với dữ liệu mới
def estimators(space: str, ml_chosen: dict | None = None) -> dict:
    est = {"0a": lambda y, x, n, p: E.ols_static(y, x, n, space),
           "0b": lambda y, x, n, p: E.ols_rolling(y, x, space=space),
           "1": lambda y, x, n, p: E.kalman(y, x, E.kalman_scales(y, x, n, space), space=space)[["beta", "alpha"]]}
    if ml_chosen is not None:
        est["3"] = MB.make_estimator(ml_chosen, space)
    return est


def recompute(close: pd.DataFrame, pairs: list[tuple[str, str]], space: str, ml_model: str | None, methods: list[str] | None = None,
              progress=lambda s: None) -> dict[str, pd.DataFrame]:
    """Chạy lại các nhánh trên `close` (đã nối phiên mới) bằng đúng hàm của pipeline nghiên cứu (như notebook 02 và 04).

    ML-β cần `ml_model` (mô hình đã chốt ở notebook 04); None thì bỏ ML-β. Trả {phương pháp: bảng P&L như file nhánh}."""
    methods = [m for m in (methods or METHODS) if m in METHODS]
    n_is = n_in_sample(close.index)
    chosen = None
    if "3" in methods and ml_model:
        progress("ML-β: dựng bộ dữ liệu và huấn luyện cuốn chiếu (chậm nhất)...")
        chosen = MB.walkforward_beta(MB.build_beta_dataset(close, pairs, space, n_is), ml_model)
    est = estimators(space, chosen)
    out = {}
    for m in methods:
        if m not in est:
            continue
        progress(f"Chạy nhánh {NAMES[m]}...")
        out[m], _ = run_branch(close, pairs, est[m], space)
    return out


def compare_with_frozen(fresh: pd.DataFrame, frozen: pd.DataFrame, frozen_last: pd.Timestamp, skip_last: int = 2) -> dict:
    """So kết quả tính lại với file nhánh đóng băng trên các ngày trùng. Bỏ `skip_last` phiên cuối của bản đóng băng, vì pipeline
    nghiên cứu ép vị thế về 0 ở phiên cuối dữ liệu (xem src/live.py). Khớp nghĩa là dữ liệu mới KHÔNG làm đổi lịch sử."""
    a = fresh.set_index(["pair", "date"])["net"]
    b = frozen.set_index(["pair", "date"])["net"]
    dates = np.sort(frozen["date"].unique())
    cut = dates[-skip_last - 1] if len(dates) > skip_last else dates[0]
    idx = a.index.intersection(b.index)
    idx = idx[[d <= cut for _, d in idx]]
    diff = (a.loc[idx] - b.loc[idx]).abs()
    mx = float(diff.max()) if len(diff) else float("nan")
    return {"n_rows": int(len(idx)), "max_abs_diff": mx, "ok": bool(np.isfinite(mx) and mx < 1e-9), "checked_until": pd.Timestamp(cut).strftime("%Y-%m-%d")}
