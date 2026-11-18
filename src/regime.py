"""Công cụ cho notebook 08: Sharpe mẫu trong có thật sự khác Sharpe mẫu ngoài không?

Chỉ MÔ TẢ. Phân tích này được làm SAU khi đã xem mẫu ngoài, nên không được dùng để đổi bất kỳ lựa chọn nào của nghiên cứu.
Mọi hàm nhận chuỗi lãi lỗ ròng theo ngày (cùng định nghĩa với `pnl.sharpe`: năm hoá bằng √252, độ lệch chuẩn ddof=1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .pnl import sharpe
from .stats import stationary_indices

ANN = 252


def valid_start(z: pd.Series) -> int:
    """Chỉ số phiên đầu tiên có z (hết giai đoạn khởi động); trước đó lãi lỗ luôn bằng 0 và không mang thông tin."""
    ok = np.flatnonzero(np.isfinite(np.asarray(z, float)))
    return int(ok[0]) if len(ok) else len(z)


def yearly_sharpe(net: pd.Series) -> pd.DataFrame:
    """Sharpe ròng và tổng lãi lỗ theo năm dương lịch. `net` có chỉ số ngày."""
    g = net.groupby(net.index.year)
    return pd.DataFrame({"n": g.size(), "sharpe": g.apply(lambda s: sharpe(s.to_numpy())), "total_pct": 100 * g.sum()})


def rolling_sharpe(net: pd.Series, window: int) -> pd.Series:
    """Sharpe năm hoá của mọi cửa sổ `window` phiên liên tiếp; chỉ số là ngày cuối cửa sổ. Các cửa sổ chồng lấn nhau."""
    r = net.rolling(window)
    sd = r.std(ddof=1)
    out = r.mean() / sd * np.sqrt(ANN)
    return out.where(sd > 0).dropna()


def block_sharpes(net: pd.Series, window: int) -> pd.Series:
    """Sharpe của các khối KHÔNG chồng lấn dài `window` phiên, đếm lùi từ cuối chuỗi (không vứt phần cuối)."""
    n = len(net)
    k = n // window
    starts = [n - (i + 1) * window for i in range(k)][::-1]
    return pd.Series([sharpe(net.iloc[s:s + window].to_numpy()) for s in starts], index=[net.index[s + window - 1] for s in starts])


def se_sharpe_iid(sr_ann: float, n: int, ann: int = ANN) -> float:
    """Sai số chuẩn xấp xỉ của Sharpe năm hoá nếu lợi suất độc lập, cùng phân phối chuẩn: √(ann·(1 + SR_ngày²/2)/n)."""
    sr_d = sr_ann / np.sqrt(ann)
    return float(np.sqrt(ann * (1 + 0.5 * sr_d ** 2) / n))


def se_sharpe_bootstrap(r, B: int = 1000, mean_block: int = 10, seed: int = 42) -> float:
    """Sai số chuẩn của Sharpe bằng stationary bootstrap (giữ tự tương quan ngắn hạn, không giả định chuẩn)."""
    r = np.asarray(r, float)
    idx = stationary_indices(len(r), B, mean_block, np.random.default_rng(seed))
    return float(np.std([sharpe(r[i]) for i in idx], ddof=1))


def percentile_of(dist, x: float) -> dict:
    """Vị trí của x trong phân phối: tỷ lệ giá trị ≤ x và ≥ x (hai phía), cùng min, trung vị, max."""
    d = np.asarray(dist, float)
    d = d[np.isfinite(d)]
    return {"n": int(len(d)), "share_le": float((d <= x).mean()), "share_ge": float((d >= x).mean()),
            "within_range": bool(d.min() <= x <= d.max()), "min": float(d.min()), "median": float(np.median(d)), "max": float(d.max())}


def z_difference(sr_a: float, n_a: int, sr_b: float, n_b: int) -> dict:
    """Thống kê z cho chênh lệch hai Sharpe độc lập theo sai số chuẩn iid; p hai phía theo phân phối chuẩn."""
    from math import erf, sqrt
    se = float(np.sqrt(se_sharpe_iid(sr_a, n_a) ** 2 + se_sharpe_iid(sr_b, n_b) ** 2))
    z = (sr_a - sr_b) / se
    return {"diff": float(sr_a - sr_b), "se": se, "z": float(z), "p_two_sided": float(1 - erf(abs(z) / sqrt(2)))}


def split_is_oos(g: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """g: một cặp, một phương pháp, chỉ số ngày, cột net/z/is_oos. Trả (lãi lỗ ròng mẫu trong từ phiên có z, lãi lỗ ròng mẫu ngoài)."""
    isg = g[~g["is_oos"].astype(bool)]
    return isg["net"].iloc[valid_start(isg["z"]):], g.loc[g["is_oos"].astype(bool), "net"]


def count_trades(pos: pd.Series) -> pd.Series:
    """Số lệnh mở theo năm: chuyển từ 0 sang ±1 (hoặc đổi chiều)."""
    p = pos.to_numpy()
    start = np.r_[p[0] != 0, (p[1:] != 0) & (p[1:] != p[:-1])]
    return pd.Series(start, index=pos.index).groupby(pos.index.year).sum().astype(int)
