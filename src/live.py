"""Tín hiệu trực tiếp (live) cho cặp chính.

Dùng ĐÚNG các hàm của pipeline nghiên cứu (`estimators`, `branches.make_signals`, `ml_beta`), chỉ khác ba điểm:

1. Thêm một hàng "ngày kế" (giá NaN) để β_{t+1} tồn tại. Pipeline gốc quyết định mở lệnh tại t bằng điều kiện
   β_{t+1} > 0, nên ở phiên cuối của dữ liệu điều kiện này luôn sai và vị thế bị ép về 0 (chỉ ảnh hưởng 1 phiên).
2. ML-β cho phép dự báo khối 20 phiên đang dở (nghiên cứu bỏ khối < 15 phiên vì cần nhãn). Dự báo chỉ dùng thông tin
   trước đầu khối, nên không nhìn trước tương lai; nhãn giả (0) chỉ đệm cho hàng kiểm tra, không bao giờ vào huấn luyện.
3. Không tính P&L: live chỉ báo trạng thái tín hiệu, không phải kết quả giao dịch.

Mọi hàm ở đây thuần (không I/O, không mạng) để kiểm thử được.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from . import estimators as E
from . import ml_beta as MB
from .branches import make_signals
from .data import n_in_sample, pair_frame

METHODS = ["0a", "0b", "1", "3"]
NAMES = {"0a": "OLS tĩnh", "0b": "OLS trượt", "1": "Kalman", "3": "ML-β"}
STATE = {1: "LONG SPREAD", -1: "SHORT SPREAD", 0: "FLAT"}


def extend(close: pd.DataFrame) -> pd.DataFrame:
    """Thêm một hàng NaN ở ngày làm việc kế tiếp."""
    nxt = close.index[-1] + pd.offsets.BDay(1)
    return close.reindex(close.index.append(pd.DatetimeIndex([nxt], name=close.index.name)))


def _kalman_with_next(y: pd.Series, x: pd.Series, n_is: int, space: str) -> pd.DataFrame:
    """Kalman prior; ở hàng ngày kế, prior = posterior của phiên cuối (bước ngẫu nhiên nên trung bình không đổi)."""
    k = E.kalman(y, x, E.kalman_scales(y, x, n_is, space), space=space)
    est = k[["beta", "alpha"]].copy()
    est.iloc[-1] = k[["post_beta", "post_alpha"]].iloc[-2].to_numpy()
    return est


def live_dataset(close: pd.DataFrame, pairs: list[tuple[str, str]], space: str, n_is: int) -> pd.DataFrame:
    """Bộ dữ liệu ML-β có khối cuối dở dang. Hàng khối dở chỉ để dự báo (nhãn giả 0, không dùng huấn luyện)."""
    ds = MB.build_beta_dataset(close, pairs, space, n_is, min_len=1)
    feats_ok = ds[MB.FEATS].notna().all(axis=1) & (ds["base"] > 0)
    partial = ds["e"] - ds["s"] < 15
    ds.loc[partial & feats_ok, ["delta", "valid"]] = [0.0, True]
    ds.loc[partial & ~feats_ok, "valid"] = False
    return ds


def compute(close: pd.DataFrame, pairs: list[tuple[str, str]], main_pair: str, space: str,
            ml_model: str | None) -> dict[str, pd.DataFrame]:
    """Trả {phương pháp: DataFrame[date, beta, beta_next, alpha, alpha_next, spread, z, pos]} cho cặp chính, trên các ngày thật.

    `close`: lịch chung của mọi mã được giữ (cùng cột với bản đóng băng). `ml_model=None` bỏ ML-β."""
    n_is = n_in_sample(close.index)
    a, b = main_pair.split("-")
    f = pair_frame(extend(close), a, b)
    y, x = f["y"], f["x"]
    est = {"0a": E.ols_static(y, x, n_is, space),
           "0b": E.ols_rolling(y, x, space=space),
           "1": _kalman_with_next(y, x, n_is, space)}
    if ml_model:
        chosen = MB.walkforward_beta(live_dataset(close, pairs, space, n_is), ml_model)
        est["3"] = MB.make_estimator(chosen, space)(y, x, n_is, main_pair)
    out = {}
    for m, e in est.items():
        spread, z, pos, _ = make_signals(y, x, e)
        d = pd.DataFrame({"beta": e["beta"], "beta_next": e["beta"].shift(-1), "alpha": e["alpha"], "alpha_next": e["alpha"].shift(-1), "spread": spread,
                          "z": z, "pos": pos}, index=y.index).iloc[:-1]
        out[m] = d
    return out


def events(pos: np.ndarray, z: np.ndarray, dates: pd.DatetimeIndex) -> list[dict]:
    """Chuyển trạng thái vị thế: LONG (0→+1), SHORT (0→−1), EXIT (±1→0). Quyết định tại giá đóng cửa ngày đó."""
    prev, out = 0.0, []
    for p, zz, d in zip(pos, z, dates):
        if p != prev:
            kind = "EXIT" if p == 0 else "LONG" if p > 0 else "SHORT"
            out.append({"date": d.strftime("%Y-%m-%d"), "type": kind, "z": None if np.isnan(zz) else float(zz)})
        prev = p
    return out


def legs(y_price: float, x_price: float, beta: float, pos: float, sym_y: str, sym_x: str) -> list[dict]:
    """Hai chân của lệnh theo β dùng hôm nay. pos=+1: mua Y, bán β·X. Tỷ trọng theo vốn gộp Y + |β|·X."""
    if pos == 0 or not np.isfinite(beta):
        return []
    gross = y_price + abs(beta) * x_price
    sy, sx = ("MUA", "BÁN") if pos > 0 else ("BÁN", "MUA")
    return [{"symbol": sym_y, "side": sy, "price": float(y_price), "weight": float(y_price / gross)},
            {"symbol": sym_x, "side": sx, "price": float(x_price), "weight": float(abs(beta) * x_price / gross)}]


def integrity(frozen: pd.DataFrame, fresh: pd.DataFrame) -> dict:
    """So giá lịch sử tải lại với bản đóng băng trên các ngày trùng: nếu nguồn điều chỉnh lại giá quá khứ
    (cổ tức, chia tách) thì kết quả IS đã khoá không còn khớp. Trả độ lệch tương đối lớn nhất."""
    cols = [c for c in frozen.columns if c in fresh.columns]
    idx = frozen.index.intersection(fresh.index)
    if not len(idx) or len(cols) < len(frozen.columns):
        return {"ok": False, "max_rel_diff": None, "n_overlap": int(len(idx)), "missing": sorted(set(frozen.columns) - set(fresh.columns))}
    rel = ((fresh.loc[idx, cols] - frozen.loc[idx, cols]).abs() / frozen.loc[idx, cols]).to_numpy()
    mx = float(np.nanmax(rel))
    return {"ok": mx < 1e-6, "max_rel_diff": mx, "n_overlap": int(len(idx)), "missing": []}


def business_days_between(a: pd.Timestamp, b: pd.Timestamp) -> int:
    """Số ngày làm việc từ a đến b (b > a); 0 nếu cùng ngày. Không biết ngày lễ nên chỉ là ước lượng."""
    return int(np.busday_count(a.date(), b.date())) if b > a else 0
