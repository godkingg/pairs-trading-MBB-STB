"""Tín hiệu z, vị thế, P&L THẬT theo số cổ phiếu từng chân (có phí từng chân, cân bằng lại, phí vay)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def zscore(spread: pd.Series, window: int = C.Z_WINDOW) -> pd.Series:
    return (spread - spread.rolling(window).mean()) / spread.rolling(window).std()


def positions_from_z(z, can_open, entry: float = C.ENTRY_Z, exit_: float = C.EXIT_Z):
    """pos=+1: long spread (mua Y, bán β·X); −1: ngược lại.
    Vào +1 khi z < −entry, vào −1 khi z > +entry. Thoát khi z quay về trung bình: vị thế +1 thoát khi z ≥ −exit_,
    vị thế −1 thoát khi z ≤ +exit_ (exit_ = 0: thoát khi z cắt qua 0; tính cả trường hợp z vượt qua 0 một mạch).
    `can_open[t]` = β dùng để giữ lệnh (β_{t+1}) > 0; nếu không: không mở, và đang giữ thì thoát.
    Trả về (pos, blocked) — blocked = số lần tín hiệu vào lệnh bị chặn do β ≤ 0."""
    z, can = np.asarray(z, float), np.asarray(can_open, bool)
    pos, p, blocked = np.zeros(len(z)), 0, 0
    for t, zt in enumerate(z):
        if np.isnan(zt):
            p = 0
        elif p == 0:
            if zt < -entry or zt > entry:
                if can[t]:
                    p = 1 if zt < 0 else -1
                else:
                    blocked += 1
        elif not can[t] or (p == 1 and zt >= -exit_) or (p == -1 and zt <= exit_):
            p = 0
        pos[t] = p
    return pos, blocked


def long_only_positions(z, entry: float = C.ENTRY_Z, exit_: float = C.EXIT_Z, min_hold: int = C.L2_MIN_HOLD):
    """Tầng L2 (không bán khống): +1 giữ Y khi z<−entry, −1 giữ X khi z>entry, 0 tiền mặt.
    Thoát khi z quay về trung bình (như `positions_from_z`), nhưng không bán trước `min_hold` phiên kể từ phiên mua (ràng buộc T+)."""
    z = np.asarray(z, float)
    pos, p, held = np.zeros(len(z)), 0, 0
    for t, zt in enumerate(z):
        if np.isnan(zt):
            p, held = 0, 0
        elif p == 0:
            if zt < -entry:
                p, held = 1, 0
            elif zt > entry:
                p, held = -1, 0
        else:
            held += 1
            if held >= min_hold and ((p == 1 and zt >= -exit_) or (p == -1 and zt <= exit_)):
                p = 0
        pos[t] = p
    return pos


def run_true_pnl(y: pd.Series, x: pd.Series, pos, beta: pd.Series, fee: float = C.FEE,
                 rebalance_tol: float = 0.0, borrow_rate: float = 0.0) -> pd.DataFrame:
    """P&L thật theo số cổ phiếu, chuẩn hoá theo vốn gộp G(t−1) = Y(t−1) + |β_t|·X(t−1).

    q_Y(t) = pos(t);  q_X(t) = −pos(t)·β_giữ  (β_giữ = β_{t+1}, đã biết cuối ngày t).
    `rebalance_tol`: chỉ đổi β_giữ khi lệch > tol so với β đang giữ (0 = cân bằng lại mỗi ngày).
    gross(t) = [q_Y(t−1)ΔY(t) + q_X(t−1)ΔX(t)]/G(t−1)
    cost(t)  = fee·[|Δq_Y|·Y(t) + |Δq_X|·X(t)]/G(t−1)   (phí mỗi chân, kể cả khi chỉ cân bằng lại)
    borrow(t)= rate/252·(giá trị chân bán khống ở t−1)/G(t−1)."""
    Y, X, b, pos = y.to_numpy(float), x.to_numpy(float), beta.to_numpy(float), np.asarray(pos, float)
    n = len(Y)
    qY, qX, held = np.zeros(n), np.zeros(n), np.nan
    for t in range(n):
        p = pos[t]
        if p == 0:
            held = np.nan
            continue
        bn = b[t + 1] if t + 1 < n else held
        if np.isnan(held) or p != pos[t - 1] or abs(bn / held - 1) > rebalance_tol:
            held = bn
        qY[t], qX[t] = p, -p * held
    gross, cost, crb, brw = (np.zeros(n) for _ in range(4))
    with np.errstate(invalid="ignore", divide="ignore"):
        for t in range(1, n):
            if qY[t - 1] == 0 and qY[t] == 0:
                continue
            G = Y[t - 1] + abs(b[t]) * X[t - 1]
            gross[t] = (qY[t - 1] * (Y[t] - Y[t - 1]) + qX[t - 1] * (X[t] - X[t - 1])) / G
            tx = abs(qX[t] - qX[t - 1]) * X[t]
            cost[t] = fee * (abs(qY[t] - qY[t - 1]) * Y[t] + tx) / G
            if pos[t] == pos[t - 1] != 0:
                crb[t] = fee * tx / G
            if qY[t - 1] != 0:
                short = abs(qX[t - 1]) * X[t - 1] if qY[t - 1] > 0 else abs(qY[t - 1]) * Y[t - 1]
                brw[t] = borrow_rate / 252 * short / G
    return pd.DataFrame({"beta_hedge": b, "pos": pos, "gross": gross, "cost": cost,
                         "net": gross - cost - brw, "cost_rebal": crb, "borrow": brw}, index=y.index)


def long_only_pnl(y: pd.Series, x: pd.Series, pos_lo, fee: float = C.FEE) -> pd.Series:
    """Lợi suất ròng/ngày của chiến lược dài-hạn-only (100% vốn vào 1 mã khi có tín hiệu)."""
    ry, rx = y.pct_change(fill_method=None).to_numpy(), x.pct_change(fill_method=None).to_numpy()
    p = np.asarray(pos_lo, float)
    prev = np.r_[0.0, p[:-1]]
    ret = np.where(prev == 1, ry, np.where(prev == -1, rx, 0.0))
    iy, ix = (p == 1).astype(float), (p == -1).astype(float)
    turn = np.abs(np.diff(iy, prepend=0.0)) + np.abs(np.diff(ix, prepend=0.0))
    return pd.Series(np.nan_to_num(ret) - fee * turn, index=y.index)


def episodes(pos) -> list[tuple[int, int, int]]:
    """(start, end, side): vị thế quyết định cuối ngày start, giữ qua lợi suất các ngày start+1..end."""
    out, p = [], np.asarray(pos)
    t = 0
    while t < len(p):
        if p[t] != 0:
            s, side = t, p[t]
            while t < len(p) and p[t] == side:
                t += 1
            out.append((s, min(t, len(p) - 1), int(side)))
        else:
            t += 1
    return out


def sharpe(r, ann: int = 252) -> float:
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    if len(r) < 2 or r.std(ddof=1) == 0:
        return 0.0
    return float(r.mean() / r.std(ddof=1) * np.sqrt(ann))


def max_drawdown(r) -> float:
    c = np.cumsum(np.nan_to_num(np.asarray(r, float)))
    return float((c - np.maximum.accumulate(c)).min()) if len(c) else 0.0


def bt_summary(df: pd.DataFrame) -> dict:
    """Tóm tắt một đoạn P&L (df có cột pos, gross, cost, net, cost_rebal)."""
    pos = df["pos"].to_numpy()
    entries = int(((pos != 0) & (np.r_[0, pos[:-1]] == 0)).sum())
    act = df.loc[np.r_[0, pos[:-1]] != 0, "net"]
    cost = float(df["cost"].sum())
    return {"sharpe_gross": sharpe(df["gross"]), "sharpe_net": sharpe(df["net"]), "n_trades": entries,
            "total_net": float(df["net"].sum()), "total_cost": cost,
            "rebal_cost_share": float(df["cost_rebal"].sum() / cost) if cost > 0 else 0.0,
            "max_dd": max_drawdown(df["net"]), "hit_rate": float((act > 0).mean()) if len(act) else np.nan,
            "days_in_market": float((pos != 0).mean())}
