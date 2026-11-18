import numpy as np
import pandas as pd

from src import config as C
from src.pnl import (episodes, long_only_positions, positions_from_z, run_true_pnl, sharpe, zscore)
from tests.helpers import toy_close


def _setup(beta=0.5, alpha=5.0):
    c = toy_close()
    y, x = c["CTG"], c["STB"]
    spread = y - alpha - beta * x
    z = zscore(spread)
    z.iloc[:80] = np.nan
    pos, _ = positions_from_z(z.to_numpy(), np.ones(len(z), bool))
    return y, x, spread, pos, pd.Series(beta, index=y.index)


def test_equivalence_constant_beta_with_fees():
    """(a) β cố định: P&L thật × G(t−1) == spread.diff() cách cũ, kể cả phí."""
    beta, fee = 0.5, C.FEE
    y, x, spread, pos, b = _setup(beta)
    res = run_true_pnl(y, x, pos, b, fee=fee)
    G = (y + beta * x).shift(1)
    p = pd.Series(pos, index=y.index)
    legacy_gross = p.shift(1) * spread.diff()
    dpos = p.diff().abs()
    dpos.iloc[0] = abs(p.iloc[0])
    legacy_cost = fee * dpos * (y + beta * x)
    ok = legacy_gross.notna().to_numpy()
    assert np.allclose((res["gross"] * G).to_numpy()[ok], legacy_gross.to_numpy()[ok], atol=1e-9)
    assert np.allclose((res["cost"] * G).to_numpy()[ok], legacy_cost.to_numpy()[ok], atol=1e-9)
    assert res["cost"].sum() > 0 and (pos != 0).any()


def test_no_position_no_pnl():
    y, x, _, _, b = _setup()
    res = run_true_pnl(y, x, np.zeros(len(y)), b)
    assert (res[["gross", "cost", "net"]] == 0).all().all()


def test_rebalance_cost_only_when_beta_moves():
    """(d) β đổi khi đang giữ → có phí chân X; β hằng → không có phí cân bằng lại."""
    y, x, _, pos, b = _setup()
    assert run_true_pnl(y, x, pos, b)["cost_rebal"].sum() == 0
    b2 = b * (1 + 0.05 * np.sin(np.arange(len(b)) / 5))
    r = run_true_pnl(y, x, pos, b2)
    assert r["cost_rebal"].sum() > 0
    big = run_true_pnl(y, x, pos, b2, rebalance_tol=10.0)  # ngưỡng cực lớn: không bao giờ cân bằng lại
    assert big["cost_rebal"].sum() == 0 and big["cost"].sum() <= r["cost"].sum()


def test_borrow_cost():
    y, x, _, pos, b = _setup()
    r0, r6 = run_true_pnl(y, x, pos, b, borrow_rate=0.0), run_true_pnl(y, x, pos, b, borrow_rate=0.06)
    assert r6["borrow"].sum() > 0 and r6["net"].sum() < r0["net"].sum()


def test_positions_rules():
    z = np.array([0, -2, -1, -0.6, -0.4, 0, 2, 1, 0.3, 0.0])
    pos, blocked = positions_from_z(z, np.ones(len(z), bool), entry=1.5, exit_=0.5)
    assert list(pos) == [0, 1, 1, 1, 0, 0, -1, -1, 0, 0] and blocked == 0
    can = np.array([1, 0, 1, 1, 1, 1, 1, 1, 1, 1], bool)  # tín hiệu vào lệnh ngày 1 bị chặn (β ≤ 0)
    pos2, blocked2 = positions_from_z(z, can, entry=1.5, exit_=0.5)
    assert pos2[1] == 0 and blocked2 == 1


def test_default_framework_entry2_exit_at_zero():
    """Khung chuẩn: vào ở |z| > 2, thoát khi z cắt qua 0 (kể cả khi vượt 0 một mạch)."""
    assert (C.ENTRY_Z, C.EXIT_Z) == (2.0, 0.0)
    ok = np.ones(6, bool)
    assert list(positions_from_z([-2.5, -1, 0.1, 2.5, 1, -0.2], ok)[0]) == [1, 1, 0, -1, -1, 0]
    assert list(positions_from_z([-1.9, -2.0, -2.1, -0.5], np.ones(4, bool))[0]) == [0, 0, 1, 1]   # đúng 2.0 chưa vào lệnh
    assert list(positions_from_z([-2.5, 1.0, 1.0], np.ones(3, bool))[0]) == [1, 0, 0]               # vượt 0 một mạch: thoát ngay


def test_long_only_min_hold_and_episodes():
    z = np.array([0, -2, -0.1, -0.1, -0.1, 0, 2, 0.1, 0.1, 0.1])
    p = long_only_positions(z, entry=1.5, exit_=0.5, min_hold=3)
    assert list(p[:5]) == [0, 1, 1, 1, 0]  # ngày 2 chưa được bán (mới giữ 1 phiên)
    assert episodes(p)[0][2] == 1
    assert sharpe(np.zeros(10)) == 0.0
