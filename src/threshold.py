"""Notebook 07 — tối ưu ngưỡng vào lệnh trên IS, với nhiều lớp chống khớp quá mức.

Ngưỡng chỉ tác động lên VỊ THẾ (z và β không đổi), nên mọi đường P&L theo ngưỡng được tính lại từ cột `z`
và `beta_hedge` trong file nhánh, không phải chạy lại bộ ước lượng β. Các hằng số ở đây KHÔNG thuộc `config`
(không khoá `declared_params`), nhưng notebook 07 ghi chúng ra `threshold_declared.json` trước khi tính.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .data import pair_frame
from .pnl import positions_from_z, run_true_pnl, sharpe
from .stats import stationary_indices

ENTRY_GRID = tuple(float(x) for x in np.round(np.arange(1.0, 3.0001, 0.25), 2))   # 1.00 … 3.00, bước 0.25
MIN_TRADES_IS = 15       # số lệnh IS tối thiểu (trung bình các nhánh) để một ngưỡng được xét
WF_MIN_TRADES = 8        # số lệnh tối thiểu trong cửa sổ huấn luyện của walk-forward
SMOOTH_WINDOW = 3        # làm mượt Sharpe qua 3 ngưỡng liền kề (chọn vùng phẳng, không chọn đỉnh nhọn)
RC_ALPHA = 0.10          # ngưỡng p của Reality Check để chấp nhận ngưỡng tối ưu (1 cặp, ít lệnh → sức mạnh thấp)


def _prep(d_pair: pd.DataFrame, close: pd.DataFrame, pair: str):
    a, b = pair.split("-")
    f = pair_frame(close, a, b).loc[d_pair["date"]]
    beta = pd.Series(d_pair["beta_hedge"].to_numpy(), index=f.index)
    return f, d_pair["z"].to_numpy(), beta, (beta.shift(-1) > 0).fillna(False).to_numpy()


def pair_result(d_pair: pd.DataFrame, close: pd.DataFrame, pair: str, entry: float, exit_: float = C.EXIT_Z,
                fee: float = C.FEE) -> pd.DataFrame:
    """P&L đầy đủ (pos, gross, cost, net, ...) của một cặp ở một ngưỡng; dùng cho `bt_summary`."""
    f, z, beta, can = _prep(d_pair, close, pair)
    pos, _ = positions_from_z(z, can, entry, exit_)
    return run_true_pnl(f["y"], f["x"], pos, beta, fee)


def pair_nets(d_pair: pd.DataFrame, close: pd.DataFrame, pair: str, entries=ENTRY_GRID, exit_: float = C.EXIT_Z,
              fee: float = C.FEE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tính lại P&L ròng/ngày và vị thế cho từng ngưỡng vào lệnh. `d_pair` = các dòng của một cặp trong file nhánh."""
    f, z, beta, can = _prep(d_pair, close, pair)
    nets, poss = {}, {}
    for e in entries:
        pos, _ = positions_from_z(z, can, e, exit_)
        nets[e] = run_true_pnl(f["y"], f["x"], pos, beta, fee)["net"].to_numpy()
        poss[e] = pos
    return pd.DataFrame(nets, index=f.index), pd.DataFrame(poss, index=f.index)


def n_entries(pos: pd.DataFrame, mask) -> pd.Series:
    """Số lần vào lệnh theo ngưỡng trong vùng `mask`."""
    p = pos[mask]
    return ((p != 0) & (p.shift(1).fillna(0) == 0)).sum()


def mean_entries(pos, mask) -> pd.Series:
    """Số lần vào lệnh trung bình qua nhiều bảng vị thế (một bảng hoặc danh sách bảng, vd mỗi nhánh một bảng)."""
    ps = [pos] if isinstance(pos, pd.DataFrame) else list(pos)
    return sum(n_entries(p, mask) for p in ps) / len(ps)


def sharpe_cols(net: pd.DataFrame, mask) -> pd.Series:
    return net[mask].apply(sharpe)


def select_threshold(sh: pd.Series, trades: pd.Series, min_trades: int = MIN_TRADES_IS, standard: float = C.ENTRY_Z,
                     window: int = SMOOTH_WINDOW) -> tuple[float, pd.Series, str]:
    """Chọn ngưỡng có Sharpe đã LÀM MƯỢT cao nhất trong các ngưỡng đủ số lệnh; hoà thì lấy ngưỡng gần chuẩn nhất.
    Trả về (ngưỡng, đường làm mượt, ghi chú)."""
    sm = sh.rolling(window, center=True, min_periods=1).mean()
    ok = trades >= min_trades
    if not ok.any():
        return standard, sm, f"không ngưỡng nào đạt {min_trades} lệnh -> giữ ngưỡng chuẩn"
    cand = sm[ok]
    ties = cand[cand >= cand.max() - 1e-9].index
    return float(min(ties, key=lambda e: abs(e - standard))), sm, ""


def is_interior(k: float, trades: pd.Series, min_trades: int = MIN_TRADES_IS) -> bool:
    """k có nằm BÊN TRONG tập ngưỡng đủ số lệnh không (không phải ngưỡng nhỏ nhất/lớn nhất đủ lệnh)?
    Đường cong đơn điệu theo ngưỡng thường chỉ phản ánh chi phí giảm khi ít lệnh: tối ưu nằm ở biên, không phải cực trị."""
    ok = trades[trades >= min_trades].index
    return bool(len(ok) >= 3 and ok.min() < k < ok.max())


def walk_forward(net: pd.DataFrame, pos, is_mask, standard: float = C.ENTRY_Z,
                 min_trades: int = WF_MIN_TRADES) -> pd.DataFrame:
    """Chọn ngưỡng lại mỗi năm (cửa sổ mở rộng): năm Y dùng ngưỡng chọn từ các năm TRƯỚC Y trong IS.
    Trả về bảng theo ngày: wf (P&L của đường chọn), std (ngưỡng chuẩn), k (ngưỡng đã chọn). Bỏ năm đầu (chưa có lịch sử).
    Xấp xỉ: lấy P&L của đường liên tục tại ngưỡng đã chọn (bỏ qua chi phí chuyển ngưỡng giữa hai năm)."""
    idx, is_mask = net.index, np.asarray(is_mask, bool)
    years = sorted(set(idx[is_mask].year))
    out = []
    for y in years[1:]:
        train, test = is_mask & (idx.year < y), is_mask & (idx.year == y)
        k, _, _ = select_threshold(sharpe_cols(net, train), mean_entries(pos, train), min_trades, standard)
        out.append(pd.DataFrame({"wf": net.loc[test, k], "std": net.loc[test, standard], "k": k}, index=idx[test]))
    return pd.concat(out)


def reality_check(net: pd.DataFrame, bench: float, B: int = C.N_BOOT, mean_block: int = C.BOOT_BLOCK,
                  seed: int = C.SEED) -> dict:
    """Reality Check (White, 2000) có studentize: H0 = KHÔNG ngưỡng nào trong lưới hơn ngưỡng chuẩn `bench`.
    Thống kê = max_k t_k, t_k = trung bình(d_k)·√T / độ lệch chuẩn(d_k), d_k = P&L_k − P&L_chuẩn;
    phân phối null bằng stationary bootstrap có trừ trung bình mẫu. p nhỏ = có ngưỡng hơn chuẩn kể cả sau khi tính việc đã dò cả lưới."""
    d = net.drop(columns=[bench]).sub(net[bench], axis=0)
    d = d.loc[:, d.std() > 1e-12]
    if d.shape[1] == 0:
        return {"V": np.nan, "p": 1.0, "best": None, "t": pd.Series(dtype=float)}
    X, T = d.to_numpy(), len(d)
    mu, sd = X.mean(0), X.std(0, ddof=1)
    t_obs = mu * np.sqrt(T) / sd
    idx = stationary_indices(T, B, mean_block, np.random.default_rng(seed))
    vmax = np.empty(B)
    for i in range(B):
        xb = X[idx[i]]
        s = xb.std(0, ddof=1)
        vmax[i] = np.max(np.where(s > 1e-12, (xb.mean(0) - mu) * np.sqrt(T) / np.where(s > 1e-12, s, 1), -np.inf))
    V = float(t_obs.max())
    return {"V": V, "p": float((vmax >= V).mean()), "best": d.columns[int(t_obs.argmax())], "t": pd.Series(t_obs, index=d.columns)}
