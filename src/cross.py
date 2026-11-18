"""Notebook 06 — gộp kết quả nhiều study (universe), biến điều tiết (độ trôi β, half-life) và so sánh theo nhóm cặp."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import compare as CP
from . import config as C
from . import data, studies
from .io_utils import read_json


def available_modes() -> list[str]:
    """Các study đã chạy xong notebook 05 (có final_conclusion.json)."""
    root = C.ROOT / "outputs"
    return sorted(p.name for p in root.glob("*") if (p / "final_conclusion.json").exists()) if root.exists() else []


def pair_moderators(close: pd.DataFrame, pairs: list[tuple[str, str]], n_is: int, win: int = 250) -> pd.DataFrame:
    """Đặc trưng của cặp tính CHỈ trên IS:
    beta_cv    = std của β OLS trượt `win` phiên / |β OLS toàn IS|   (độ trôi của hedge ratio);
    half_life  = −ln2/ln(φ), φ = hệ số AR(1) của phần dư OLS toàn IS (tốc độ hồi quy, đơn vị phiên; NaN nếu φ ≥ 1)."""
    rows = {}
    for a, b in pairs:
        d = close[[a, b]].iloc[:n_is].dropna()
        y, x = d[a], d[b]
        beta, alpha = np.polyfit(x, y, 1)
        roll = (y.rolling(win).cov(x) / x.rolling(win).var()).dropna()
        res = (y - alpha - beta * x).to_numpy()
        phi = float(np.corrcoef(res[:-1], res[1:])[0, 1])
        rows[f"{a}-{b}"] = {"beta_is": beta, "beta_cv": float(roll.std() / abs(beta)) if len(roll) > 5 else np.nan,
                            "half_life": float(-np.log(2) / np.log(phi)) if 0 < phi < 1 else np.nan}
    return pd.DataFrame(rows).T


def load_study(mode: str) -> pd.DataFrame:
    """Một dòng/cặp: p-value Engle–Granger (IS), biến điều tiết, Sharpe ròng và Max Drawdown OOS của 5 nhánh."""
    out = C.out_dir(mode)
    dfs, _ = CP.load_branches(out)
    close = data.load_close(mode)
    n_is = data.n_in_sample(close.index)
    ct = pd.read_csv(out / "coint_table.csv").set_index("pair")
    main = read_json(out / "main_pair.json")["pair"]
    sh, dd = CP.metric_table(dfs, "sharpe_net"), CP.metric_table(dfs, "max_dd")
    mod = pair_moderators(close, list(zip(ct["sym_y"], ct["sym_x"])), n_is)
    mod.index = ct.index
    tbl = pd.concat([ct[["p_value", "p_bh"]], mod, sh.add_prefix("sh_"), dd.add_prefix("dd_")], axis=1)
    tbl.insert(0, "mode", mode)
    tbl["is_main"] = tbl.index == main
    return tbl


def pool(modes: list[str]) -> pd.DataFrame:
    studies.check_disjoint(modes)
    return pd.concat([load_study(m) for m in modes])
