"""Xuất ra `outputs/<mode>/tables/` các số mà notebook chỉ in ra màn hình (Bảng 8, oracle, hiệu quả phòng hộ,
tóm tắt IS/OOS theo cặp, đường P&L cặp chính). Dashboard và research note đọc từ các file này.

Chỉ đọc kết quả đã có (branch_*, close, coint_table); không đổi tham số khai báo trước, không đọc lại OOS để chọn gì.
    python tools/export_research_tables.py [mode]     # mặc định: real
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from src import branches as B
from src import compare as CP
from src import config as C
from src import data
from src import ml_beta as MB
from src import threshold as TH
from src.io_utils import read_json, write_json
from src.live import METHODS, NAMES
from src.pnl import sharpe
from src.stats import sharpe_diff_bootstrap, ticker_bootstrap


def _boot(x, f=np.nanmean) -> dict:
    r = ticker_bootstrap(x, f)
    return {k: float(r[k]) for k in ("point", "lo", "hi")}


def main(mode: str = "real") -> None:
    out = C.out_dir(mode)
    tb = out / "tables"
    tb.mkdir(exist_ok=True)
    C.check_declared(mode)
    close = data.load_close(mode)
    n_is = data.n_in_sample(close.index)
    screen = pd.read_csv(out / "coint_table.csv")
    pairs = list(zip(screen["sym_y"], screen["sym_x"]))
    main_pair = read_json(out / "main_pair.json")["pair"]
    space = read_json(out / "beta_space.json")["space"]
    dfs_all, _ = CP.load_branches(out)
    dfs = {m: dfs_all[m] for m in METHODS}

    # 1) Tóm tắt theo cặp, IS và OOS, bốn phương pháp
    rows = []
    for m, d in dfs.items():
        for seg, oos in (("IS", False), ("OOS", True)):
            for p, g in CP.split(d, oos).groupby("pair"):
                s = CP.bt_summary(g)
                rows.append({"method": m, "segment": seg, "pair": p, "sharpe_gross": s["sharpe_gross"], "sharpe_net": s["sharpe_net"],
                             "pnl_gross": float(g["gross"].sum()), "pnl_cost": float(g["cost"].sum()), "pnl_net": float(g["net"].sum()),
                             "max_dd": s["max_dd"], "hit_rate": s["hit_rate"], "n_trades": s["n_trades"], "days_in_market": s["days_in_market"]})
    pd.DataFrame(rows).to_csv(tb / "pair_summary.csv", index=False)

    # 2) Đường P&L ròng tích lũy cặp chính, OOS
    eq = {m: CP.split(d[d["pair"] == main_pair], True).set_index("date")["net"].cumsum() for m, d in dfs.items()}
    pd.DataFrame(eq).rename_axis("date").to_csv(tb / "main_pair_equity_oos.csv")

    # 3) Hiệu quả phòng hộ (mẫu trong): log tỷ số tổng bình phương rủi ro dư, CI bootstrap theo mã
    ss = {b: CP.hedge_ss_from_branch(dfs[b], close, oos=False) for b in METHODS}
    he = []
    for a, b in (("1", "0b"), ("3", "0b"), ("0b", "0a")):
        r = _boot(np.log(ss[a] / ss[b]))
        he.append({"a": a, "b": b, **r, "reduction_pct": 100 * (1 - float(np.exp(r["point"])))})
    pd.DataFrame(he).to_csv(tb / "hedge_efficiency_is.csv", index=False)

    # 4) Chênh Sharpe ròng mẫu trong ML-β − OLS trượt (mô tả)
    sh_is = CP.sharpe_table(dfs, "net", oos=False)
    write_json({"ml_beta_minus_ols_rolling_is": _boot(sh_is["3"] - sh_is["0b"], np.nanmedian)}, tb / "is_sharpe_diff.json")

    # 5) ML-β: bộ dữ liệu, oracle, kiểm tra chéo Purged K-fold
    ds = MB.build_beta_dataset(close, pairs, space, n_is)
    ds_is = ds[ds["in_is"]].reset_index(drop=True)
    v = ds_is[ds_is["valid"]]
    cv, _ = MB.cv_models(ds_is)
    cv.rename(index={"simple": "ridge", "rf": "random_forest", "gb": "gradient_boosting"}).to_csv(tb / "ml_beta_cv.csv")
    gate = MB.oracle_gate(v)
    res_or, _ = B.run_branch(close, pairs, MB.make_estimator(MB.oracle_dict(ds), space))
    sh_or = CP.sharpe_table({"or": res_or, "0b": dfs["0b"]}, "net", oos=False)
    write_json({"n_is_rows": int(len(ds_is)), "n_valid_rows": int(len(v)), "valid_share": float(len(v) / len(ds_is)),
                "oracle_hedge": {"mean_log_he": float(gate["mean_log_he"]), "lo": float(gate["ci"][0]), "hi": float(gate["ci"][1])},
                "oracle_sharpe_minus_ols_rolling": _boot(sh_or["or"] - sh_or["0b"], np.nanmedian),
                "chosen_model": read_json(out / "ml_beta_choice.json")["model"]}, tb / "ml_beta_oracle.json")

    # 6) Mô tả dữ liệu và chất lượng
    dt = pd.read_csv(out / "dropped_tickers.csv", index_col=0)
    dropped = list(dt.index[~dt["keep"]])
    jt = data.jump_table(close)
    ret = close.pct_change(fill_method=None).dropna()
    write_json({"n_symbols": int(close.shape[1]), "symbols": list(close.columns), "n_pairs": len(pairs), "n_days": int(len(close)),
                "n_is": int(n_is), "n_oos": int(len(close) - n_is), "first": str(close.index[0].date()), "last": str(close.index[-1].date()),
                "is_last": str(close.index[n_is - 1].date()), "oos_first": str(close.index[n_is].date()),
                "mean_return_corr": float(ret.corr().to_numpy()[np.triu_indices(close.shape[1], 1)].mean()),
                "n_days_over_7pct": int(len(jt)), "n_days_over_7_5pct": int(jt["over_limit"].sum()),
                "dropped": dropped},
               tb / "data_summary.json")

    # 7) Phụ lục A: ngưỡng vào lệnh của cặp chính (cùng quy trình notebook 07, chỉ IS để chọn; OOS chỉ mô tả)
    entries = list(TH.ENTRY_GRID)
    nets, poss, dpair = {}, {}, {}
    for m in METHODS:
        dpair[m] = dfs[m][dfs[m]["pair"] == main_pair].reset_index(drop=True)
        nets[m], poss[m] = TH.pair_nets(dpair[m], close, main_pair, entries, C.EXIT_Z)
    mask = ~dpair[METHODS[0]]["is_oos"].to_numpy()
    blend = sum(nets[m] for m in METHODS) / len(METHODS)
    rc = TH.reality_check(blend[mask], C.ENTRY_Z)
    wf = TH.walk_forward(blend, [poss[m] for m in METHODS], mask, C.ENTRY_Z)
    ci = sharpe_diff_bootstrap(wf["wf"], wf["std"])
    tr = TH.mean_entries([poss[m] for m in METHODS], mask)
    k_star, sm, _ = TH.select_threshold(TH.sharpe_cols(blend, mask), tr)
    exit_sens = {f"{ex:g}": float(sharpe(sum(TH.pair_nets(dpair[m], close, main_pair, [C.ENTRY_Z], ex)[0][C.ENTRY_Z] for m in METHODS)[mask] / len(METHODS)))
                 for ex in (0.0, 0.25, 0.5)}
    cross = pd.read_csv(out / "threshold_is_curve_all_pairs.csv", index_col=0)
    best = cross.T.rolling(TH.SMOOTH_WINDOW, center=True, min_periods=1).mean().T.idxmax(axis=1).astype(float)
    pd.DataFrame({"entry": entries, "trades_is": tr.to_numpy(), "sharpe_is_blend": TH.sharpe_cols(blend, mask).to_numpy(),
                  "sharpe_is_smooth": sm.to_numpy(),
                  "sharpe_oos_blend": [sharpe(blend.loc[~mask, e]) for e in entries]}).to_csv(tb / "threshold_main_pair.csv", index=False)
    write_json({"k_star": float(k_star), "reality_check": {"t_max": float(rc["V"]), "at": float(rc["best"]), "p": float(rc["p"])},
                "walk_forward": {"sharpe_reselected": float(sharpe(wf["wf"])), "sharpe_standard": float(sharpe(wf["std"])),
                                 "diff": float(ci["point"]), "lo": float(ci["lo"]), "hi": float(ci["hi"]),
                                 "years": [int(y) for y in sorted(set(wf.index.year))],
                                 "chosen": {str(int(y)): float(g["k"].iloc[0]) for y, g in wf.groupby(wf.index.year)}},
                "exit_sensitivity_is": exit_sens,
                "all_pairs_best": {"median": float(best.median()), "q25": float(best.quantile(.25)), "q75": float(best.quantile(.75)),
                                   "share_equal_standard": float((best == C.ENTRY_Z).mean())}}, tb / "threshold_extras.json")
    print("Đã ghi:", ", ".join(sorted(p.name for p in tb.iterdir())))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "real")
