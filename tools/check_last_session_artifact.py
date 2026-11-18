"""Định lượng ảnh hưởng của việc pipeline nghiên cứu ép vị thế về 0 ở phiên cuối của dữ liệu.

Nguyên nhân: vị thế tại t chỉ được mở/giữ khi β_{t+1} > 0, nhưng ở phiên cuối β_{t+1} chưa tồn tại nên điều kiện luôn sai.
Công cụ chạy lại 28 cặp x 4 phương pháp với một hàng "ngày kế" (như src/live.py) và so với kết quả đóng băng.
Ghi outputs/<mode>/tables/last_session_effect.json. KHÔNG sửa kết quả đóng băng của bài.
    python tools/check_last_session_artifact.py [mode]
"""
import sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from src import config as C, data, live, estimators as E, ml_beta as MB, compare as CP
from src.branches import make_signals
from src.pnl import run_true_pnl, sharpe
from src.data import pair_frame
from src.io_utils import read_json, write_json
MODE = sys.argv[1] if len(sys.argv) > 1 else "real"
OUT=C.out_dir(MODE); close=data.load_close(MODE); n_is=data.n_in_sample(close.index)
screen=pd.read_csv(OUT/"coint_table.csv"); pairs=list(zip(screen.sym_y,screen.sym_x)); space="level"
dfs,_=CP.load_branches(OUT); frozen_sh=CP.sharpe_table({m:dfs[m] for m in live.METHODS},"net",oos=True)
chosen=MB.walkforward_beta(live.live_dataset(close,pairs,space,n_is),"rf")
ext=live.extend(close); rows={}
for a,b in pairs:
    f=pair_frame(ext,a,b); y,x=f["y"],f["x"]
    est={"0a":E.ols_static(y,x,n_is,space),"0b":E.ols_rolling(y,x,space=space),"1":live._kalman_with_next(y,x,n_is,space),"3":MB.make_estimator(chosen,space)(y,x,n_is,f"{a}-{b}")}
    for m,e in est.items():
        sp,z,pos,_=make_signals(y,x,e); o=run_true_pnl(y,x,pos,e["beta"]).iloc[:-1]
        oos=o.index>pd.Timestamp(C.IS_END); rows[(f"{a}-{b}",m)]=(sharpe(o["net"][oos]), float(o["net"][oos].sum()))
fixed=pd.DataFrame({m:{p:rows[(p,m)][0] for p,_ in [(f"{a}-{b}",0) for a,b in pairs]} for m in live.METHODS})
res = {"median_sharpe_net_oos": {}, "max_abs_diff_pair": {}, "n_pairs_changed": {}, "main_pair": {}}
mp = read_json(OUT / "main_pair.json")["pair"]
for m in live.METHODS:
    d = (fixed[m] - frozen_sh[m]).abs()
    res["median_sharpe_net_oos"][m] = {"frozen": float(frozen_sh[m].median()), "fixed": float(fixed[m].median())}
    res["max_abs_diff_pair"][m] = float(d.max()); res["n_pairs_changed"][m] = int((d > 1e-9).sum())
    g = CP.split(dfs[m][dfs[m].pair == mp], True)
    res["main_pair"][m] = {"sharpe_frozen": float(frozen_sh.loc[mp, m]), "sharpe_fixed": float(rows[(mp, m)][0]),
                           "net_pct_frozen": float(100 * g.net.sum()), "net_pct_fixed": float(100 * rows[(mp, m)][1])}
write_json(res, OUT / "tables" / "last_session_effect.json")
print("Đã ghi", OUT / "tables" / "last_session_effect.json")
