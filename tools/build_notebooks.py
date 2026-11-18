"""Sinh 5 notebook trong notebooks/ (python tools/build_notebooks.py). Sửa nội dung ở đây rồi build lại."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nbtools import write_notebook  # noqa: E402

NB = Path(__file__).resolve().parents[1] / "notebooks"

SETUP = r'''
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
from src import config as C
DATA_MODE = C.data_mode()  # "synthetic" (dữ liệu mẫu) | "real" (vnstock): đổi trong file mode.txt ở thư mục gốc
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30); pd.set_option("display.float_format", "{:,.4f}".format)
from src import data, viz
from src.io_utils import read_json, write_json, read_table, write_table, log_experiment
viz.setup()
OUT = C.out_dir(DATA_MODE)
print(f"DATA_MODE = {DATA_MODE}  ->  {OUT}")
if DATA_MODE == "synthetic":
    print("CẢNH BÁO: DỮ LIỆU MẪU. Kết quả chỉ để kiểm tra pipeline, KHÔNG diễn giải như thị trường thật.")
'''

LOAD = r'''
C.check_declared(DATA_MODE)                      # tham số khai báo trước phải trùng bản đã khoá ở notebook 01
close = data.load_close(DATA_MODE)
n_is = data.n_in_sample(close.index)
screen = pd.read_csv(OUT / "coint_table.csv")
pairs = list(zip(screen["sym_y"], screen["sym_x"]))
main_pair = read_json(OUT / "main_pair.json")["pair"]
print(f"{close.shape[1]} mã, {len(pairs)} cặp, IS {n_is} phiên, OOS {len(close) - n_is} phiên. Cặp chính: {main_pair}")
'''

# ============================================================== 01
nb1 = [
("md", """# 01 — Dữ liệu, kiểm tra NaN, loại mã có NaN, nhảy giá, đồng liên kết, chọn cặp chính

**Mục tiêu:** (1) tải giá đóng cửa từ vnstock; (2) **kiểm tra NaN**; (3) **loại mọi mã có NaN** (không bù, không lấp);
(4) kiểm tra **nhảy giá** (trần/sàn HOSE ±7%, cờ ở 7.5%); (5) Engle–Granger **chỉ trên IS** cho mọi cặp;
(6) chọn **cặp chính** bằng quy tắc cơ học (p-value thô thấp nhất); (7) khoá tham số khai báo trước.

**Đầu ra:** `data_cache/<mode>/{close_raw, close}`, `outputs/<mode>/{nan_report_before.csv, dropped_tickers.csv, jump_table.csv, coint_table.csv, main_pair.json, declared_params.json}`.

> Đồng liên kết chỉ có vai trò **hạn chế** (kế hoạch mục 13): chọn cặp chính, mô tả, báo cáo số cặp p < 0.05 so với kỳ vọng 5%.
> Không loại cặp nào khỏi lớp 1 vì lý do đồng liên kết."""),
("code", SETUP),
("md", "## 1. Tải dữ liệu (vnstock 6, nguồn DNSE)\nKhoá API nằm trong file `.env` (xem `.env.example`), hàm tải tự đọc; không dán khoá vào notebook. Chỉ số thời gian được chuẩn hoá về **ngày** (vnstock trả `07:00`; nếu không, `2025-12-31 07:00` > `2025-12-31` và rơi nhầm vào OOS — lỗi biên của project cũ). Ở chế độ `real`, kết quả tải được cache (`close_raw`); đặt `REFRESH = True` để tải lại."),
("code", r"""
REFRESH = False                  # True: tải lại từ DNSE (cần .env)
from src import studies
from src.io_utils import table_exists
SYMBOLS = studies.universe(DATA_MODE)
print(f"Study {DATA_MODE!r}: {len(SYMBOLS)} mã -> {SYMBOLS}")
if studies.is_real(DATA_MODE):
    if table_exists(C.cache_dir(DATA_MODE) / "close_raw") and not REFRESH:
        raw = data.load_close(DATA_MODE, "close_raw"); print("Dùng cache close_raw")
    else:
        raw = data.load_prices(SYMBOLS)     # cần mạng + vnstock>=6 + file .env
else:
    raw = data.make_synthetic_for(DATA_MODE)
write_json({"mode": DATA_MODE, "symbols": SYMBOLS}, OUT / "universe.json")
assert (raw.index == raw.index.normalize()).all() and raw.index.is_unique
data.save_close(raw, DATA_MODE, "close_raw")
print(raw.shape, raw.index.min().date(), "->", raw.index.max().date())
raw.tail(3)
"""),
("md", """## 2. Kiểm tra NaN
Phân biệt ba loại: **đầu chuỗi** (chưa có dữ liệu/chưa niêm yết), **nội bộ** (lỗ hổng giữa chuỗi), **cuối chuỗi**. Kiểm tra thêm `inf` và giá ≤ 0."""),
("code", r"""
nan0 = data.nan_report(raw)
display(nan0)
nan0.to_csv(OUT / "nan_report_before.csv")
print(f"Tổng ô NaN: {int(raw.isna().sum().sum())} | mã có NaN: {list(nan0.index[nan0.n_nan > 0]) or 'không có'}")
print("Chi tiết:", {s: f"đầu {r.n_leading}, nội bộ {r.n_internal} (dài nhất {r.longest_internal_run}), cuối {r.n_trailing}" for s, r in nan0.iterrows() if r.n_nan > 0} or "không có")
assert nan0["n_inf"].sum() == 0, "Có giá inf"
assert nan0["n_nonpositive"].sum() == 0, "Có giá ≤ 0"
"""),
("md", """## 3. Loại mọi mã có NaN
Quy tắc: **mã nào có dù chỉ một ô NaN trên lịch chung đều bị loại khỏi cả bốn nhánh** (không bù từ nguồn khác, không lấp). Lịch chung là hợp các ngày có giao dịch của mọi mã, nên một mã nghỉ giao dịch/thiếu dữ liệu một phiên cũng bị loại.
Quy tắc này thay cho lọc độ phủ 95% và thay cho bù bằng vnstock-db. Hệ quả: số mã, số cặp giảm — nếu còn quá ít mã thì bootstrap theo mã và kết luận yếu đi."""),
("code", r"""
close, drop_tbl = data.drop_tickers_with_nan(raw)
display(drop_tbl)
dropped = [s for s in raw.columns if s not in close.columns]
n0, n1 = raw.shape[1], close.shape[1]
print(f"Giữ {n1}/{n0} mã {list(close.columns)}; loại {dropped}. Số cặp: {n0*(n0-1)//2} -> {n1*(n1-1)//2}")
drop_tbl.to_csv(OUT / "dropped_tickers.csv")
assert close.isna().sum().sum() == 0 and data.nan_report(close)["n_nan"].sum() == 0
if n1 < 6:
    print(f"CẢNH BÁO: chỉ còn {n1} mã — bootstrap theo mã và kết luận sẽ rất yếu.")
assert n1 >= 3, "Còn dưới 3 mã: không lập được cặp để phân tích"
data.save_close(close, DATA_MODE)
n_is = data.n_in_sample(close.index)
oos = close.index[n_is:]
print(f"Lịch chung: {len(close)} phiên | IS {n_is} phiên ({close.index[0].date()} -> {close.index[n_is-1].date()})"
      f" | OOS {len(oos)} phiên ({oos[0].date()} -> {oos[-1].date()})")
"""),
("md", "### Thống kê mô tả (cho Bảng 1 của báo cáo)\nGiá, độ biến động và tương quan lợi suất của các mã được giữ."),
("code", r"""
ret = close.pct_change().dropna()
desc = pd.DataFrame({
    "n_phiên": close.notna().sum(), "giá TB (nghìn đ)": close.mean(),
    "giá đầu": close.iloc[0], "giá cuối": close.iloc[-1],
    "lợi suất ngày TB (%)": 100 * ret.mean(), "độ lệch chuẩn ngày (%)": 100 * ret.std(),
    "min ngày (%)": 100 * ret.min(), "max ngày (%)": 100 * ret.max(),
    "độ lệch chuẩn năm (%)": 100 * ret.std() * np.sqrt(252)})
display(desc); desc.to_csv(OUT / "table_descriptive_stats.csv")
corr = ret.corr(); display(corr.round(2)); corr.to_csv(OUT / "table_return_corr.csv")
print("Tương quan lợi suất trung bình giữa các mã:", round(corr.values[np.triu_indices_from(corr, 1)].mean(), 2))
"""),
("md", """## 4. Kiểm tra nhảy giá (trên các mã được giữ)
Biên giá ngày HOSE là **±7%**; đôi khi giá vẫn nhích trên 7% một chút nên **cờ ở 7.5%**:
- `|r| > 7%`: liệt kê để biết (vượt trần/sàn);
- `|r| > 7.5%` (`over_limit`): nghi **sai dữ liệu / chưa điều chỉnh chia tách** → phải xem tay;
- `gap_sessions > 0`: lợi suất nhiều phiên (có NaN ở giữa); sau khi đã loại mã có NaN, cột này luôn bằng 0.
Ngoại lệ hợp lệ: phiên chào sàn (biên rộng hơn)."""),
("code", r"""
jt = data.jump_table(close)
jt.to_csv(OUT / "jump_table.csv", index=False)
bad_j = jt[jt["over_limit"]]
print(f"Ngày có |r| > {C.PRICE_LIMIT:.0%} (vượt trần/sàn): {len(jt)}")
print(f"  trong đó |r| > {C.JUMP_FLAG:.1%} (nghi lỗi): {len(bad_j)}")
display(data.quality_checks(close)[["n_over_7pct", "n_jumps", "max_abs_ret", "jump_dates", "n_nonpositive", "dup_dates"]])
if len(bad_j):
    display(bad_j.sort_values("ret", key=abs, ascending=False).head(30))
    print("-> Xem tay các dòng trên (nghi chưa điều chỉnh chia tách/cổ tức) trước khi tin kết quả phía sau.")
else:
    print("-> Không có ngày nào vượt ngưỡng 7.5%.")
STOP_ON_JUMPS = False            # True: dừng notebook nếu còn ngày > 7.5% chưa xử lý
assert not (STOP_ON_JUMPS and len(bad_j)), "Còn ngày vượt 7.5%: xử lý dữ liệu rồi chạy lại"
"""),
("md", """## 5. Engle–Granger cho mọi cặp (chỉ IS)
Y = mã đứng trước theo thứ tự chữ cái. Hiệu chỉnh đa kiểm định Bonferroni và Benjamini–Hochberg."""),
("code", r"""
from src import coint
screen = coint.screen_pairs(close, n_is)
print("Backend p-value:", coint.BACKEND)
if coint.BACKEND != "statsmodels":
    print("CẢNH BÁO: statsmodels chưa cài -> dùng p-value mô phỏng (chỉ để chạy thử). Kết quả thật phải chạy với statsmodels.")
display(screen.head(10))
m = len(screen)
print(f"{m} cặp | p<0.05: {(screen.p_value<0.05).sum()} ({(screen.p_value<0.05).mean():.0%}, kỳ vọng ~5% nếu không có đồng liên kết)"
      f" | sau Bonferroni: {(screen.p_bonf<0.05).sum()} | sau BH: {(screen.p_bh<0.05).sum()}")
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.hist(screen["p_value"], bins=20, range=(0, 1), color=viz.PALETTE[1], edgecolor="white")
ax.axhline(m / 20, color=viz.PALETTE[3], ls="--", label="kỳ vọng nếu p ~ U(0,1)")
ax.set(title="Phân phối p-value Engle–Granger (IS)", xlabel="p-value", ylabel="số cặp"); ax.legend(); plt.show()
"""),
("md", "## 6. Cặp chính (quy tắc cơ học, chỉ từ IS)\nCặp có p-value thô thấp nhất. **Đây là chọn lọc từ nhiều cặp**: p-value thô lạc quan, nên báo cả p đã hiệu chỉnh; cặp chính có thể chỉ là \"ít tệ nhất\"."),
("code", r"""
top = screen.iloc[0]
main = {"pair": top["pair"], "sym_y": top["sym_y"], "sym_x": top["sym_x"], "p_value": float(top["p_value"]),
        "p_bonf": float(top["p_bonf"]), "p_bh": float(top["p_bh"]), "t_stat": float(top["t_stat"]),
        "n_pairs_screened": int(m), "backend": coint.BACKEND, "rule": "p-value Engle-Granger thô thấp nhất trên IS"}
write_json(main, OUT / "main_pair.json")
print(main)
a, b = top["sym_y"], top["sym_x"]
d = close[[a, b]].iloc[:n_is].dropna()
beta, alpha = np.polyfit(d[b], d[a], 1)
fig, axs = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
axs[0].plot(d.index, d[a], label=a); axs[0].plot(d.index, d[b], label=b); axs[0].legend(); axs[0].set_title(f"Cặp chính {a}-{b} (IS)")
axs[1].plot(d.index, d[a] - alpha - beta * d[b], color=viz.PALETTE[0]); axs[1].axhline(0, color="k", lw=.6)
axs[1].set_title(f"Spread = {a} − {alpha:.2f} − {beta:.3f}·{b} (OLS tĩnh trên IS, chỉ để nhìn)"); plt.show()
"""),
("md", "## 7. Khoá tham số và ghi kết quả\nTừ đây mọi tham số trong `src/config.py` bị khoá: notebook 02–05 sẽ dừng nếu thấy tham số khác bản này."),
("code", r"""
write_json(C.declared_params(), OUT / "declared_params.json")
screen.to_csv(OUT / "coint_table.csv", index=False)
log_experiment(OUT, "01", "engle_granger_all_pairs", f"{m} cặp, backend={coint.BACKEND}", n_tests=m)
print("Đã khoá", len(C.declared_params()), "tham số ->", OUT / "declared_params.json")
"""),
("md", """## Điều cần ghi vào research note (điền số từ các ô trên)
- NaN theo mã (đầu/nội bộ/cuối) và các mã bị loại vì có NaN; universe cuối cùng, số cặp còn lại.
- Số ngày vượt 7% và vượt 7.5%, cách xử lý từng ngày bị cờ; số phiên IS/OOS thực tế.
- Số cặp p < 0.05 so với kỳ vọng 5%; **p thô và p hiệu chỉnh của cặp chính**; backend p-value (phải là `statsmodels` cho kết quả chính thức)."""),
]

# ============================================================== 02
nb2 = [
("md", """# 02 — OLS vs Kalman (nhánh 0a, 0b, 1) và không gian β (A0)

**Mục tiêu:** (A0) chốt không gian β (mức giá hay thay đổi giá) bằng quy tắc khai báo trước; tái hiện cách làm cũ để định lượng
phần Sharpe cũ đến từ *look-ahead* và từ P&L không thật; dựng ba nhánh baseline với **P&L thật**.

**Chỉ dùng IS để mô tả/chốt.** File nhánh có chứa cả OOS (notebook 05 mới đọc OOS), nhưng notebook này **không in kết quả OOS**.

**Đầu ra:** `outputs/<mode>/beta_space.json`, `branch_{0a,0b,1}.*` + `_meta.json`."""),
("code", SETUP),
("code", LOAD),
("md", """## A0. Hai không gian β (chỉ IS, mọi cặp, OLS trượt 60 phiên)
1. **Hedge efficiency**: Σ(ΔY − β·ΔX)² — `log(diff/level) < 0` nghĩa là không gian thay đổi giá hedge tốt hơn.
2. **Chất lượng tín hiệu**: IC (Spearman) của −z với hedged return 5 phiên tới.
3. **Ổn định**: mean|Δβ| / mean|β|; và tỉ lệ ngày β ≤ 0 (không mở được lệnh).

**Quy tắc chốt (khai báo trước):** mặc định `level`; chọn `diff` *chỉ khi* thắng cả (1) và (2) với CI bootstrap-theo-mã không chứa 0."""),
("code", r'''
from src import beta_space as BS
a0 = BS.compare_spaces(close, pairs, n_is)
display(a0[["he_level", "he_diff", "log_he_ratio", "ic_level", "ic_diff", "d_ic", "turn_level", "turn_diff", "neg_level", "neg_diff"]])
dec = BS.decide_space(a0)
print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in dec.items() if k not in ("he", "ic")})
print("hedge efficiency log(diff/level):", {k: round(v, 4) for k, v in dec["he"].items()})
print("chênh IC (diff − level):        ", {k: round(v, 4) for k, v in dec["ic"].items()})
SPACE = dec["space"]
write_json({"space": SPACE, **dec}, OUT / "beta_space.json")
log_experiment(OUT, "02", "A0_beta_space", f"chọn {SPACE}", n_tests=2)
print(f"\n>>> KHOÁ: không gian β = {SPACE!r} cho cả 4 nhánh")
fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
axs[0].hist(a0["log_he_ratio"], bins=15, color=viz.PALETTE[1], edgecolor="white"); axs[0].axvline(0, color="k", lw=.7)
axs[0].set(title="log(HE diff / HE level) theo cặp", xlabel="< 0: diff hedge tốt hơn")
axs[1].hist(a0["d_ic"].dropna(), bins=15, color=viz.PALETTE[3], edgecolor="white"); axs[1].axvline(0, color="k", lw=.7)
axs[1].set(title="IC(diff) − IC(level) theo cặp", xlabel="> 0: diff cho tín hiệu tốt hơn"); plt.show()
'''),
("md", """## Cách làm cũ vs nhân quả vs P&L thật (bảng 2×2, cặp chính, IS)
- **Hàng:** tín hiệu từ spread *posterior* (Kalman đã thấy y_t — cách cũ) hay *prior* (nhân quả).
- **Cột:** P&L = vị thế × `spread.diff()` bằng đơn vị giá (cách cũ) hay P&L thật theo cổ phiếu từng chân.
- Dùng Kalman gốc của project cũ (đơn vị giá, R = 1, δ = 1e-4) để tái hiện. Sharpe gộp/ròng, IS.
Chỉ để định lượng sai lệch phương pháp, **không** dùng để chọn nhánh."""),
("code", r'''
from src import legacy
a_, b_ = main_pair.split("-")
t22 = legacy.legacy_vs_causal(close[a_], close[b_], n_is)
display(t22)
t22.to_csv(OUT / "table_2x2_legacy.csv")
'''),
("md", """## Dựng ba nhánh baseline (P&L thật)
| Nhánh | β_t |
|---|---|
| 0a | OLS tĩnh, fit một lần trên IS |
| 0b | OLS trượt 60 phiên (không gian đã chốt) |
| 1 | Kalman nhân quả (prior), đã chuẩn hoá theo mức giá IS, δ = 1e-4 |

Mọi nhánh dùng cùng z (cửa sổ 20), vào lệnh khi |z| > 2 và thoát khi z quay về 0, burn-in 80, phí 0.23%/chân, cùng định nghĩa notional."""),
("code", r'''
from src import branches as B, estimators as E, compare as CP
est = {
    "0a": lambda y, x, n, p: E.ols_static(y, x, n, SPACE),
    "0b": lambda y, x, n, p: E.ols_rolling(y, x, space=SPACE),
    "1":  lambda y, x, n, p: E.kalman(y, x, E.kalman_scales(y, x, n, SPACE), space=SPACE)[["beta", "alpha"]],
}
desc = {"0a": f"OLS tĩnh (fit một lần trên IS, {SPACE})", "0b": f"OLS trượt {C.OLS_WINDOW} phiên ({SPACE})",
        "1": f"Kalman nhân quả (prior), δ={C.KALMAN_DELTA}, R=var phần dư OLS IS chuẩn hoá ({SPACE})"}
res = {}
for bid, fn in est.items():
    res[bid], blocked = B.run_branch(close, pairs, fn)
    B.write_branch(res[bid], bid, {"description": desc[bid], "space": SPACE, "n_blocked_entries_beta_le_0": int(sum(blocked.values()))}, OUT)
    print(f"nhánh {bid}: {res[bid]['pair'].nunique()} cặp, {len(res[bid])} dòng | tín hiệu vào lệnh bị chặn do β ≤ 0: {sum(blocked.values())}")
log_experiment(OUT, "02", "branches_0a_0b_1", f"space={SPACE}", n_tests=3)
'''),
("md", "## Mô tả IS (trung vị qua cặp)\nSharpe gộp vs ròng, số lệnh, tỷ trọng phí cân bằng lại. **Chỉ IS**; OOS để notebook 05."),
("code", r'''
rows = {}
for bid, d in res.items():
    s = CP.per_pair_summary(d, oos=False).astype(float)
    rows[bid] = {"sharpe_gross": s.sharpe_gross.median(), "sharpe_net": s.sharpe_net.median(), "n_trades": s.n_trades.median(),
                 "rebal_cost_share": s.rebal_cost_share.median(), "total_cost(%)": 100 * s.total_cost.median(),
                 "days_in_market": s.days_in_market.median(), "frac_pairs_no_trade": float((s.n_trades == 0).mean())}
desc_is = pd.DataFrame(rows).T
display(desc_is)
desc_is.to_csv(OUT / "table_02_baselines_IS.csv")
'''),
("md", "## Kalman vs OLS trượt — chỉ mô tả (IS)\nKalman vs OLS không thuộc họ kiểm định chính (kế hoạch mục 8): chỉ nhìn hedge efficiency và chênh Sharpe ròng IS theo cặp."),
("code", r'''
from src.stats import ticker_bootstrap
from src.pnl import sharpe
ss = {b: CP.hedge_ss_from_branch(res[b], close, oos=False) for b in ["0a", "0b", "1"]}
he = pd.DataFrame({"HE 1/0b": np.log(ss["1"] / ss["0b"]), "HE 0b/0a": np.log(ss["0b"] / ss["0a"]), "HE 1/0a": np.log(ss["1"] / ss["0a"])})
print("log tỉ số Σ(ΔY−βΔX)² trên IS (<0: tử số hedge tốt hơn), trung bình qua cặp + CI theo mã:")
for c in he:
    r = ticker_bootstrap(he[c], np.nanmean); print(f"  {c}: {r['point']:+.4f}  CI95 [{r['lo']:+.4f}, {r['hi']:+.4f}]")
sh_is = CP.sharpe_table(res, "net", oos=False)
d10 = (sh_is["1"] - sh_is["0b"]); r = ticker_bootstrap(d10, np.nanmedian)
print(f"\nChênh Sharpe ròng IS (Kalman − OLS trượt): median {r['point']:+.3f}  CI95 [{r['lo']:+.3f}, {r['hi']:+.3f}]  (mô tả, không dùng chọn mô hình)")
'''),
("code", r'''
fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
for bid, col in [("0a", viz.BRANCH_COLORS["0a"]), ("0b", viz.BRANCH_COLORS["0b"]), ("1", viz.BRANCH_COLORS["1"])]:
    g = res[bid][(res[bid]["pair"] == main_pair) & ~res[bid]["is_oos"]].set_index("date")
    axs[0].plot(g.index, g["beta_hedge"], color=col, label=viz.BRANCH_NAMES[bid])
    axs[2].plot(g.index, g["net"].cumsum(), color=col, label=viz.BRANCH_NAMES[bid])
g1 = res["1"][(res["1"]["pair"] == main_pair) & ~res["1"]["is_oos"]].set_index("date")
axs[1].plot(g1.index, g1["z"], color=viz.PALETTE[0], lw=.8); [axs[1].axhline(v, color="k", lw=.5, ls="--") for v in (C.ENTRY_Z, -C.ENTRY_Z)]
axs[0].set_title(f"{main_pair} (IS): β dùng để hedge"); axs[0].legend(ncol=3)
axs[1].set_title("z-score (Kalman)"); axs[2].set_title("P&L ròng tích lũy (tổng lợi suất ngày trên vốn gộp)"); axs[2].legend(ncol=3)
plt.show()
'''),
("md", """## Điều cần ghi vào research note
- Không gian β được chốt (và vì sao: số liệu A0, CI), tỉ lệ ngày β ≤ 0 ở không gian mức giá.
- Bảng 2×2: Sharpe cũ giảm bao nhiêu khi bỏ look-ahead và khi chuyển sang P&L thật.
- Baseline IS: OLS tĩnh/trượt/Kalman, tỷ trọng phí cân bằng lại.
- Lưu ý: OLS tĩnh fit trên chính IS nên **lạc quan trong IS**; so sánh công bằng nằm ở OOS (notebook 05)."""),
]

# ============================================================== 03
nb3 = [
("md", """# 03 — ML + Kalman gain (nhánh 2: ML-K) và chốt mô hình ML

**Ý tưởng:** Kalman có một núm chỉnh — Q (độ "linh hoạt" của β). Q lớn: β bám giá nhanh nhưng nhiễu; Q nhỏ: β mượt nhưng chậm.
ML-K để mô hình chọn, **mỗi khối 20 phiên**, nhân Q ∈ {0.1, 1, 10} (1 = công thức) dựa trên đặc trưng chỉ dùng dữ liệu đến hôm trước.

**Quy trình (chỉ IS để chọn):** dựng bộ dữ liệu khối → **cổng oracle** (có gì để học không?) → Purged CV chọn mô hình
(Logistic / RF / GB) theo **regret** và so với đối chứng → walk-forward cả mẫu → ghi `branch_2`.

**Đầu ra:** `branch_2.*`, `branch_1b.*` (đối chứng thăm dò), `ml_kalman_choice.json`."""),
("code", SETUP),
("code", LOAD),
("code", r'''
SPACE = read_json(OUT / "beta_space.json")["space"]
from src import ml_kalman as MK, ml_models, branches as B, estimators as E, compare as CP
ds = MK.build_gain_dataset(close, pairs, SPACE, n_is)
ds_is = ds[ds["in_is"]].reset_index(drop=True)
print(f"không gian β = {SPACE} | dòng (cặp×khối): tổng {len(ds)}, IS {len(ds_is)} | cặp: {ds.pair.nunique()} | khối IS/cặp ≈ {len(ds_is)/ds.pair.nunique():.0f}")
ds.to_csv(OUT / "gain_dataset.csv", index=False)
print("Đặc trưng ML-K (5), mỗi dòng = một cặp × một khối 20 phiên; chỉ dùng dữ liệu đến phiên ngay trước khối:")
display(pd.Series(MK.FEATURE_DOC, name="ý nghĩa").to_frame())
display(ds_is[MK.FEATS + MK.IC_COLS].describe().T)
'''),
("md", """## Cổng oracle (kế hoạch 8.2, có bổ sung)
- **Oracle** = IC tốt nhất trong 3 mức nhân (biết trước đáp án). Cổng gốc: oracle − công thức ≥ 0.02 và CI theo mã không chứa 0.
- **Vấn đề của cổng gốc:** oracle luôn ≥ công thức (công thức nằm trong lựa chọn), và max của 3 số nhiễu có độ lệch dương dù không có kỹ năng thật → cổng gốc gần như luôn qua.
- **Bổ sung 1:** hoán vị 3 mức IC trong từng khối để có phân phối *null* của (oracle − công thức); chỉ qua nếu vượt phân vị 95% của null.
- **Bổ sung 2:** IC trung bình của từng mức **hằng**. Nếu một mức hằng ≠ 1 đã tốt hơn công thức thì vấn đề là hiệu chuẩn Q, không phải cần ML."""),
("code", r'''
g = MK.oracle_gate(ds_is)
print(f"oracle − công thức = {g['oracle_gain']:+.4f} (ngưỡng {C.IC_MARGIN}) | CI95 theo mã [{g['ci'][0]:+.4f}, {g['ci'][1]:+.4f}] | cổng gốc (v2): {'QUA' if g['pass_v2'] else 'KHÔNG'}")
print(f"null hoán vị: trung bình {g['null_mean']:+.4f}, p95 {g['null_p95']:+.4f}, p(null ≥ quan sát) = {g['p_perm']:.3f}")
print("IC trung bình theo mức nhân hằng:", {k: round(v, 4) for k, v in g["mean_ic_by_const_gain"].items()}, "| tốt nhất:", g["best_const"])
GATE_PASS = g["pass"]
print(f"\n>>> CỔNG ORACLE (gốc + hoán vị): {'QUA' if GATE_PASS else 'KHÔNG QUA -> ML-K quay về nhánh 1 (Kalman công thức)'}")
fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
axs[0].hist(g["null"], bins=30, color=viz.PALETTE[2], edgecolor="white"); axs[0].axvline(g["oracle_gain"], color=viz.PALETTE[3], lw=2, label="quan sát")
axs[0].set(title="Null hoán vị của (oracle − công thức)", xlabel="IC"); axs[0].legend()
axs[1].bar(g["mean_ic_by_const_gain"].index, g["mean_ic_by_const_gain"].values, color=viz.PALETTE[1]); axs[1].set(title="IC trung bình theo mức nhân hằng")
plt.show()
log_experiment(OUT, "03", "oracle_gate_gain", f"pass={GATE_PASS}", n_tests=1)
'''),
("md", """## Purged CV chọn mô hình (chỉ IS)
Fold theo khối thời gian, purge 2 khối (40 phiên ≥ 25) mỗi phía. Tiêu chí chính:
**skill = IC thu được − IC của gain công thức** (tương đương regret nhỏ hơn). Hai đối chứng: `always_formula` và `best_const` (mức hằng tốt nhất trên tập huấn luyện từng fold).
Mô hình chỉ đáng dùng nếu thắng **cả hai** với CI theo mã không chứa 0; chênh nhỏ (< 0.002) → chọn mô hình đơn giản hơn."""),
("code", r'''
summary, oof = MK.cv_models(ds_is)
display(summary)
model = MK.pick_model(summary)
print("Mô hình tốt nhất theo quy tắc:", model)
log_experiment(OUT, "03", "cv_models_gain", f"best={model}", n_tests=len(ml_models.ORDER))
fig, ax = plt.subplots(figsize=(7, 3.2)); s = summary.drop(index=["always_formula"])
ax.bar(s.index, s["skill_vs_formula"], yerr=[s["skill_vs_formula"] - s["skill_ci_lo"], s["skill_ci_hi"] - s["skill_vs_formula"]], color=viz.PALETTE[1], capsize=4)
ax.axhline(0, color="k", lw=.6); ax.set(title="Skill so với gain công thức (OOF, IS)", ylabel="Δ IC"); plt.show()
'''),
("code", r'''
USE_ML = bool(GATE_PASS and model != "none")
reason = ("cổng oracle qua và mô hình thắng cả công thức lẫn mức hằng" if USE_ML else
          "cổng oracle không qua" if not GATE_PASS else "không mô hình nào thắng đối chứng có ý nghĩa")
print(f"USE_ML = {USE_ML} ({reason})")
chosen = MK.walkforward_gain(ds, model) if USE_ML else {}
res2, blocked = B.run_branch(close, pairs, MK.make_estimator(chosen, SPACE))
meta = {"description": "ML-K: Kalman, nhân Q theo khối do ML chọn" if USE_ML else "ML-K quay về Kalman công thức (nhánh 1)",
        "space": SPACE, "ml_used": USE_ML, "model": model if USE_ML else None, "reason": reason, "gate_pass": bool(GATE_PASS),
        "gate_pass_v2": bool(g["pass_v2"]), "oracle_gain": g["oracle_gain"], "cv_model_best": model, "n_blocks_predicted": len(chosen)}
B.write_branch(res2, "2", meta, OUT)
if USE_ML:
    print("phân bố mức nhân đã chọn (mọi khối):", pd.Series(list(chosen.values())).value_counts(normalize=True).round(3).to_dict())
'''),
("md", """## Đối chứng thăm dò: Kalman với mức nhân HẰNG tốt nhất trên IS (nhánh 1b)
Nếu một mức hằng ≠ 1 hơn công thức thì \"Kalman công thức\" là baseline chưa hiệu chuẩn. Nhánh 1b **không thuộc họ so sánh chính**; notebook 05 chỉ báo cáo mô tả."""),
("code", r'''
const = float(C.GAIN_GRID[int(np.argmax([ds_is[c].mean() for c in MK.IC_COLS]))])
est_c = lambda y, x, n, p: E.kalman(y, x, E.kalman_scales(y, x, n, SPACE), qmult=const, space=SPACE)[["beta", "alpha"]]
res1b, _ = B.run_branch(close, pairs, est_c)
B.write_branch(res1b, "1b", {"description": f"Kalman nhân Q hằng = {const:g} (chọn bằng IC trung bình trên IS)", "space": SPACE, "const_gain": const, "exploratory": True}, OUT)
res1 = read_table(OUT / "branch_1")
rows = {}
for name, d in {"1 (công thức)": res1, f"1b (hằng ×{const:g})": res1b, "2 (ML-K)": res2}.items():
    s = CP.per_pair_summary(d, oos=False).astype(float)
    rows[name] = {"sharpe_gross": s.sharpe_gross.median(), "sharpe_net": s.sharpe_net.median(), "n_trades": s.n_trades.median(), "rebal_cost_share": s.rebal_cost_share.median()}
display(pd.DataFrame(rows).T)
print("(IS, trung vị qua cặp — mô tả; ML-K trong IS vẫn là walk-forward nên công bằng, nhưng quyết định cuối ở notebook 05 trên OOS)")
write_json({"model": model, "use_ml": USE_ML, "reason": reason, "const_gain_best": const, "gate": {k: v for k, v in g.items() if k not in ("null", "mean_ic_by_const_gain")}}, OUT / "ml_kalman_choice.json")
log_experiment(OUT, "03", "branch_2_and_1b", f"use_ml={USE_ML}", n_tests=2)
'''),
("md", """## Điều cần ghi vào research note
- Cổng oracle: số liệu gốc **và** null hoán vị; mức hằng tốt nhất (nếu ≠ 1: nêu rõ vấn đề hiệu chuẩn Q).
- Bảng CV (regret/skill, accuracy, macro-F1, sai số thứ bậc, số lần đổi mức) và mô hình chốt hoặc \"không dùng ML\".
- Nếu ML-K quay về nhánh 1: đó là **kết quả âm tính hợp lệ**."""),
]

# ============================================================== 04
nb4 = [
("md", """# 04 — ML dự đoán β trực tiếp (nhánh 3: ML-β) và chốt mô hình ML

**Ý tưởng:** thay vì ước lượng β bằng một công thức, dự đoán β của **khối 20 phiên kế tiếp** từ quá khứ.
Nhãn (chỉ dùng để huấn luyện): δ = β* / β_OLS60 − 1, β* = β hồi quy trên chính khối đó (look-ahead, **không** là đặc trưng).
Dự đoán β̂ = β_OLS60·(1+δ̂), hằng trong khối; α = trung bình trượt 60 phiên của (Y − β̂·X). **Mốc bắt buộc: persistence = OLS trượt (nhánh 0b).**

**Đầu ra:** `branch_3.*`, `ml_beta_choice.json`."""),
("code", SETUP),
("code", LOAD),
("code", r'''
SPACE = read_json(OUT / "beta_space.json")["space"]
from src import ml_beta as MB, ml_models, branches as B, compare as CP
from src.stats import ticker_bootstrap
ds = MB.build_beta_dataset(close, pairs, SPACE, n_is)
ds_is = ds[ds["in_is"]].reset_index(drop=True)
v = ds_is[ds_is["valid"]]
print(f"không gian β = {SPACE} | dòng IS {len(ds_is)}, hợp lệ (β_cơ_sở > 0, đủ đặc trưng) {len(v)} ({len(v)/len(ds_is):.0%})")
ds.to_csv(OUT / "beta_dataset.csv", index=False)
print("Đặc trưng ML-β (8), mỗi dòng = một cặp × một khối 20 phiên; chỉ dùng dữ liệu đến phiên ngay trước khối:")
display(pd.Series(MB.FEATURE_DOC, name="ý nghĩa").to_frame())
display(v[MB.FEATS + ["delta"]].describe().T)
'''),
("md", """## Cổng oracle (kế hoạch 8.3)
Oracle = biết β* thật của khối kế tiếp. Hai điều kiện (chỉ IS): (i) **hedge efficiency** tốt hơn persistence có ý nghĩa (CI theo mã của log-tỉ-số trung bình < 0);
(ii) **Sharpe ròng IS** của oracle hơn OLS trượt (trung vị chênh > 0, CI theo mã dưới > 0). Không qua → dừng, ML-β = persistence.
(Oracle dùng look-ahead nên chỉ là cận trên để xem *có gì để học*.)"""),
("code", r'''
gate = MB.oracle_gate(v)
print(f"(i) hedge efficiency oracle: log-tỉ-số {gate['mean_log_he']:+.4f}  CI95 [{gate['ci'][0]:+.4f}, {gate['ci'][1]:+.4f}]  -> {'QUA' if gate['pass_he'] else 'KHÔNG'}")
res0b = read_table(OUT / "branch_0b")
res_or, _ = B.run_branch(close, pairs, MB.make_estimator(MB.oracle_dict(ds), SPACE))
sh_or = CP.sharpe_table({"or": res_or, "0b": res0b}, "net", oos=False)
d = sh_or["or"] - sh_or["0b"]; r = ticker_bootstrap(d, np.nanmedian)
pass_sh = bool(r["point"] > 0 and r["lo"] > 0)
print(f"(ii) Sharpe ròng IS oracle − OLS trượt: median {r['point']:+.3f}  CI95 [{r['lo']:+.3f}, {r['hi']:+.3f}] -> {'QUA' if pass_sh else 'KHÔNG'}")
GATE_PASS = bool(gate["pass_he"] and pass_sh)
print(f"\n>>> CỔNG ORACLE ML-β: {'QUA' if GATE_PASS else 'KHÔNG QUA -> ML-β = persistence (OLS trượt)'}")
log_experiment(OUT, "04", "oracle_gate_beta", f"pass={GATE_PASS}", n_tests=2)
'''),
("md", """## Purged CV chọn mô hình (chỉ IS)
Ridge / Random Forest / Gradient Boosting hồi quy δ. Tầng 1: **hedge efficiency** = Σ(ΔY−β̂ΔX)² / Σ(ΔY−β_OLS60 ΔX)² (log; < 0 tốt hơn persistence) + CI theo mã.
Phụ: skill MSE của δ̂, tương quan hạng, `beta_turnover` (mean|Δβ|/β giữa các khối hợp lệ liên tiếp). Chênh < 0.002 → mô hình đơn giản hơn; CI trên ≥ 0 → \"không dùng ML\"."""),
("code", r'''
summary, cvd = MB.cv_models(ds_is)
display(summary)
model = MB.pick_model(summary)
print("Mô hình tốt nhất theo quy tắc:", model)
log_experiment(OUT, "04", "cv_models_beta", f"best={model}", n_tests=len(ml_models.ORDER))
fig, ax = plt.subplots(figsize=(7, 3.2)); s = summary.drop(index=["persistence"])
ax.bar(s.index, s["mean_log_he"], yerr=[s["mean_log_he"] - s["ci_lo"], s["ci_hi"] - s["mean_log_he"]], color=viz.PALETTE[1], capsize=4)
ax.axhline(0, color="k", lw=.6); ax.set(title="log hedge efficiency so với persistence (OOF, IS)", ylabel="< 0 tốt hơn"); plt.show()
'''),
("code", r'''
USE_ML = bool(GATE_PASS and model != "none")
reason = ("cổng oracle qua và mô hình thắng persistence có ý nghĩa" if USE_ML else
          "cổng oracle không qua" if not GATE_PASS else "không mô hình nào thắng persistence có ý nghĩa")
print(f"USE_ML = {USE_ML} ({reason})")
chosen = MB.walkforward_beta(ds, model) if USE_ML else {}
res3, blocked = B.run_branch(close, pairs, MB.make_estimator(chosen, SPACE))
meta = {"description": "ML-β: β dự đoán theo khối 20 phiên" if USE_ML else "ML-β quay về persistence (OLS trượt = nhánh 0b)",
        "space": SPACE, "ml_used": USE_ML, "model": model if USE_ML else None, "reason": reason, "gate_pass": GATE_PASS,
        "oracle_log_he": gate["mean_log_he"], "cv_model_best": model, "n_blocks_predicted": len(chosen),
        "n_blocked_entries_beta_le_0": int(sum(blocked.values()))}
B.write_branch(res3, "3", meta, OUT)
write_json({"model": model, "use_ml": USE_ML, "reason": reason, "gate_pass_he": gate["pass_he"], "gate_pass_sharpe": pass_sh}, OUT / "ml_beta_choice.json")
log_experiment(OUT, "04", "branch_3", f"use_ml={USE_ML}", n_tests=1)
'''),
("md", "## Mô tả IS: ML-β vs OLS trượt\nHedge efficiency theo cặp (từ `beta_hedge` trong file nhánh) và Sharpe ròng IS. Chỉ IS."),
("code", r'''
ss = {b: CP.hedge_ss_from_branch(d, close, oos=False) for b, d in {"0b": res0b, "3": res3}.items()}
he = np.log(ss["3"] / ss["0b"]); r = ticker_bootstrap(he, np.nanmean)
print(f"log HE (ML-β / OLS trượt), IS: {r['point']:+.4f}  CI95 [{r['lo']:+.4f}, {r['hi']:+.4f}]")
sh = CP.sharpe_table({"3": res3, "0b": res0b}, "net", oos=False); r = ticker_bootstrap(sh["3"] - sh["0b"], np.nanmedian)
print(f"chênh Sharpe ròng IS (ML-β − OLS trượt): median {r['point']:+.3f}  CI95 [{r['lo']:+.3f}, {r['hi']:+.3f}] (mô tả)")
rows = {}
for name, d in {"0b": res0b, "3": res3}.items():
    s = CP.per_pair_summary(d, oos=False).astype(float)
    rows[name] = {"sharpe_gross": s.sharpe_gross.median(), "sharpe_net": s.sharpe_net.median(), "n_trades": s.n_trades.median(), "rebal_cost_share": s.rebal_cost_share.median()}
display(pd.DataFrame(rows).T)
fig, ax = plt.subplots(figsize=(10, 3.4))
dm = ds_is[ds_is.pair == main_pair]
ax.plot(dm["s"], dm["base"], label="β OLS60 (persistence)", color=viz.PALETTE[2]); ax.plot(dm["s"], dm["beta_star"], label="β* khối kế (oracle)", color=viz.PALETTE[3])
if USE_ML:
    cm = {b: v_ for (p, b), v_ in chosen.items() if p == main_pair and b in set(dm["block"])}
    ax.plot([dm.set_index("block").loc[b, "s"] for b in sorted(cm)], [cm[b] for b in sorted(cm)], label="β̂ ML-β", color=viz.PALETTE[0])
ax.set(title=f"{main_pair} (IS, theo khối)", xlabel="chỉ số phiên đầu khối"); ax.legend(); plt.show()
'''),
("md", """## Điều cần ghi vào research note
- Định nghĩa nhãn theo không gian β đã chốt; tỉ lệ dòng hợp lệ (β_cơ_sở > 0).
- Cổng oracle (hedge + Sharpe), bảng CV (hedge efficiency, skill MSE, tương quan hạng, turnover), mô hình chốt hoặc \"không dùng ML\".
- ML-β chỉ ảnh hưởng hedge/tín hiệu qua β; nếu quay về persistence, nói rõ nhánh 3 ≡ nhánh 0b."""),
]

# ============================================================== 05
nb5 = [
("md", """# 05 — So sánh các phương pháp (CHẠY MỘT LẦN, chạm OOS)

Đây là notebook duy nhất đọc kết quả **OOS**. Nó chỉ đọc `outputs/<mode>/branch_*.{parquet|csv.gz}` — không tính lại tín hiệu.
**Cấm đổi thiết kế sau khi thấy kết quả.** Nếu phải sửa lỗi code: ghi lại và chạy lại *toàn bộ* (lần chạy lại được ghi vào `oos_lock.json` và experiment log).

## Tiêu chí khai báo trước
- **Metric chính duy nhất:** Sharpe ròng sau phí bằng P&L thật, OOS. Cặp không có lệnh → Sharpe = 0.
- **Họ so sánh chính (Bonferroni ×4):** ML-K vs Kalman · ML-K vs OLS trượt · ML-β vs Kalman · ML-β vs OLS trượt. Kalman vs OLS chỉ mô tả.
- **Lớp 1 (các cặp, bối cảnh):** chênh Sharpe ròng theo cặp; trung vị + CI bootstrap **theo mã**. **Lớp 2 (cặp chính, kết quả báo cáo):** stationary bootstrap trên chênh lệch P&L ngày + Ledoit–Wolf (xấp xỉ delta-HAC).
- **\"TỐT HƠN CÓ Ý NGHĨA\"** = lớp 1 (median > 0, CI Bonferroni dưới > 0) **và** lớp 2 (diff > 0, p LW sau Bonferroni < 0.05). Chỉ một lớp = \"gợi ý\". Không đạt = \"không phân biệt được\" (kết luận hợp lệ).
- **Phương pháp \"tốt nhất\":** nếu có nhánh ML đạt \"tốt hơn có ý nghĩa\" thì chọn nhánh đó (Sharpe lớp 1 cao nhất); nếu không, mặc định là baseline đơn giản nhất — **OLS trượt (0b)** — và xếp hạng mô tả chỉ để tham khảo.
- Độ bền: phí 0×/1×/2×, cân bằng lại theo ngưỡng 10%, phí vay, tầng L2 (không bán khống)."""),
("code", SETUP),
("code", r'''
C.check_declared(DATA_MODE)
from datetime import datetime
from src import compare as CP, viz
from src.pnl import sharpe
from src.stats import ticker_bootstrap
close = data.load_close(DATA_MODE)
n_is = data.n_in_sample(close.index)
main = read_json(OUT / "main_pair.json"); main_pair = main["pair"]
lock = OUT / "oos_lock.json"
if lock.exists():
    old = read_json(lock); old["reruns"] = old.get("reruns", 0) + 1; old["last_rerun"] = datetime.now().isoformat(timespec="seconds"); write_json(old, lock)
    print(f"CẢNH BÁO: OOS đã được chạm trước đó (lần chạy lại thứ {old['reruns']}). Ghi nhận, báo cáo phải nêu rõ.")
else:
    write_json({"first_run": datetime.now().isoformat(timespec="seconds"), "reruns": 0}, lock)
log_experiment(OUT, "05", "oos_comparison", "so sánh OOS toàn bộ", n_tests=C.N_MAIN_COMPARISONS)
(OUT / "figures").mkdir(exist_ok=True); (OUT / "tables").mkdir(exist_ok=True)
dfs, metas = CP.load_branches(OUT)
display(CP.check_consistency(dfs))
display(pd.DataFrame({b: {k: metas[b].get(k) for k in ["description", "ml_used", "model", "reason", "space"]} for b in dfs}).T)
same = {k: bool(np.allclose(dfs[k]["net"], dfs["1" if k == "2" else "0b"]["net"])) for k in ["2", "3"]}
print("Nhánh trùng baseline (ML không được dùng)?  ML-K ≡ Kalman:", same["2"], "| ML-β ≡ OLS trượt:", same["3"])
print(f"Cặp chính: {main_pair} (p thô {main['p_value']:.4g}, p Bonferroni {main['p_bonf']:.3g}, backend {main['backend']})")
'''),
("md", "## Lớp 1 — Sharpe ròng OOS theo cặp"),
("code", r'''
sh = CP.sharpe_table(dfs, "net", oos=True)
sh.to_csv(OUT / "tables" / "sharpe_net_oos_by_pair.csv")
display(sh.describe().T[["count", "mean", "25%", "50%", "75%"]])
sec = CP.secondary_table(dfs); display(sec); sec.to_csv(OUT / "tables" / "secondary_metrics_oos.csv")
fig, ax = plt.subplots(figsize=(8, 3.5)); xs = list(sh.columns)
pts, los, his = zip(*[(lambda r: (r["point"], r["lo"], r["hi"]))(ticker_bootstrap(sh[b], np.nanmedian)) for b in xs])
ax.bar([viz.BRANCH_NAMES[b] for b in xs], pts, yerr=[np.array(pts) - los, np.array(his) - pts], capsize=4, color=[viz.BRANCH_COLORS[b] for b in xs])
ax.axhline(0, color="k", lw=.6); ax.set(title="Sharpe ròng OOS, trung vị qua cặp (CI95 bootstrap theo mã)", ylabel="Sharpe"); plt.show()
fig.savefig(OUT / "figures" / "l1_median_sharpe.png", dpi=130, bbox_inches="tight")
'''),
("code", r'''
l1 = CP.layer1(sh)
print("Họ so sánh CHÍNH (Bonferroni ×4):"); display(l1)
l1d = CP.layer1(sh, CP.DESCRIPTIVE_COMPARISONS)
print("Mô tả (ngoài họ kiểm định):"); display(l1d)
l1.to_csv(OUT / "tables" / "layer1_main.csv"); l1d.to_csv(OUT / "tables" / "layer1_descriptive.csv")
log_experiment(OUT, "05", "layer1_comparisons", "4 chính + 3 mô tả", n_tests=C.N_MAIN_COMPARISONS)
'''),
("md", "## Lớp 2 — cặp chính (chuỗi thời gian, OOS)\nOOS chỉ ~165 phiên và một cặp cho rất ít lệnh: khoảng tin cậy sẽ rộng; \"không phân biệt được\" là kết luận hợp lệ."),
("code", r'''
l2 = CP.layer2(dfs, main_pair)
display(l2); l2.to_csv(OUT / "tables" / "layer2_main_pair.csv")
o = {b: CP.split(d[d["pair"] == main_pair], True) for b, d in dfs.items()}
print("Số lệnh OOS cặp chính:", {b: int(CP.bt_summary(o[b])["n_trades"]) for b in o}, "| số phiên OOS:", len(next(iter(o.values()))))
fig, ax = plt.subplots(figsize=(9, 3.5))
for b in o: ax.plot(o[b]["date"], o[b]["net"].cumsum(), label=viz.BRANCH_NAMES[b], color=viz.BRANCH_COLORS[b])
ax.set(title=f"{main_pair}: P&L ròng tích lũy OOS (tổng lợi suất ngày trên vốn gộp)"); ax.legend(ncol=5); plt.show()
fig.savefig(OUT / "figures" / "l2_equity_main_pair.png", dpi=130, bbox_inches="tight")
'''),
("md", """## Sharpe và Max Drawdown giữa các chiến lược (mô tả, OOS)
Ngoài P&L tích lũy, so sánh **Sharpe ròng** và **Max Drawdown**. `max_dd` tính trên P&L tích lũy (tổng lợi suất ngày ròng trên vốn gộp): luôn ≤ 0, **càng gần 0 càng tốt**;
`calmar` = tổng P&L ròng / |max_dd|. Tiêu chí chọn phương pháp vẫn là Sharpe ròng (khai báo trước); Max Drawdown chỉ để mô tả rủi ro, không thay đổi kết luận tự động và **không đổi cách chọn mô hình ML**.
Với chênh lệch MDD `a − b > 0` nghĩa là `a` có drawdown **nông hơn** `b`."""),
("code", r"""
mp = CP.main_pair_metrics(dfs, main_pair)
print(f"Cặp chính {main_pair} (OOS):"); display(mp); mp.to_csv(OUT / "tables" / "main_pair_sharpe_mdd.csv")
o = {b: CP.split(d[d["pair"] == main_pair], True) for b, d in dfs.items()}
fig, axs = plt.subplots(1, 3, figsize=(15, 3.8))
for b in o: axs[0].plot(o[b]["date"], 100 * o[b]["net"].cumsum(), label=viz.BRANCH_NAMES[b], color=viz.BRANCH_COLORS[b])
axs[0].set(title="P&L ròng tích lũy (% vốn gộp)"); axs[0].legend(fontsize=8); axs[0].tick_params(axis="x", rotation=30)
names = [viz.BRANCH_NAMES[b] for b in mp.index]; cols = [viz.BRANCH_COLORS[b] for b in mp.index]
axs[1].bar(names, mp["sharpe_net"], color=cols); axs[1].axhline(0, color="k", lw=.6); axs[1].set(title="Sharpe ròng OOS")
axs[2].bar(names, mp["max_dd(%)"], color=cols); axs[2].set(title="Max Drawdown OOS (%) — gần 0 là tốt")
for a in axs[1:]: a.tick_params(axis="x", rotation=30)
plt.show(); fig.savefig(OUT / "figures" / "main_pair_pnl_sharpe_mdd.png", dpi=130, bbox_inches="tight")
"""),
("code", r"""
dd = 100 * CP.metric_table(dfs, "max_dd")          # % — cặp × nhánh
summary = pd.DataFrame({"Sharpe median": sh.median(), "Sharpe q25": sh.quantile(.25), "Sharpe q75": sh.quantile(.75),
                        "MDD median(%)": dd.median(), "MDD q25(%)": dd.quantile(.25), "MDD q75(%)": dd.quantile(.75), "MDD tệ nhất(%)": dd.min()})
print("Qua các cặp (OOS):"); display(summary); summary.to_csv(OUT / "tables" / "pairs_sharpe_mdd_summary.csv")
fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
for ax, t, ttl in [(axs[0], sh, "Sharpe ròng OOS theo cặp"), (axs[1], dd, "Max Drawdown OOS theo cặp (%)")]:
    bp = ax.boxplot([t[b].dropna() for b in t.columns], labels=[viz.BRANCH_NAMES[b] for b in t.columns], patch_artist=True)
    for patch, b in zip(bp["boxes"], t.columns): patch.set_facecolor(viz.BRANCH_COLORS[b])
    ax.axhline(0, color="k", lw=.6); ax.set_title(ttl)
plt.show(); fig.savefig(OUT / "figures" / "pairs_sharpe_mdd_box.png", dpi=130, bbox_inches="tight")
comps = CP.MAIN_COMPARISONS + CP.DESCRIPTIVE_COMPARISONS
pdd = CP.paired_diff(dd, comps)
print("Chênh lệch MDD theo cặp (a − b > 0: a nông hơn). CI95 bootstrap theo mã, KHÔNG hiệu chỉnh, mô tả:"); display(pdd)
pdd.to_csv(OUT / "tables" / "paired_mdd.csv")
"""),
("code", r"""
from src.pnl import episodes
rows = {}
for b, d in dfs.items():
    g = CP.split(d[d["pair"] == main_pair], True)
    eps = episodes(g["pos"].to_numpy())
    rows[viz.BRANCH_NAMES[b]] = {"số lệnh": len(eps),
        "số phiên giữ TB": np.mean([e - s for s, e, _ in eps]) if eps else np.nan,
        "P&L gộp (%)": 100 * g["gross"].sum(), "phí (%)": 100 * g["cost"].sum(), "P&L ròng (%)": 100 * g["net"].sum()}
cost_tbl = pd.DataFrame(rows).T; print(f"Cặp chính {main_pair}, OOS: số lệnh, thời gian giữ và chi phí"); display(cost_tbl)
cost_tbl.to_csv(OUT / "tables" / "main_pair_trades_costs.csv")
"""),
("code", r'''
vd = CP.verdict(l1, l2)
display(pd.concat([vd, l1[["median", "ciBonf_lo", "ciBonf_hi"]].add_prefix("L1 "), l2[["diff", "ciBonf_lo", "ciBonf_hi", "LW_p_bonf"]].add_prefix("L2 ")], axis=1))
vd.to_csv(OUT / "tables" / "verdict.csv")
fig, ax = plt.subplots(figsize=(8, 3))
for i, k in enumerate(l1.index):
    ax.plot([l1.loc[k, "ci95_lo"], l1.loc[k, "ci95_hi"]], [i, i], color=viz.PALETTE[2], lw=4, solid_capstyle="butt")
    ax.plot([l1.loc[k, "ciBonf_lo"], l1.loc[k, "ciBonf_hi"]], [i, i], color=viz.PALETTE[0], lw=2); ax.plot(l1.loc[k, "median"], i, "o", color=viz.PALETTE[3])
ax.axvline(0, color="k", lw=.6); ax.set_yticks(range(len(l1))); ax.set_yticklabels(l1.index)
ax.set(title="Lớp 1: chênh Sharpe ròng OOS (xám: CI95, xanh đậm: CI Bonferroni ×4)"); plt.show()
fig.savefig(OUT / "figures" / "l1_forest.png", dpi=130, bbox_inches="tight")
'''),
("md", """## Tầng L2 — không bán khống (long-only theo chân rẻ)
`z < −2` mua Y, `z > +2` mua X, thoát khi z quay về 0, ràng buộc giữ tối thiểu `L2_MIN_HOLD` phiên (**[CẦN XÁC MINH] quy tắc T+ hiện hành và ghi nguồn trước khi dùng kết luận này**).
Mốc đối chứng: **mua giữ ngẫu nhiên cùng độ dài từng lượt** (cùng số phiên, điểm bắt đầu và mã bốc ngẫu nhiên trong OOS), vì long-only chủ yếu ăn beta thị trường."""),
("code", r'''
l2r = CP.l2_returns(dfs, close)
t0 = close.index[n_is]
rows = []
for b, d in dfs.items():
    shp = pd.Series({p: sharpe(s.loc[t0:]) for p, s in l2r[b].items()})
    oo = d[d["is_oos"]]
    notrade = float((oo.groupby("pair")["pos_long_only"].apply(lambda v: (v != 0).sum()) == 0).mean())
    ep = CP.l2_episode_test(d, close)
    rows.append({"nhánh": b, "median_Sharpe_pairs": shp.median(), "main_pair_Sharpe": shp[main_pair], "frac_pairs_no_trade": notrade,
                 "n_episodes": ep["n_episodes"], "mean_episode_ret": ep["mean_actual"], "mean_random_hold": ep["mean_control"],
                 "p(random ≥ actual)": ep["p_control_ge_actual"]})
l2t = pd.DataFrame(rows).set_index("nhánh"); display(l2t); l2t.to_csv(OUT / "tables" / "l2_long_only.csv")
print("p(random ≥ actual) nhỏ: lượt giữ theo tín hiệu hơn mua-giữ ngẫu nhiên cùng độ dài; lớn: không hơn beta thị trường.")
'''),
("md", "## Độ bền: phí, cân bằng lại, chi phí vay\nTính lại P&L thật từ `pos` và `beta_hedge` (tín hiệu không đổi) với giả định chi phí khác."),
("code", r'''
sens = CP.sensitivity(dfs, close, main_pair)
sens.to_csv(OUT / "tables" / "sensitivity.csv", index=False)
print("Sharpe ròng OOS — trung vị qua cặp:"); display(sens.pivot(index="giả định", columns="nhánh", values="median_pairs"))
print("Sharpe ròng OOS — cặp chính:"); display(sens.pivot(index="giả định", columns="nhánh", values="main_pair"))
'''),
("md", "## Thăm dò (ngoài họ so sánh chính): Kalman hằng-gain tốt nhất (nhánh 1b)"),
("code", r'''
from src.io_utils import table_exists
if table_exists(OUT / "branch_1b"):
    d1b = read_table(OUT / "branch_1b"); m1b = read_json(OUT / "branch_1b_meta.json")
    s1b = pd.Series({p: sharpe(g["net"]) for p, g in CP.split(d1b, True).groupby("pair")})
    print(f"1b: {m1b['description']}")
    print(f"Sharpe ròng OOS trung vị qua cặp: 1b {s1b.median():.3f} | 1 {sh['1'].median():.3f} | 0b {sh['0b'].median():.3f}")
    for k in ["1", "0b"]:
        r = ticker_bootstrap(s1b - sh[k], np.nanmedian); print(f"  1b − {k}: median {r['point']:+.3f}  CI95 [{r['lo']:+.3f}, {r['hi']:+.3f}] (KHÔNG hiệu chỉnh, thăm dò)")
    log_experiment(OUT, "05", "exploratory_1b", "1b vs 1, 0b", n_tests=2)
'''),
("md", "## Kết luận tự động theo tiêu chí khai báo trước"),
("code", r'''
rank = sh.median().sort_values(ascending=False)
print("Xếp hạng mô tả theo Sharpe ròng OOS trung vị qua cặp:", {viz.BRANCH_NAMES[b]: round(v, 3) for b, v in rank.items()})
win = vd[vd["kết luận"] == "TỐT HƠN CÓ Ý NGHĨA"]
hint = vd[vd["kết luận"].str.startswith("GỢI Ý")]
worse = vd[vd["kết luận"] == "KÉM HƠN"]
if len(win):
    cand = sorted({k.split(" − ")[0] for k in win.index}, key=lambda b: -sh[b].median())
    best = cand[0]
    msg = f"Phương pháp tốt nhất: {viz.BRANCH_NAMES[best]} (nhánh {best}) — tốt hơn có ý nghĩa ở cả hai lớp trong: {', '.join(win.index)}."
else:
    best = "0b"
    msg = ("KHÔNG có so sánh chính nào đạt 'tốt hơn có ý nghĩa' ở cả hai lớp -> không phân biệt được các phương pháp. "
           f"Theo quy tắc khai báo trước, chọn baseline đơn giản nhất: OLS trượt (0b). (Nhánh đứng đầu mô tả: {viz.BRANCH_NAMES[rank.index[0]]}.)")
print("\n>>>", msg)
if len(hint): print("Gợi ý (chỉ một lớp, chưa đủ kết luận):", ", ".join(hint.index))
if len(worse): print("Kém hơn baseline:", ", ".join(worse.index))
if DATA_MODE == "synthetic": print("\n(Dữ liệu mẫu: kết luận này KHÔNG có ý nghĩa thị trường.)")
write_json({"best": best, "message": msg, "ranking": rank.to_dict(), "verdict": vd["kết luận"].to_dict(), "data_mode": DATA_MODE}, OUT / "final_conclusion.json")
'''),
("md", """## Điều cần ghi vào research note
- Bảng lớp 1 + lớp 2 + kết luận tự động; số lệnh OOS của cặp chính (độ mạnh thống kê).
- Độ bền (phí, cân bằng lại, phí vay), tầng L2 so với mua-giữ ngẫu nhiên.
- Hạn chế: OOS ngắn, 1 cặp chính, các ngân hàng phụ thuộc nhau (bootstrap theo mã chỉ giảm bớt), không bán khống, p-value đồng liên kết của cặp chính sau hiệu chỉnh."""),
]


# ============================================================== 06
SETUP6 = r"""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats as sps
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40); pd.set_option("display.float_format", "{:,.3f}".format)
from src import config as C, cross, studies, viz, compare as CP
from src.stats import ticker_bootstrap, ticker_bootstrap_frame
viz.setup()
REAL = studies.is_real(C.data_mode())     # mode.txt = real* -> gộp các study dữ liệu thật; ngược lại gộp các study mẫu
MODES = None                               # None: tự dò; hoặc liệt kê, vd ["real", "real_sec", "real_re"]
modes = MODES or [m for m in cross.available_modes() if studies.is_real(m) == REAL]
OUT = C.ROOT / "outputs" / ("cross_real" if REAL else "cross_synthetic"); OUT.mkdir(parents=True, exist_ok=True)
print("Các study được gộp:", modes)
if not REAL: print("CẢNH BÁO: DỮ LIỆU MẪU. Chỉ để kiểm tra pipeline.")
assert len(modes) >= 2, "Cần ít nhất 2 study đã chạy xong notebook 05 (xem README: tools/run_study.py)"
"""

nb6 = [
("md", """# 06 — So sánh chéo nhiều universe: β động / ML có tốt hơn trên các cặp đồng liên kết khác không?

**Câu hỏi:** (1) trên các nhóm cổ phiếu khác (có cặp đồng liên kết thật), ML / β động có hơn OLS không, và có hơn cặp ngân hàng đang thử không?
(2) giả thuyết nền **"kết quả phụ thuộc loại tài sản"**: β động chỉ đáng giá khi quan hệ đồng liên kết *trôi* theo thời gian?

**Cách làm:** mỗi universe (mode) chạy độc lập notebook 01–05 (ML chọn trên IS **của chính nó**, cách chọn giữ nguyên); notebook này chỉ **gộp kết quả OOS** đã có.
Biến điều tiết chỉ tính trên IS: `beta_cv` (độ trôi của β OLS trượt 250 phiên / |β|) và `half_life` (tốc độ hồi quy của phần dư OLS).

**Lưu ý trung thực:** đây là phân tích **thăm dò** làm *sau khi* đã thấy OOS của nghiên cứu ngân hàng. Các universe cùng một giai đoạn OOS và cùng thị trường nên không độc lập theo thời gian;
CI là bootstrap **theo mã**, không hiệu chỉnh đa kiểm định. Đọc như bằng chứng gợi ý để thiết kế nghiên cứu tiếp, không phải kết luận."""),
("code", SETUP6),
("md", "## 1. Tóm tắt từng universe\nSố mã, số cặp, số cặp đồng liên kết (p Engle–Granger thô < 0.05; BH < 0.05), độ trôi β và half-life trung vị."),
("code", r"""
tbl = cross.pool(modes)
summ = tbl.groupby("mode").agg(n_pairs=("p_value", "size"), n_p05=("p_value", lambda v: int((v < .05).sum())),
                               n_bh05=("p_bh", lambda v: int((v < .05).sum())), min_p=("p_value", "min"),
                               beta_cv_med=("beta_cv", "median"), half_life_med=("half_life", "median"))
summ.insert(0, "n_tickers", tbl.groupby("mode").apply(lambda g: len({s for p in g.index for s in p.split("-")})))
summ["kỳ vọng p<0.05 nếu không đồng liên kết"] = (0.05 * summ["n_pairs"]).round(1)
display(summ); summ.to_csv(OUT / "universe_summary.csv")
"""),
("md", """## 2. Sharpe ròng và Max Drawdown OOS theo nhóm cặp
Trung vị qua cặp. `đồng liên kết` = p thô < 0.05 trên IS; `chặt` = BH < 0.10. Cột `n` là số cặp trong nhóm (nhóm nhỏ thì rất nhiễu)."""),
("code", r"""
B = CP.BRANCHES
subsets = {"tất cả cặp": tbl, "đồng liên kết (p<0.05)": tbl[tbl.p_value < .05], "đồng liên kết chặt (BH<0.10)": tbl[tbl.p_bh < .10],
           "cặp chính mỗi study": tbl[tbl.is_main]}
rows_sh, rows_dd = {}, {}
for k, d in subsets.items():
    rows_sh[k] = {"n": len(d), **{viz.BRANCH_NAMES[b]: d[f"sh_{b}"].median() for b in B}}
    rows_dd[k] = {"n": len(d), **{viz.BRANCH_NAMES[b]: 100 * d[f"dd_{b}"].median() for b in B}}
print("Sharpe ròng OOS (trung vị):"); display(pd.DataFrame(rows_sh).T)
print("Max Drawdown OOS % (trung vị; gần 0 là tốt):"); display(pd.DataFrame(rows_dd).T)
by = tbl.groupby("mode")[[f"sh_{b}" for b in B]].median().rename(columns=lambda c: viz.BRANCH_NAMES[c[3:]])
print("Sharpe ròng OOS (trung vị) theo universe — tất cả cặp:"); display(by)
byc = tbl[tbl.p_value < .05].groupby("mode")[[f"sh_{b}" for b in B]].median().rename(columns=lambda c: viz.BRANCH_NAMES[c[3:]])
print("... chỉ cặp đồng liên kết (p<0.05):"); display(byc if len(byc) else "không có cặp nào")
pd.DataFrame(rows_sh).T.to_csv(OUT / "sharpe_by_subset.csv"); pd.DataFrame(rows_dd).T.to_csv(OUT / "mdd_by_subset.csv"); by.to_csv(OUT / "sharpe_by_universe.csv")
"""),
("md", "## 3. Cặp chính của từng universe (cặp đồng liên kết mạnh nhất trên IS)\nĐây là so sánh trực tiếp với \"cặp đang thử\" của nghiên cứu ngân hàng."),
("code", r"""
mn = tbl[tbl.is_main][["mode", "p_value", "p_bh", "beta_cv", "half_life"] + [f"sh_{b}" for b in B] + [f"dd_{b}" for b in B]].copy()
for b in B: mn[f"dd_{b}"] *= 100
display(mn.rename(columns={**{f"sh_{b}": f"Sharpe {viz.BRANCH_NAMES[b]}" for b in B}, **{f"dd_{b}": f"MDD% {viz.BRANCH_NAMES[b]}" for b in B}}))
mn.to_csv(OUT / "main_pairs.csv")
"""),
("md", """## 4. Chênh lệch gộp theo cặp (mô tả, CI95 bootstrap theo mã)
`a − b > 0`: `a` hơn `b`. Làm riêng cho tất cả cặp và cho nhóm đồng liên kết. Nhóm < 6 cặp bị bỏ qua."""),
("code", r"""
comps = CP.MAIN_COMPARISONS + CP.DESCRIPTIVE_COMPARISONS
def pdiff(sub, pre, scale=1.0):
    t = sub[[f"{pre}{b}" for b in B]].rename(columns=lambda c: c[len(pre):]) * scale
    return CP.paired_diff(t, comps)
for name in ["tất cả cặp", "đồng liên kết (p<0.05)"]:
    sub = subsets[name]
    if len(sub) < 6: print(f"[{name}] chỉ {len(sub)} cặp: bỏ qua"); continue
    a, b = pdiff(sub, "sh_"), pdiff(sub, "dd_", 100.0)
    print(f"\n=== {name} (n={len(sub)}) — chênh Sharpe ròng"); display(a)
    print(f"=== {name} — chênh Max Drawdown (%; > 0: a nông hơn)"); display(b)
    a.to_csv(OUT / f"paired_sharpe_{'all' if name.startswith('tất') else 'coint'}.csv"); b.to_csv(OUT / f"paired_mdd_{'all' if name.startswith('tất') else 'coint'}.csv")
"""),
("md", """## 5. Giả thuyết "phụ thuộc loại tài sản": độ trôi β có điều tiết lợi thế của β động không?
Với mỗi cặp: `Δ = Sharpe(β động/ML) − Sharpe(OLS tĩnh)`. Nếu lý thuyết đúng, `Δ` **tăng theo `beta_cv`** (quan hệ càng trôi, β động càng đáng giá) → tương quan hạng Spearman **dương**.
CI bootstrap theo mã. Cũng xem theo tercile của `beta_cv`."""),
("code", r"""
m = tbl.copy()
for dyn in ["1", "2", "3"]:
    m[f"d{dyn}_vs_0a"] = m[f"sh_{dyn}"] - m["sh_0a"]
    m[f"d{dyn}_vs_0b"] = m[f"sh_{dyn}"] - m["sh_0b"]
rows = []
for sub_name, sub in [("tất cả cặp", m), ("đồng liên kết (p<0.05)", m[m.p_value < .05])]:
    for tgt in ["d1_vs_0a", "d3_vs_0a", "d1_vs_0b", "d3_vs_0b"]:
        for mod in ["beta_cv", "half_life", "p_value"]:
            d = sub[[mod, tgt]].dropna()
            if len(d) < 12: continue
            r = ticker_bootstrap_frame(d, lambda x, mod=mod, tgt=tgt: sps.spearmanr(x[mod], x[tgt])[0])
            rows.append({"nhóm": sub_name, "Δ Sharpe": tgt, "biến điều tiết": mod, "Spearman ρ": r["point"], "ci95_lo": r["lo"], "ci95_hi": r["hi"], "n_pairs": r["n_pairs"]})
rho = pd.DataFrame(rows); display(rho); rho.to_csv(OUT / "moderator_spearman.csv", index=False)
m["beta_cv_tercile"] = pd.qcut(m["beta_cv"], 3, labels=["trôi thấp", "trôi vừa", "trôi cao"])
ter = m.groupby("beta_cv_tercile")[[f"sh_{b}" for b in B]].median().rename(columns=lambda c: viz.BRANCH_NAMES[c[3:]])
ter.insert(0, "beta_cv TB", m.groupby("beta_cv_tercile")["beta_cv"].mean()); ter.insert(0, "n", m.groupby("beta_cv_tercile").size())
print("Sharpe ròng OOS (trung vị) theo tercile độ trôi β:"); display(ter); ter.to_csv(OUT / "sharpe_by_beta_cv_tercile.csv")
fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
for md_, g in m.groupby("mode"):
    axs[0].scatter(g["beta_cv"], g["d1_vs_0a"], label=md_, alpha=.75, s=22); axs[1].scatter(g["beta_cv"], g["d3_vs_0a"], alpha=.75, s=22)
for a, t in zip(axs, ["Kalman − OLS tĩnh", "ML-β − OLS tĩnh"]):
    a.axhline(0, color="k", lw=.6); a.set(title=f"Δ Sharpe ròng OOS: {t}", xlabel="beta_cv (độ trôi β, IS)")
axs[0].legend(fontsize=8); plt.show(); fig.savefig(OUT / "scatter_beta_cv.png", dpi=130, bbox_inches="tight")
"""),
("md", "## 6. Đọc kết quả (số liệu, không kết luận thay bạn)"),
("code", r"""
best = pd.DataFrame(rows_sh).T.drop(columns="n").idxmax(axis=1)
print("Nhánh có Sharpe ròng trung vị cao nhất theo nhóm cặp:"); display(best.to_frame("tốt nhất (mô tả)"))
r = rho[(rho["nhóm"] == "tất cả cặp") & (rho["Δ Sharpe"] == "d1_vs_0a") & (rho["biến điều tiết"] == "beta_cv")]
if len(r):
    r = r.iloc[0]
    sup = "ỦNG HỘ lý thuyết (ρ > 0, CI không chứa 0)" if r["ci95_lo"] > 0 else "NGƯỢC lý thuyết (ρ < 0, CI không chứa 0)" if r["ci95_hi"] < 0 else "KHÔNG đủ bằng chứng (CI chứa 0)"
    print(f"Kalman − OLS tĩnh theo độ trôi β: ρ = {r['Spearman ρ']:+.2f}, CI95 [{r['ci95_lo']:+.2f}, {r['ci95_hi']:+.2f}], n = {int(r['n_pairs'])} -> {sup}")
print(f"\nSố universe: {len(modes)} | số cặp: {len(tbl)} | cặp đồng liên kết p<0.05: {(tbl.p_value < .05).sum()} (kỳ vọng ngẫu nhiên ≈ {0.05 * len(tbl):.1f})")
print("Nếu số cặp p<0.05 không vượt xa kỳ vọng ngẫu nhiên, universe đó gần như không có đồng liên kết: so sánh hedge ratio trên đó chủ yếu là so sánh nhiễu.")
"""),
("md", """## Điều cần ghi vào research note
- Mỗi universe: số mã còn lại sau lọc NaN, số cặp đồng liên kết (thô và hiệu chỉnh) so với kỳ vọng ngẫu nhiên.
- Có universe nào có đồng liên kết thật không? Trên đó β động/ML có hơn OLS (Sharpe **và** Max Drawdown)? Có hơn cặp ngân hàng chính?
- Quan hệ giữa độ trôi β (`beta_cv`) và lợi thế của β động: dấu và CI của ρ; nêu rõ đây là thăm dò."""),
]

# ============================================================== 07
nb7 = [
("md", """# 07 — Tối ưu ngưỡng vào lệnh cho cặp chính (chỉ chọn trên IS)

**Mục tiêu:** tìm ngưỡng vào lệnh |z| > k tối ưu cho cặp chính, **với khung chuẩn k = 2, thoát khi z về 0 làm mốc**.
Với một cặp, vài lệnh mỗi năm và OOS ngắn, tối ưu tham số rất dễ khớp quá mức. Vì vậy notebook này:
1. **Chỉ chọn trên IS.** OOS chỉ được xem **một lần, sau khi đã khoá lựa chọn** và chỉ để mô tả.
2. Chọn **vùng phẳng** (Sharpe làm mượt qua 3 ngưỡng liền kề, đủ số lệnh), không chọn đỉnh nhọn.
3. Kiểm tra bằng **Reality Check** (có tính việc đã dò cả lưới) và **walk-forward theo năm trong IS**: ngưỡng tối ưu chỉ được chấp nhận nếu thắng ngưỡng chuẩn k = 2 ở cả hai.
4. So với **đường cong trung vị qua mọi cặp** để nhận ra tối ưu cục bộ do nhiễu.

**Mục tiêu tối ưu (khai báo trước):** Sharpe ròng IS của P&L **trung bình đều** các nhánh OLS tĩnh, OLS trượt, Kalman, ML-β (bỏ nhánh trùng hệt nhánh khác; ngưỡng trung lập với phương pháp, vì so sánh phương pháp phải dùng chung ngưỡng).
Thoát lệnh giữ ở `EXIT_Z` (mặc định 0), z-window và phí giữ nguyên: càng ít bậc tự do càng tốt.
**Quy tắc chấp nhận (cả năm điều kiện):** (1) k\\* ≠ 2; (2) Reality Check p < 0.10; (3) Sharpe walk-forward hơn ngưỡng chuẩn; (4) k\\* nằm **bên trong** tập ngưỡng đủ số lệnh (không ở biên: đường cong đơn điệu theo ngưỡng thường chỉ phản ánh chi phí giảm khi ít lệnh, không phải cực trị); (5) Sharpe ròng IS tại k\\* **dương** (chiến lược đáng giao dịch). Thiếu một điều kiện thì **giữ k = 2** (kết luận hợp lệ: khung chuẩn đã đủ tốt, hoặc không đủ bằng chứng để tối ưu).
*Ghi chú minh bạch:* điều kiện (4) và (5) được thêm sau khi chạy thử notebook trên IS của dữ liệu thật (thấy đường cong đơn điệu và Sharpe IS âm ở mọi ngưỡng); chưa dùng OOS để đặt quy tắc.
Đầu vào: kết quả notebook 01–05 (`outputs/<mode>/branch_*`)."""),
("code", SETUP),
("code", r"""
C.check_declared(DATA_MODE)
from src import compare as CP, threshold as TH
from src.pnl import sharpe, bt_summary
from src.stats import sharpe_diff_bootstrap, ticker_bootstrap
close = data.load_close(DATA_MODE)
n_is = data.n_in_sample(close.index)
PAIR = read_json(OUT / "main_pair.json")["pair"]
METHODS = ["0a", "0b", "1", "3"]                  # nhánh 2 ≡ nhánh 1 (ML-K bị loại) nên bỏ
ENTRIES, EXIT, STD = list(TH.ENTRY_GRID), C.EXIT_Z, C.ENTRY_Z
assert STD in ENTRIES
dfs, metas = CP.load_branches(OUT)
OBJ = []                                           # nhánh dùng trong mục tiêu: bỏ nhánh trùng hệt (vd ML-β ≡ OLS trượt khi ML không được dùng)
for m in METHODS:
    if any(np.allclose(dfs[m]["net"].to_numpy(), dfs[u]["net"].to_numpy()) for u in OBJ):
        print(f"Nhánh {m} trùng hệt một nhánh đã có -> không tính hai lần trong mục tiêu (vẫn báo cáo riêng).")
    else:
        OBJ.append(m)
decl = {"pair": PAIR, "methods": METHODS, "objective_branches": OBJ, "entry_grid": ENTRIES, "exit": EXIT, "standard_entry": STD, "min_trades_is": TH.MIN_TRADES_IS,
        "wf_min_trades": TH.WF_MIN_TRADES, "smooth_window": TH.SMOOTH_WINDOW, "rc_alpha": TH.RC_ALPHA,
        "gates": ["k*≠chuẩn", "RC p<alpha", "walk-forward>chuẩn", "k* nội tại", "Sharpe IS tại k*>0"], "objective": "Sharpe ròng IS của P&L trung bình đều các nhánh"}
write_json(decl, OUT / "threshold_declared.json"); print(decl)
log_experiment(OUT, "07", "threshold_grid_search", f"{len(ENTRIES)} ngưỡng cho {PAIR}", n_tests=len(ENTRIES))
"""),
("md", "## 1. Dựng đường P&L theo ngưỡng cho cặp chính\nZ và β không phụ thuộc ngưỡng, nên chỉ cần tính lại vị thế và P&L từ cột `z`, `beta_hedge` của file nhánh. Kiểm tra tái hiện: tại ngưỡng chuẩn phải khớp **đúng** P&L đã lưu."),
("code", r"""
nets, poss, dpair = {}, {}, {}
for m in METHODS:
    d = dfs[m][dfs[m]["pair"] == PAIR].reset_index(drop=True)
    nets[m], poss[m] = TH.pair_nets(d, close, PAIR, ENTRIES, EXIT)
    assert np.allclose(nets[m][STD].to_numpy(), d["net"].to_numpy(), atol=1e-12), f"nhánh {m}: không tái hiện được P&L đã lưu"
    dpair[m] = d
is_mask = ~dpair[METHODS[0]]["is_oos"].to_numpy()
net_blend = sum(nets[m] for m in OBJ) / len(OBJ)
print(f"Tái hiện OK cho {METHODS} tại ngưỡng chuẩn {STD}. Cặp {PAIR}: IS {int(is_mask.sum())} phiên, OOS {int((~is_mask).sum())} phiên.")
"""),
("md", "## 2. Đường cong theo ngưỡng — chỉ IS\nSharpe ròng IS theo từng nhánh và theo P&L trung bình đều; cột `lệnh IS` là số lần vào lệnh trung bình qua các nhánh."),
("code", r"""
sh = pd.DataFrame({viz.BRANCH_NAMES[m]: TH.sharpe_cols(nets[m], is_mask) for m in METHODS})
sh["trung bình đều"] = TH.sharpe_cols(net_blend, is_mask)
sh.insert(0, "lệnh IS", TH.mean_entries([poss[m] for m in OBJ], is_mask))
sh.index.name = "ngưỡng vào |z|"
display(sh); sh.to_csv(OUT / "threshold_is_curve.csv")
fig, ax = plt.subplots(figsize=(9, 4))
for m in METHODS: ax.plot(ENTRIES, sh[viz.BRANCH_NAMES[m]], color=viz.BRANCH_COLORS[m], lw=1, alpha=.7, label=viz.BRANCH_NAMES[m])
ax.plot(ENTRIES, sh["trung bình đều"], color="k", lw=2.2, label="trung bình đều (mục tiêu)")
ax.axvline(STD, color=viz.PALETTE[3], ls="--", label=f"chuẩn {STD}"); ax.axhline(0, color="k", lw=.5)
ax.set(title=f"{PAIR}: Sharpe ròng IS theo ngưỡng vào lệnh", xlabel="ngưỡng |z|", ylabel="Sharpe"); ax.legend(fontsize=8, ncol=3); plt.show()
fig.savefig(OUT / "figures" / "threshold_is_curve.png", dpi=130, bbox_inches="tight") if (OUT / "figures").exists() else None
"""),
("md", """## 3. Tham chiếu: đường cong trung vị qua mọi cặp (IS)
Cùng quy trình cho mọi cặp. Nếu ngưỡng tối ưu của riêng cặp chính lệch xa vùng phẳng của đa số cặp thì rất có thể chỉ là nhiễu."""),
("code", r"""
pairs_all = list(dfs["0a"]["pair"].unique())
all_nets, rows = {}, {}
for p in pairs_all:
    nn, pp = {}, {}
    for m in METHODS:
        d = dfs[m][dfs[m]["pair"] == p].reset_index(drop=True)
        nn[m], pp[m] = TH.pair_nets(d, close, p, ENTRIES, EXIT)
    mask = ~dfs["0a"][dfs["0a"]["pair"] == p]["is_oos"].to_numpy()
    all_nets[p] = (nn, mask)
    rows[p] = TH.sharpe_cols(sum(nn[m] for m in OBJ) / len(OBJ), mask)
cross = pd.DataFrame(rows).T
smooth = cross.T.rolling(TH.SMOOTH_WINDOW, center=True, min_periods=1).mean().T
best = smooth.idxmax(axis=1)
print(f"Ngưỡng tối ưu (đã làm mượt) theo từng cặp — trung vị {best.median():.2f}, tứ phân vị [{best.quantile(.25):.2f}; {best.quantile(.75):.2f}]; cặp chính: {best[PAIR]:.2f}")
print(f"Tỉ lệ cặp có ngưỡng tối ưu đúng bằng chuẩn {STD}: {(best == STD).mean():.0%}")
med, q1, q3 = cross.median(), cross.quantile(.25), cross.quantile(.75)
fig, ax = plt.subplots(figsize=(9, 4))
ax.fill_between(ENTRIES, q1, q3, color=viz.PALETTE[2], alpha=.35, label="tứ phân vị qua cặp")
ax.plot(ENTRIES, med, color=viz.PALETTE[0], lw=2, label="trung vị qua cặp"); ax.plot(ENTRIES, cross.loc[PAIR], color=viz.PALETTE[3], lw=2, label=f"cặp chính {PAIR}")
ax.axvline(STD, color="k", ls="--", lw=.8); ax.axhline(0, color="k", lw=.5)
ax.set(title="Sharpe ròng IS (trung bình đều các nhánh) theo ngưỡng vào lệnh", xlabel="ngưỡng |z|", ylabel="Sharpe"); ax.legend(fontsize=8); plt.show()
cross.to_csv(OUT / "threshold_is_curve_all_pairs.csv")
"""),
("md", "## 4. Chọn ngưỡng theo quy tắc khai báo trước (chỉ IS)"),
("code", r"""
tr = sh["lệnh IS"]
k_star, sm, note = TH.select_threshold(sh["trung bình đều"], tr, TH.MIN_TRADES_IS, STD)
print(f"Sharpe làm mượt cao nhất trong các ngưỡng đủ ≥ {TH.MIN_TRADES_IS} lệnh: k* = {k_star}  {note}")
display(pd.DataFrame({"Sharpe IS": sh["trung bình đều"], "Sharpe làm mượt": sm, "lệnh IS": tr, "đủ lệnh": tr >= TH.MIN_TRADES_IS}))
"""),
("md", """## 5. Kiểm định chống khớp quá mức (vẫn chỉ IS)
- **Reality Check:** H0 = không ngưỡng nào trong lưới hơn ngưỡng chuẩn, kể cả sau khi đã dò cả lưới. p nhỏ = bằng chứng thật.
- **Walk-forward theo năm:** mỗi năm dùng ngưỡng chọn từ các năm trước (cửa sổ mở rộng) rồi so với ngưỡng chuẩn cố định trong cùng các năm. Đây là ước lượng trung thực nhất cho câu hỏi \"tối ưu hoá có thêm giá trị so với dùng chuẩn không\"."""),
("code", r"""
rc = TH.reality_check(net_blend[is_mask], STD)
print(f"Reality Check: t lớn nhất = {rc['V']:.2f} tại ngưỡng {rc['best']}, p = {rc['p']:.3f} (chấp nhận nếu < {TH.RC_ALPHA})")
wf = TH.walk_forward(net_blend, [poss[m] for m in OBJ], is_mask, STD)
sh_wf, sh_std = sharpe(wf["wf"]), sharpe(wf["std"])
ci = sharpe_diff_bootstrap(wf["wf"], wf["std"])
print(f"Walk-forward {wf.index.year.min()}–{wf.index.year.max()}: Sharpe chọn lại hằng năm {sh_wf:+.2f} | Sharpe ngưỡng chuẩn {sh_std:+.2f} | chênh {ci['point']:+.2f} (CI95 [{ci['lo']:+.2f}, {ci['hi']:+.2f}])")
display(wf.groupby(wf.index.year)["k"].first().to_frame("ngưỡng được chọn cho năm đó"))
"""),
("md", "## 6. Quyết định và khoá (trước khi nhìn OOS)"),
("code", r"""
gates = pd.Series({"k* ≠ ngưỡng chuẩn": k_star != STD, "Reality Check p < α": rc["p"] < TH.RC_ALPHA,
                   "walk-forward hơn ngưỡng chuẩn": sh_wf > sh_std,
                   "k* nằm bên trong tập ngưỡng đủ lệnh (không ở biên)": TH.is_interior(k_star, tr),
                   "Sharpe ròng IS tại k* > 0": bool(sh["trung bình đều"][k_star] > 0)})
display(gates.to_frame("đạt?"))
print(f"Sharpe ròng IS (trung bình đều) cao nhất trên lưới đủ lệnh: {sh['trung bình đều'][tr >= TH.MIN_TRADES_IS].max():+.2f}; tại k* = {sh['trung bình đều'][k_star]:+.2f}; tại ngưỡng chuẩn = {sh['trung bình đều'][STD]:+.2f}")
adopt = bool(gates.all())
FINAL = float(k_star if adopt else STD)
failed = ", ".join(gates.index[~gates])
msg = (f"CHẤP NHẬN ngưỡng tối ưu k* = {k_star} (đạt cả năm điều kiện)." if adopt else
       f"GIỮ ngưỡng chuẩn {STD}. k* = {k_star} không đạt: {failed}.")
print(">>>", msg)
write_json({"pair": PAIR, "k_star": k_star, "adopt": adopt, "final_entry": FINAL, "exit": EXIT, "reality_check_p": rc["p"],
            "wf_sharpe": sh_wf, "std_sharpe_same_years": sh_std, "gates": gates.to_dict(), "message": msg}, OUT / "threshold_choice.json")
if DATA_MODE == "synthetic": print("(Dữ liệu mẫu: kết luận này KHÔNG có ý nghĩa thị trường.)")
"""),
("md", """## 7. Đánh giá OOS — MỘT lần, chỉ mô tả
Lựa chọn đã khoá ở mục 6. So **ngưỡng cuối**, **ngưỡng chuẩn** và ngưỡng cũ 1.5 trên OOS. Đường cong OOS theo toàn lưới chỉ để minh bạch, **không được dùng để đổi lựa chọn**."""),
("code", r"""
thrs = list(dict.fromkeys([FINAL, STD, 1.5]))
rows = []
for t in thrs:
    for m in METHODS:
        r = TH.pair_result(dpair[m], close, PAIR, t, EXIT)
        s = bt_summary(r[~is_mask])
        rows.append({"ngưỡng": t, "nhánh": viz.BRANCH_NAMES[m], "Sharpe ròng": s["sharpe_net"], "MDD (%)": 100 * s["max_dd"], "P&L ròng (%)": 100 * s["total_net"], "số lệnh": s["n_trades"]})
oos = pd.DataFrame(rows); display(oos.pivot(index="nhánh", columns="ngưỡng", values="Sharpe ròng").rename_axis(columns="Sharpe ròng OOS theo ngưỡng"))
display(oos.pivot(index="nhánh", columns="ngưỡng", values="MDD (%)").rename_axis(columns="MDD OOS (%) theo ngưỡng"))
display(oos.pivot(index="nhánh", columns="ngưỡng", values="số lệnh").rename_axis(columns="Số lệnh OOS"))
oos.to_csv(OUT / "threshold_oos_selected.csv", index=False)
fig, ax = plt.subplots(figsize=(9, 3.6))
for m in METHODS:
    for t, ls in [(FINAL, "-"), (STD, ":")] if FINAL != STD else [(STD, "-")]:
        r = TH.pair_result(dpair[m], close, PAIR, t, EXIT)
        ax.plot(r.index[~is_mask], 100 * r["net"][~is_mask].cumsum(), color=viz.BRANCH_COLORS[m], ls=ls, label=f"{viz.BRANCH_NAMES[m]} k={t}")
ax.set(title=f"{PAIR}: P&L ròng tích lũy OOS (% vốn gộp)"); ax.legend(fontsize=7, ncol=2); plt.show()
oos_curve = pd.Series({e: sharpe(net_blend.loc[~is_mask, e]) for e in ENTRIES}, name="Sharpe OOS (trung bình đều)")
print("Đường cong OOS theo ngưỡng — chỉ để minh bạch, KHÔNG dùng để chọn:"); display(oos_curve.to_frame().T)
"""),
("code", r"""
# Cùng so sánh trên mọi cặp (trung vị Sharpe ròng OOS) — mô tả
rows = {}
for t in thrs:
    rows[f"k={t}"] = {viz.BRANCH_NAMES[m]: np.median([sharpe(all_nets[p][0][m].loc[~all_nets[p][1], t]) for p in pairs_all]) for m in METHODS}
display(pd.DataFrame(rows).T.rename_axis("Sharpe ròng OOS, trung vị qua cặp"))
"""),
("md", "## 8. Độ nhạy của ngưỡng thoát (IS, mô tả)\nNgưỡng thoát giữ ở `EXIT_Z`; bảng dưới chỉ cho thấy kết quả có nhạy với lựa chọn đó không."),
("code", r"""
rows = {}
for ex in [0.0, 0.25, 0.5]:
    nn = {m: TH.pair_nets(dpair[m], close, PAIR, [FINAL], ex)[0] for m in OBJ}
    nb = sum(nn.values()) / len(OBJ)
    rows[f"thoát khi z về ±{ex}"] = {"Sharpe IS (trung bình đều)": sharpe(nb[FINAL][is_mask])}
display(pd.DataFrame(rows).T)
"""),
("md", """## Điều cần ghi vào research note
- Khung chuẩn (k = 2, thoát về 0) và vì sao: tránh dùng ngưỡng thừa hưởng từ project cũ; nêu rõ việc đổi ngưỡng diễn ra sau khi đã xem OOS.
- Lưới ngưỡng, mục tiêu, quy tắc chọn (vùng phẳng, tối thiểu số lệnh) và quy tắc chấp nhận được khai báo trước.
- Kết quả IS: đường cong, ngưỡng chọn k\\*, Reality Check p, walk-forward so với ngưỡng chuẩn; so với đường cong trung vị qua cặp.
- Quyết định (chấp nhận k\\* hay giữ k = 2) và OOS mô tả một lần; nhấn mạnh chỉ một cặp, ít lệnh, OOS ngắn nên bằng chứng yếu."""),
]

for name, cells in [("01_data_cointegration", nb1), ("02_ols_vs_kalman", nb2), ("03_ml_kalman_gain", nb3),
                    ("04_ml_direct_beta", nb4), ("05_compare_methods", nb5), ("06_cross_universe", nb6),
                    ("07_threshold_optimization", nb7)]:
    write_notebook(NB / f"{name}.ipynb", cells)
    print("đã tạo", name)
