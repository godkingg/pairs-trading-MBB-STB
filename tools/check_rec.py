"""Kiểm tra docs/research_note.md: (1) từng con số khớp file kết quả trong outputs/<mode>/; (2) hình thức theo quy định trình bày.

    python tools/check_research_note.py [mode]      # thoát mã 1 nếu có sai lệch
Số được định dạng kiểu Việt Nam (dấu phẩy thập phân, dấu trừ thật U+2212) rồi tìm đúng chuỗi đó trong văn bản.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src import config as C

NOTE = ROOT / "docs" / "research_note.md"
M = "\u2212"
NAMES = {"0a": "OLS tĩnh", "0b": "OLS trượt", "1": "Kalman", "3": "ML-β"}


def f(x: float, d: int = 2, sign: bool = False) -> str:
    s = f"{abs(x):.{d}f}".replace(".", ",")
    zero = float(f"{abs(x):.{d}f}") == 0
    return (M if x < 0 and not zero else "+" if sign and not zero else "") + s


def row(*cells: str) -> str:
    return "| " + " | ".join(cells) + " |"


def main(mode: str = "real") -> int:
    out = C.out_dir(mode)
    tb = out / "tables"
    text = NOTE.read_text(encoding="utf-8")
    missing: list[str] = []
    n_checked = 0

    def need(s: str, why: str) -> None:
        nonlocal n_checked
        n_checked += 1
        import json as _j, os as _o
        _p=_o.environ['REC']; _l=_j.load(open(_p)) if _o.path.exists(_p) else []; _l.append([why,s]); _j.dump(_l,open(_p,'w'),ensure_ascii=False)
        if s not in text:
            missing.append(f"{why}: không thấy «{s}»")

    J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
    ds = J(tb / "data_summary.json")
    need(f"{ds['n_days']:,}".replace(",", "."), "số phiên"); need(f"{ds['n_is']:,}".replace(",", "."), "phiên mẫu trong"); need(str(ds["n_oos"]), "phiên mẫu ngoài")
    need(f(ds["mean_return_corr"]), "tương quan lợi suất TB"); need(f"có {ds['n_days_over_7pct']} ngày vượt 7%", "ngày vượt 7%")
    need(f"{ds['n_symbols']} mã", "số mã"); need(f"{ds['n_symbols'] * (ds['n_symbols'] - 1) // 2} cặp", "số cặp")
    for d in ("02/01/2020", "31/12/2025", "05/01/2026", "28/08/2026"):
        need(d, "mốc ngày")
    nan = pd.read_csv(out / "nan_report_before.csv", index_col=0)
    need(f"tổng cộng {int(nan['n_nan'].sum())} ô", "tổng ô trống")
    for s in ds["dropped"]:
        need(f"{s} ({int(nan.loc[s, 'n_nan'])} ", f"ô trống {s}")

    # Bảng 1
    desc = pd.read_csv(out / "table_descriptive_stats.csv", index_col=0)
    for s, r in desc.iterrows():
        need(row(s, f(r["giá đầu"]), f(r["giá cuối"]), f(r["độ lệch chuẩn ngày (%)"])), f"Bảng 1 {s}")

    # Bảng 2 và đoạn 4.1
    ct = pd.read_csv(out / "coint_table.csv")
    for _, r in ct.head(5).iterrows():
        need(row(r["pair"], f(r["p_value"], 4), f(r["p_bonf"], 4), f(r["p_bh"], 4)), f"Bảng 2 {r['pair']}")
    need(f"Chỉ {int((ct.p_value < .05).sum())} cặp", "số cặp p<0,05"); need(f"{int((ct.p_value < .05).mean() * 100 + .5)}%", "tỷ lệ cặp p<0,05")
    need(f(len(ct) * .05, 1), "kỳ vọng ngẫu nhiên")
    assert int((ct.p_bonf < .05).sum()) == 0 and int((ct.p_bh < .05).sum()) == 0, "kết quả đã đổi: note nói không cặp nào qua hiệu chỉnh"

    # 4.2 không gian beta, Bảng 3, 2x2
    bs = J(out / "beta_space.json")
    need(f"log tỷ số HE là {f(bs['he']['point'], 3)}", "không gian beta HE"); need(f"từ {f(bs['he']['lo'], 3)} đến {f(bs['he']['hi'], 3)}", "CI không gian beta")
    need(f"chênh {f(bs['ic']['point'], 4)}", "IC không gian beta"); need(f"từ {f(bs['ic']['lo'], 3)} đến {f(bs['ic']['hi'], 3, True)}", "CI IC")
    he = pd.read_csv(tb / "hedge_efficiency_is.csv")
    lab = {("1", "0b"): "Kalman so với OLS trượt", ("3", "0b"): "ML-β so với OLS trượt", ("0b", "0a"): "OLS trượt so với OLS tĩnh"}
    for _, r in he.iterrows():
        need(row(lab[(str(r["a"]), str(r["b"]))], f(r["point"], 3, True), f"từ {f(r['lo'], 3, True)} đến {f(r['hi'], 3, True)}", f(r["reduction_pct"], 1)), f"Bảng 3 {r['a']}/{r['b']}")
    lg = pd.read_csv(out / "table_2x2_legacy.csv", index_col=0)
    cols = list(lg.columns)
    for i, c in ((0, 1), (1, 1), (0, 3), (1, 3)):
        need(f(lg.iloc[i, c]), "bảng 2x2")

    # 4.3 oracle, CV, cuốn chiếu
    orc = J(tb / "ml_beta_oracle.json")
    need(f"{orc['n_valid_rows']:,}".replace(",", ".") + " trên " + f"{orc['n_is_rows']:,}".replace(",", "."), "dòng hợp lệ"); need(f"{orc['valid_share'] * 100:.0f}%", "tỷ lệ hợp lệ")
    h, s = orc["oracle_hedge"], orc["oracle_sharpe_minus_ols_rolling"]
    need(f"là {f(h['mean_log_he'], 3)} (khoảng tin cậy 95% từ {f(h['lo'], 3)} đến {f(h['hi'], 3)})", "oracle HE")
    need(f"+{s['point']:.2f}".replace(".", ","), "oracle Sharpe"); need(f"từ {f(s['lo'], 2, True)} đến {f(s['hi'], 2, True)}", "CI oracle Sharpe")
    cv = pd.read_csv(tb / "ml_beta_cv.csv").set_index("model")
    nm = {"ridge": "Ridge", "random_forest": "Rừng ngẫu nhiên", "gradient_boosting": "Tăng cường gradient"}
    for k, r in cv.iterrows():
        if k == "persistence":
            need(row("Mốc OLS trượt", "0,000", "không áp dụng", "0,000", "không áp dụng", f(r["beta_turnover"])), "Bảng 4 mốc")
        else:
            need(row(nm[k], f(r["mean_log_he"], 3), f"từ {f(r['ci_lo'], 3)} đến {f(r['ci_hi'], 3)}", f(r["mse_skill"], 3), f(r["rank_corr"], 3), f(r["beta_turnover"])), f"Bảng 4 {k}")
    need(f"hơn Ridge {abs(cv.loc['random_forest', 'mean_log_he'] - cv.loc['ridge', 'mean_log_he']):.4f}".replace(".", ","), "RF hơn Ridge")
    isd = J(tb / "is_sharpe_diff.json")["ml_beta_minus_ols_rolling_is"]
    need(f"chỉ là {f(isd['point'], 3, True)}", "chênh Sharpe mẫu trong"); need(f"từ {f(isd['lo'], 3)} đến {f(isd['hi'], 3, True)}", "CI chênh Sharpe mẫu trong")
    need(f"log HE {f(he[he.a.astype(str) == '3'].iloc[0]['point'], 3)}", "ML-β walk-forward HE")

    # 4.4 Bảng 5, 7
    mp = pd.read_csv(tb / "main_pair_sharpe_mdd.csv", index_col=0, dtype={0: str})
    for m, r in mp.iterrows():
        if str(m) in NAMES:
            need(row(NAMES[str(m)], f(r["sharpe_net"]), f(r["max_dd(%)"], 1), f(r["calmar"]), str(int(r["n_trades"]))), f"Bảng 5 {m}")
    l2 = pd.read_csv(tb / "layer2_main_pair.csv", index_col=0)
    l1 = pd.read_csv(tb / "layer1_main.csv", index_col=0)
    vd = pd.read_csv(tb / "verdict.csv", index_col=0)
    for key, lab_ in (("3 " + M + " 1", "ML-β trừ Kalman"), ("3 " + M + " 0b", "ML-β trừ OLS trượt")):
        a, b = l1.loc[key], l2.loc[key]
        need(row(lab_, f(a["median"], 2, True), f"từ {f(a['ciBonf_lo'])} đến {f(a['ciBonf_hi'], 2, True)}", f(b["diff"], 2, True), f(b["LW_p_bonf"]), vd.loc[key, "kết luận"].capitalize().replace("Không phân biệt được", "Không phân biệt được")), f"Bảng 7 {key}")
        assert vd.loc[key, "kết luận"] == "KHÔNG PHÂN BIỆT ĐƯỢC", f"{key}: kết luận đã đổi, note nói không phân biệt được"
    mlk = l2.loc["3 " + M + " 1"]
    need(f"là {f(mlk['diff'], 2, True)} (khoảng tin cậy 95% từ {f(mlk['ci95_lo'])} đến {f(mlk['ci95_hi'], 2, True)})", "LW ML-β vs Kalman")
    mlo = l2.loc["3 " + M + " 0b"]
    need(f"là {f(mlo['diff'])} (từ {f(mlo['ci95_lo'])} đến {f(mlo['ci95_hi'], 2, True)})", "LW ML-β vs OLS trượt")
    ld = pd.read_csv(tb / "layer1_descriptive.csv", index_col=0)
    for key, who in (("0b " + M + " 0a", "OLS trượt so với OLS tĩnh là"), ("1 " + M + " 0a", "Kalman so với OLS tĩnh là")):
        r = ld.loc[key]
        need(f"{who} {f(r['median'])} (khoảng tin cậy 95% từ {f(r['ci95_lo'])} đến {f(r['ci95_hi'])})" if key.startswith("0b") else f"{who} {f(r['median'])} (từ {f(r['ci95_lo'])} đến {f(r['ci95_hi'])})", f"mô tả {key}")

    # Bảng 6
    sec = pd.read_csv(tb / "secondary_metrics_oos.csv", index_col=0, dtype={0: str})
    for m, r in sec.iterrows():
        if str(m) in NAMES:
            need(row(NAMES[str(m)], f(r["sharpe_gross"]), f(r["sharpe_net"]), f(r["max_dd(%)"], 1)), f"Bảng 6 {m}")

    # 4.5 chân mua, độ nhạy
    lo = pd.read_csv(tb / "l2_long_only.csv", dtype={"nhánh": str}).set_index("nhánh")
    for m in NAMES:
        need(f"{lo.loc[m, 'p(random ≥ actual)']:.2f}".replace(".", ",") + " với " + NAMES[m], f"p chân mua {m}")
    ls = lo.loc[list(NAMES), "median_Sharpe_pairs"]
    need(f"từ {f(ls.max())} đến {f(ls.min())}", "khoảng Sharpe chân mua")
    sens = pd.read_csv(tb / "sensitivity.csv", dtype={"nhánh": str})
    order = [("Phí ×0", "phí ×0"), ("Phí ×1", "phí ×1"), ("Phí ×2", "phí ×2"), ("Cân bằng lại theo ngưỡng 10%", "cân bằng lại theo ngưỡng 10%"), ("Phí vay 3%", "phí vay 3%"), ("Phí vay 6%", "phí vay 6%")]
    for lab_, key in order:
        vals = [f(sens[(sens["giả định"] == key) & (sens["nhánh"] == m)].iloc[0]["median_pairs"], 2, True) for m in NAMES]
        need(row(lab_, *vals), f"Bảng 8 {key}")
    s0 = sec.loc["0a"]
    need(f"từ {f(s0['sharpe_gross'])} (gộp) xuống {f(s0['sharpe_net'])} (ròng), tức giảm {(s0['sharpe_gross'] - s0['sharpe_net']) / s0['sharpe_gross'] * 100:.0f}%", "giảm sau phí")

    # 4.6 ngưỡng
    ex = J(tb / "threshold_extras.json")
    rc, wf, ab, es = ex["reality_check"], ex["walk_forward"], ex["all_pairs_best"], ex["exit_sensitivity_is"]
    need(f"{f(rc['t_max'])} tại ngưỡng {f(rc['at'], 1)} với p = {rc['p']:.3f}".replace(".", ",", 1).replace("p = 0.", "p = 0,"), "Reality Check")
    need(f"Sharpe {f(wf['sharpe_reselected'])} so với {f(wf['sharpe_standard'])}", "walk-forward theo năm"); need(f"chênh {f(wf['diff'], 2, True)}", "chênh walk-forward")
    need(f"từ {f(wf['lo'])} đến {f(wf['hi'], 2, True)}", "CI walk-forward")
    need(f"trung vị {f(ab['median'], 1)} (tứ phân vị từ {f(ab['q25'])} đến {f(ab['q75'])})", "ngưỡng tối ưu 28 cặp"); need(f"{ab['share_equal_standard'] * 100:.0f}%", "tỷ lệ tối ưu bằng 2")
    need(f"{f(es['0'])} khi thoát ở 0", "thoát 0"); need(f"{f(es['0.25'])} khi thoát ở ±0,25", "thoát 0,25")
    if f(es["0.25"]) == f(es["0.5"]):
        need(f"{f(es['0.25'])} khi thoát ở ±0,25 hoặc ±0,5", "thoát 0,25 và 0,5 (bằng nhau)")
    else:
        need(f"{f(es['0.5'])} khi thoát ở ±0,5", "thoát 0,5")
    tm = pd.read_csv(tb / "threshold_main_pair.csv")
    ok = tm[tm.trades_is >= 15]
    assert (ok.sharpe_is_blend < 0).all(), "Sharpe mẫu trong không còn âm ở mọi ngưỡng đủ lệnh: sửa Mục 4.6"
    assert ex["k_star"] == 2.75, "k* đã đổi"

    # Bảng 9
    le = J(tb / "last_session_effect.json")
    for m, n in NAMES.items():
        a = le["median_sharpe_net_oos"][m]
        need(row(n, f(a["frozen"], 3), f(a["fixed"], 3), f(le["max_abs_diff_pair"][m], 3), str(le["n_pairs_changed"][m])), f"Bảng 9 {m}")
    mp0 = le["main_pair"]["0a"]
    need(f"từ {f(mp0['sharpe_frozen'], 3)} lên {f(mp0['sharpe_fixed'], 3)}", "artifact Sharpe cặp chính"); need(f"từ {f(mp0['net_pct_frozen'])}% lên {f(mp0['net_pct_fixed'])}%", "artifact lãi ròng")
    need(f"đổi từ {f(le['median_sharpe_net_oos']['1']['frozen'], 3)} sang {f(le['median_sharpe_net_oos']['1']['fixed'], 3)}", "artifact Kalman")
    need(f"là {f(max(le['max_abs_diff_pair'].values()), 3)}", "lệch lớn nhất")

    # 4.7 Sharpe mẫu trong so với mẫu ngoài (notebook 08)
    iv = J(tb / "is_vs_oos_sharpe.json"); mt = iv["methods"]
    assert iv["post_hoc"] and not iv["used_to_change_choices"]
    flips = [k for k in ("0a", "0b", "1", "3") if mt[k]["is_sharpe"] < 0 < mt[k]["oos_sharpe"]]
    assert flips == ["0a", "0b", "3"], f"các phương pháp đổi dấu đã thay đổi: {flips}"
    for k, who in (("0a", "OLS tĩnh"), ("0b", "OLS trượt"), ("3", "ML-β")):
        need(f"{who} từ {f(mt[k]['is_sharpe'], 3)} lên {f(mt[k]['oos_sharpe'], 3, True)}", f"4.7 {k}")
    need(f"Kalman vẫn âm ({f(mt['1']['is_sharpe'], 3)} và {f(mt['1']['oos_sharpe'], 3)})", "4.7 Kalman")
    b = mt["blend"]
    need(f"là {f(b['is_sharpe'], 3)} ở mẫu trong và {f(b['oos_sharpe'], 3, True)} ở mẫu ngoài", "4.7 trung bình đều")
    pm = iv["pairs_median"]
    assert [m for m in pm if pm[m]["is_median"] < 0 < pm[m]["oos_median"]] == ["0a"], "trung vị 28 cặp: số phương pháp đổi dấu đã đổi"
    need(f"từ {f(pm['0a']['is_median'], 3)} lên {f(pm['0a']['oos_median'], 3, True)}", "4.7 trung vị 28 cặp")
    yr = b["yearly"]
    assert sum(yr[str(y)] < 0 for y in range(2021, 2026)) == 4, "số năm âm trong 2021-2025 đã đổi"
    for y in range(2021, 2027):
        need(f"{f(yr[str(y)], 2, True)} năm {y}", f"4.7 năm {y}")
    need(f"khoảng {f(iv['se_iid_162_at_zero'])} nếu", "4.7 SE iid"); need(f"bootstrap cho {f(b['se_boot_oos'])} ", "4.7 SE bootstrap")
    w = b["windows"]
    need(f"{w['n']:,}".replace(",", ".") + " cửa sổ", "4.7 số cửa sổ"); need(f"từ {f(w['min'])} đến {f(w['max'], 2, True)} với trung vị {f(w['median'])}", "4.7 khoảng cửa sổ")
    need(f"{f(b['oos_sharpe'], 2, True)} nằm trong khoảng này; {f(w['share_ge_pct'], 1)}% số cửa sổ", "4.7 vị trí mẫu ngoài")
    need(f"{w['blocks_ge'].split('/')[0]} trong {w['blocks_ge'].split('/')[1]} khối", "4.7 khối không chồng lấn")
    assert all(mt[k]["windows"]["within"] for k in ("0a", "0b", "1", "3")), "mẫu ngoài không còn nằm trong phân phối mẫu trong"
    assert [k for k in ("0a", "0b", "1", "3") if mt[k]["windows"]["share_ge_pct"] < 5] == ["0b", "3"], "tập phương pháp ở đuôi trên đã đổi"
    for k, who in (("0a", "OLS tĩnh"), ("0b", "OLS trượt"), ("1", "Kalman"), ("3", "ML-β")):
        need(f"{f(mt[k]['windows']['share_ge_pct'], 1)}% với {who}", f"4.7 đuôi {k}")
    need(f"p = {f(b['p_two_sided'])} với trung bình đều", "4.7 p trung bình đều"); need(f"p = {f(mt['0b']['p_two_sided'])} với OLS trượt", "4.7 p OLS trượt")
    assert min(mt[k]["p_two_sided"] for k in mt) == mt["0b"]["p_two_sided"] and all(mt[k]["p_two_sided"] > .05 for k in mt), "kiểm định z đã đổi kết luận"

    # ---------------- hình thức ----------------
    style = []
    if "\u2014" in text or "\u2013" in text:
        style.append("còn dấu gạch ngang dài (— hoặc –)")
    if re.search(r"\bML-K\b|ml_kalman|notebook ?0?3|branch_2", text, re.I):
        style.append("nhắc nhánh đã loại khỏi chuyên đề")
    if re.search(r"^\s*[-*+] ", text, re.M):
        style.append("có gạch đầu dòng")
    if "**" in text or re.search(r"(?<!\w)_[^_\n]+_(?!\w)", text):
        style.append("có in đậm/in nghiêng trong nội dung")
    if re.search(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]", text):
        style.append("có emoji hoặc biểu tượng")
    if re.search(r"\b(tôi|chúng ta|chúng tôi)\b", text, re.I):
        style.append("dùng ngôi thứ nhất")
    if re.search(r"(bảng|đồ thị|hình) (dưới đây|sau|trên)\b", text, re.I):
        style.append("tham chiếu bảng/hình không nêu số")
    if re.search(r"^#{1,4} +([IVX]+\.|[a-zA-Z]\.)\s", text, re.M):
        style.append("đánh số mục bằng số La Mã hoặc chữ cái")
    heads = re.findall(r"^(#{2,3}) +(\d+(?:\.\d+)*)\.? ", text, re.M)
    sec_n = {}
    for h, num in heads:
        if h == "###":
            sec_n.setdefault(num.rsplit(".", 1)[0], []).append(num)
    for parent, kids in sec_n.items():
        if len(kids) < 2:
            style.append(f"nhóm tiểu mục {parent} chỉ có {len(kids)} tiểu mục")
    tabs = [int(x) for x in re.findall(r"^Bảng (\d+)\.", text, re.M)]
    if tabs != list(range(1, len(tabs) + 1)):
        style.append(f"bảng không đánh số liên tục: {tabs}")
    blocks = re.split(r"\n(?=Bảng \d+\. )", text)[1:]
    for b in blocks:
        if "\nNguồn: " not in b.split("\n\n##")[0] and "\nNguồn:" not in b:
            style.append("bảng thiếu dòng Nguồn: " + b.splitlines()[0][:40])
    for n in tabs:
        if not re.search(rf"(?<!^)(Bảng {n}\b)", text.replace(f"Bảng {n}. ", "", 1)):
            style.append(f"Bảng {n} không được nhắc đến bằng số trong văn bản")
    for ab_ in ("OLS", "HOSE", "HE", "MDD"):
        pos = text.find(ab_)
        first = re.search(rf"\({ab_}\)", text)
        if pos >= 0 and (not first or first.start() > pos + 200):
            style.append(f"viết tắt {ab_} chưa được giải thích ở lần đầu")
    for t in re.findall(r"^\|.*\|$", text, re.M):
        pass

    for m in missing:
        print("SAI SỐ:", m)
    for s in style:
        print("HÌNH THỨC:", s)
    print(f"Đã kiểm {n_checked} chuỗi số liệu; sai số: {len(missing)}; vi phạm hình thức: {len(style)}")
    return 1 if missing or style else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "real"))
