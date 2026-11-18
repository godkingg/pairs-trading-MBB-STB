"""Dashboard BACKTEST: trang riêng, chỉ dùng trên máy, tách hẳn khỏi thẻ khuyến nghị gửi đi.

Đọc số liệu đã đóng băng trong outputs/<mode>/ (không tính lại backtest) và dựng MỘT file HTML (CSS, SVG, JS nhỏ nội tuyến).
OLS tĩnh là phương pháp trọng tâm và mở sẵn; bấm tab để xem phương pháp khác. Mục "Giới hạn và lưu ý" chứa các disclaimer
đã được chuyển khỏi thẻ gửi đi.

    python dashboard/backtest.py [mode] [--out dashboard/local/backtest.html] [--nav]
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from dashboard import render, svg
from src import compare as CP
from src import config as C
from src import regime as RG
from src.live import METHODS, NAMES
from src.recommend import vn, vn_date, vn_int

e = html.escape
CL = render.C
COLOR = {"0a": CL["grey"], "0b": CL["blue"], "1": CL["amber"], "3": CL["pink"]}
MINUS = "\u2212"
REQUIRED = ["pair_summary.csv", "main_pair_equity_oos.csv", "is_vs_oos_sharpe.json", "sensitivity.csv", "l2_long_only.csv", "layer1_descriptive.csv",
            "layer1_main.csv", "layer2_main_pair.csv", "verdict.csv", "hedge_efficiency_is.csv", "data_summary.json"]

EXTRA_CSS = f"""
.claim{{font:700 18px/1.4 inherit;margin:0 0 10px}} h2.sec{{margin:30px 0 6px}}
.tag{{display:inline-block;font-size:12px;font-weight:800;padding:3px 8px;border-radius:5px;background:{CL['panel2']};border:1px solid {CL['border']};color:{CL['amber']};margin-left:8px;vertical-align:middle}}
.small table{{min-width:0}} .small th,.small td{{padding:9px 12px}}
.lim{{margin:0;padding-left:22px}} .lim li{{margin:0 0 12px;line-height:1.55}} .lim b{{color:{CL['text']}}}
details.d{{margin-top:12px}} details.d summary{{cursor:pointer;min-height:44px;display:flex;align-items:center;color:{CL['blue']};font-weight:700}}
.key{{display:flex;gap:18px;flex-wrap:wrap;color:{CL['muted']};font-size:14px;margin:0 0 6px}} .key i{{display:inline-block;width:14px;height:14px;border-radius:3px;vertical-align:-2px;margin-right:6px}}
.pill{{font-weight:800;padding:2px 8px;border-radius:5px;background:{CL['panel2']}}}
"""


# ------------------------------------------------------------------ tải số liệu
def load(mode: str = "real") -> dict:
    out = C.out_dir(mode)
    tb = out / "tables"
    miss = [f for f in REQUIRED if not (tb / f).exists()] + [f for f in ("coint_table.csv", "main_pair.json", "declared_params.json") if not (out / f).exists()]
    if miss:
        raise FileNotFoundError(f"Thiếu {', '.join(miss)} trong {out}. Chạy notebook 01 đến 08 và `python tools/export_research_tables.py {mode}` trước.")
    J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
    mp, dp, ds, iv = J(out / "main_pair.json"), J(out / "declared_params.json"), J(tb / "data_summary.json"), J(tb / "is_vs_oos_sharpe.json")
    ps = pd.read_csv(tb / "pair_summary.csv", dtype={"method": str})
    num = ["sharpe_gross", "sharpe_net", "pnl_gross", "pnl_cost", "pnl_net", "max_dd", "hit_rate", "n_trades"]
    methods = {}
    dfs, _ = CP.load_branches(out)
    for m in METHODS:
        d = {"name": NAMES[m], "med": {}, "main": {}}
        for seg in ("IS", "OOS"):
            g = ps[(ps["method"] == m) & (ps["segment"] == seg)]
            d["med"][seg] = g[num].median().to_dict()
            d["main"][seg] = g[g["pair"] == mp["pair"]].iloc[0][num].to_dict()
        d["yearly"] = {int(k): v for k, v in iv["methods"][m]["yearly"].items()}
        d["windows"] = iv["methods"][m]["windows"]
        d["z"] = {"p": iv["methods"][m]["p_two_sided"], "se_iid_oos": iv["methods"][m]["se_iid_oos"], "se_boot_oos": iv["methods"][m]["se_boot_oos"]}
        g = dfs[m][dfs[m]["pair"] == mp["pair"]].set_index("date")
        isn, oos = RG.split_is_oos(g)
        d["rolling"] = RG.rolling_sharpe(isn, len(oos)).tolist()
        methods[m] = d
    eq = pd.read_csv(tb / "main_pair_equity_oos.csv", index_col=0)
    sens = pd.read_csv(tb / "sensitivity.csv", dtype={"nhánh": str})
    lo = pd.read_csv(tb / "l2_long_only.csv", dtype={"nhánh": str}).set_index("nhánh")
    for m in METHODS:
        methods[m]["sens"] = {r["giả định"]: r["median_pairs"] for _, r in sens[sens["nhánh"] == m].iterrows()}
        methods[m]["long_only"] = {"sharpe": float(lo.loc[m, "median_Sharpe_pairs"]), "p": float(lo.loc[m, "p(random ≥ actual)"]), "n": int(lo.loc[m, "n_episodes"]),
                                   "ret": float(lo.loc[m, "mean_episode_ret"]), "rand": float(lo.loc[m, "mean_random_hold"])}
    cmp_rows = []
    for fname, main in (("layer1_main.csv", True), ("layer1_descriptive.csv", False)):
        t = pd.read_csv(tb / fname, index_col=0)
        v = pd.read_csv(tb / "verdict.csv", index_col=0)
        for key, r in t.iterrows():
            a, b = [x.strip() for x in key.split(MINUS)]
            if a in METHODS and b in METHODS:
                cmp_rows.append({"a": a, "b": b, "median": float(r["median"]), "lo": float(r["ci95_lo"]), "hi": float(r["ci95_hi"]),
                                 "main": main, "verdict": v.loc[key, "kết luận"].capitalize() if main else "Chỉ mô tả, chưa hiệu chỉnh đa kiểm định"})
    ct = pd.read_csv(out / "coint_table.csv")
    return {"mode": mode, "pair": mp["pair"], "sym_y": mp["sym_y"], "sym_x": mp["sym_x"], "p": dp, "ds": ds, "iv": iv, "methods": methods,
            "equity": {"dates": list(eq.index), "series": {m: (100 * eq[m]).tolist() for m in METHODS}},
            "cmp": cmp_rows, "he": pd.read_csv(tb / "hedge_efficiency_is.csv").to_dict("records"), "coint": ct.to_dict("records"),
            "ml": J(tb / "ml_beta_oracle.json") if (tb / "ml_beta_oracle.json").exists() else None,
            "last_session": J(tb / "last_session_effect.json") if (tb / "last_session_effect.json").exists() else None}


# ------------------------------------------------------------------ câu chữ tính từ dữ liệu
def drop_text(g: float, n: float) -> str:
    if g > 0.25 and n >= 0:
        return f"giảm {vn((g - n) / g * 100, 0)}% so với trước phí"
    return f"trước phí {vn(g, 2, True)}, sau phí {vn(n, 2, True)}"


def limits(D: dict) -> list[str]:
    """Các disclaimer đã chuyển từ thẻ gửi đi sang đây. Mọi con số lấy từ dữ liệu."""
    ct, mp, M, ds = D["coint"], D["pair"], D["methods"], D["ds"]
    n = len(ct)
    n_raw, n_bf, n_bh = (sum(1 for r in ct if r[k] < .05) for k in ("p_value", "p_bonf", "p_bh"))
    sel = next(r for r in ct if r["pair"] == mp)
    st, kal = M["0a"], M["1"]
    mains = [M[m]["main"]["OOS"]["n_trades"] for m in METHODS]
    out = [
        f"<b>Cặp {e(mp)} chưa qua kiểm định đồng liên kết sau hiệu chỉnh.</b> {n_raw}/{n} cặp có p thô dưới 0,05 (kỳ vọng ngẫu nhiên khoảng {vn(n * .05, 1)}), "
        f"nhưng {n_bf}/{n} qua Bonferroni và {n_bh}/{n} qua Benjamini-Hochberg. {e(mp)} chỉ là cặp có p thấp nhất (p thô {vn(sel['p_value'], 4)}, Bonferroni {vn(sel['p_bonf'], 4)}, BH {vn(sel['p_bh'], 4)}). "
        "Hãy coi tín hiệu là tín hiệu thống kê, không phải bằng chứng về quan hệ cân bằng dài hạn.",
        f"<b>Beta động chưa chứng tỏ hơn beta tĩnh, và bản thân OLS tĩnh cũng chưa được chứng minh.</b> Sharpe ròng ngoài mẫu (trung vị {n} cặp): OLS tĩnh {vn(st['med']['OOS']['sharpe_net'], 2, True)}, "
        f"OLS trượt {vn(M['0b']['med']['OOS']['sharpe_net'], 2, True)}, Kalman {vn(kal['med']['OOS']['sharpe_net'], 2, True)}, ML-β {vn(M['3']['med']['OOS']['sharpe_net'], 2, True)}. "
        "Mức dương của OLS tĩnh nhỏ và không có ý nghĩa thống kê; OLS tĩnh lại được ước lượng trên chính mẫu trong nên thuận lợi trong mẫu trong. "
        "Kalman và ML-β phòng hộ tốt hơn ở mẫu trong nhưng điều đó chưa chuyển thành Sharpe tốt hơn.",
        f"<b>Chi phí bào mòn phần lớn lợi nhuận gộp.</b> OLS tĩnh ngoài mẫu: {drop_text(st['med']['OOS']['sharpe_gross'], st['med']['OOS']['sharpe_net'])} (phí {vn(D['p']['FEE'] * 100, 2)}% mỗi chân mỗi lần giao dịch).",
        f"<b>Mẫu ngoài ngắn và rất ít lệnh.</b> {D['ds']['n_oos']} phiên ({vn_date(D['ds']['oos_first'])} đến {vn_date(D['ds']['last'])}); {e(mp)} chỉ có {int(min(mains))} đến {int(max(mains))} lệnh mỗi phương pháp. "
        f"Sai số chuẩn của một Sharpe trên {D['ds']['n_oos']} phiên khoảng {vn(D['iv']['se_iid_162_at_zero'], 2)}, nên chênh lệch cỡ 0,1 giữa hai phương pháp gần như không mang thông tin.",
        "<b>Ngưỡng vào lệnh 2 và ra lệnh 0 được chọn sau khi đã xem mẫu ngoài.</b> Thiết kế đầu dùng 1,5 và 0,5. Vì vậy kết quả ngoài mẫu chỉ được đọc như mô tả, không như kiểm định thuần túy.",
        "<b>Phân tích Sharpe theo năm và phân phối cửa sổ cũng làm sau khi đã xem mẫu ngoài</b> (notebook 08). Chúng chỉ mô tả và không được dùng để đổi bất kỳ lựa chọn nào.",
        "<b>Cắt lỗ z = ∓3 và giá cắt trên thẻ khuyến nghị KHÔNG nằm trong các kết quả ở đây.</b> Chiến lược của chuyên đề không có cắt lỗ, nên chưa có số liệu nào cho quy tắc này; hiệu quả của nó chưa được kiểm chứng.",
        f"<b>Chân bán khống chưa khả thi phổ biến tại Việt Nam.</b> Chiến lược đầy đủ (mua và bán) chỉ dùng để so sánh phương pháp. Khi chỉ giữ chân mua, "
        f"Sharpe ròng trung vị của OLS tĩnh là {vn(st['long_only']['sharpe'], 2, True)} và xác suất mua giữ ngẫu nhiên cùng độ dài không kém là {vn(st['long_only']['p'], 2)}: chưa có lợi thế rõ.",
        "<b>Phí và khả năng thực thi là giả định.</b> Mức phí chưa có nguồn đối chiếu; chưa tính thuế, phí lưu ký, biên độ trần sàn; quy tắc T+ chưa xác minh. Khối lượng trên thẻ khuyến nghị là quy ước trình bày (vốn giả định chia theo β, làm tròn lô 100), không phải kết quả nghiên cứu.",
        f"<b>Danh sách mã cố định và các ngân hàng phụ thuộc lẫn nhau.</b> {ds['n_symbols']} mã còn lại sau khi loại {e(', '.join(ds['dropped']))} vì thiếu dữ liệu; có thể có thiên lệch sống sót; bootstrap theo mã chỉ giảm bớt phụ thuộc chéo.",
    ]
    ls = D.get("last_session")
    if ls:
        out.append(f"<b>Pipeline nghiên cứu ép vị thế về 0 ở phiên cuối của dữ liệu</b> ({vn_date(ds['last'])}). Ảnh hưởng nhỏ (Sharpe ròng trung vị của Kalman đổi từ {vn(ls['median_sharpe_net_oos']['1']['frozen'], 3)} sang {vn(ls['median_sharpe_net_oos']['1']['fixed'], 3)}, các phương pháp khác gần như không đổi) và số liệu đóng băng được giữ nguyên.")
    out.append("<b>Công cụ nghiên cứu, KHÔNG phải khuyến nghị đầu tư.</b> Kết quả quá khứ không bảo đảm kết quả tương lai.")
    return out


# ------------------------------------------------------------------ hiển thị
def _kpi(label: str, value: str, ctx: str, cls: str = "") -> str:
    return f'<div class="box kpi"><div class="lbl">{e(label)}</div><div class="val {cls}">{value}</div><div class="ctx">{ctx}</div></div>'


def _table(head: list[str], rows: list[list[str]], small: bool = True) -> str:
    h = "".join(f"<th>{e(x)}</th>" for x in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="tw{" small" if small else ""}"><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


def _panel(D: dict, m: str, hidden: bool) -> str:
    d, n_oos = D["methods"][m], D["ds"]["n_oos"]
    mi, mo, pi, po = d["med"]["IS"], d["med"]["OOS"], d["main"]["IS"], d["main"]["OOS"]
    ent = D["pair"].replace("-", "–")
    yrs = d["yearly"]
    neg_is = sum(1 for y in range(2021, 2026) if yrs[y] < 0)
    w = d["windows"]
    se = RG.se_sharpe_iid(0.0, 250)
    # --- kết luận
    tone = "hold" if mo["sharpe_net"] > 0 else "flat"
    hero = (f'<section class="box hero {tone}"><div class="big">Sharpe ròng ngoài mẫu {vn(mo["sharpe_net"], 2, True)}, trong mẫu {vn(mi["sharpe_net"], 2, True)}</div>'
            f'<div class="sub">{e(d["name"])} · trung vị {len(D["coint"])} cặp · phí làm Sharpe ngoài mẫu {drop_text(mo["sharpe_gross"], mo["sharpe_net"])}.</div></section>')
    kp = [_kpi("Sharpe ròng ngoài mẫu", vn(mo["sharpe_net"], 2, True), f"trung vị {len(D['coint'])} cặp · trong mẫu {vn(mi['sharpe_net'], 2, True)}", "b"),
          _kpi("Sharpe trước phí", vn(mo["sharpe_gross"], 2, True), f"ngoài mẫu · sau phí {vn(mo['sharpe_net'], 2, True)}"),
          _kpi(f"{ent} ngoài mẫu", vn(po["sharpe_net"], 2, True), f"lãi ròng {vn(po['pnl_net'] * 100, 1, True)}% · {int(po['n_trades'])} lệnh"),
          _kpi("Sụt giảm tối đa", vn(mo["max_dd"] * 100, 1) + "%", f"trung vị ngoài mẫu · tỷ lệ thắng {vn(mo['hit_rate'] * 100, 0)}%")]
    # --- biểu đồ 1: phí
    c1 = svg.bars(["Trong mẫu", "Ngoài mẫu"], [{"label": "Trước phí", "color": CL["muted"], "values": [mi["sharpe_gross"], mo["sharpe_gross"]]},
                                              {"label": "Sau phí", "color": CL["text"], "values": [mi["sharpe_net"], mo["sharpe_net"]]}],
                  height=240, aria=f"Sharpe trước và sau phí của {d['name']}, trong mẫu và ngoài mẫu")
    k1 = (f'<span><i style="background:{CL["muted"]}"></i>Trước phí</span><span><i style="background:{CL["text"]}"></i>Sau phí</span>')
    below = [s for s, (g, nn) in (("trong mẫu", (mi["sharpe_gross"], mi["sharpe_net"])), ("ngoài mẫu", (mo["sharpe_gross"], mo["sharpe_net"]))) if nn < g]
    cl1 = f"Sharpe sau phí thấp hơn trước phí {'ở cả hai giai đoạn' if len(below) == 2 else 'ở ' + below[0] if below else 'không'}."
    # --- biểu đồ 2: theo năm
    ylab = [("2020*" if y == 2020 else "2026*" if y == 2026 else str(y)) for y in sorted(yrs)]
    c2 = svg.bars(ylab, [{"label": d["name"], "color": COLOR[m], "values": [yrs[y] for y in sorted(yrs)]}], band=(-se, se), height=250,
                  aria=f"Sharpe ròng theo năm của {d['name']} trên cặp {D['pair']}")
    cl2 = f"{neg_is}/5 năm mẫu trong (2021 đến 2025) âm; năm 2026 (mẫu ngoài, mới {n_oos} phiên) {vn(yrs[2026], 2, True)}."
    # --- biểu đồ 3: phân phối cửa sổ
    c3 = svg.hist(d["rolling"], po["sharpe_net"], marker_label=f"Ngoài mẫu {vn(po['sharpe_net'], 2, True)}", height=230,
                  aria=f"Phân phối Sharpe của các cửa sổ {n_oos} phiên trong mẫu trong của {d['name']}, so với Sharpe ngoài mẫu")
    tail = w["share_ge_pct"] < 5
    cl3 = (f"Sharpe ngoài mẫu {'nằm trong' if w['within'] else 'nằm NGOÀI'} khoảng của mẫu trong ({vn(w['min'], 2, True)} đến {vn(w['max'], 2, True)}); "
           f"{vn(w['share_ge_pct'], 1)}% số cửa sổ có Sharpe không thấp hơn{', tức ở đuôi trên' if tail else ''}.")
    # --- biểu đồ 4: P&L tích lũy
    eq = D["equity"]
    c4 = svg.lines(eq["dates"], [{"label": d["name"], "color": COLOR[m], "values": eq["series"][m]}], height=250,
                   aria=f"P&L ròng tích lũy ngoài mẫu của {d['name']} trên cặp {D['pair']}")
    fin = eq["series"][m][-1]
    cl4 = f"Sau phí, {ent} {'lãi' if fin > 0 else 'lỗ'} {vn(abs(fin), 1)}% vốn gộp sau {n_oos} phiên với {int(po['n_trades'])} lệnh: số lệnh quá ít để kết luận."
    # --- độ nhạy
    sens = d["sens"]
    order = [("phí ×0", "Không phí"), ("phí ×1", "Phí hiện tại"), ("phí ×2", "Phí gấp đôi"), ("phí vay 3%", "Phí vay 3%/năm"), ("phí vay 6%", "Phí vay 6%/năm")]
    t5 = _table(["Giả định", "Sharpe ròng ngoài mẫu"], [[lab, vn(sens[k], 2, True)] for k, lab in order if k in sens])
    cl5 = f"Nhân đôi phí đưa Sharpe ròng từ {vn(sens['phí ×1'], 2, True)} xuống {vn(sens['phí ×2'], 2, True)}."
    lo = d["long_only"]
    cl6 = (f"Chỉ giữ chân mua: Sharpe ròng trung vị {vn(lo['sharpe'], 2, True)}; lợi suất mỗi lượt giữ {vn(lo['ret'] * 100, 2, True)}% so với {vn(lo['rand'] * 100, 2, True)}% của mua giữ ngẫu nhiên "
           f"cùng độ dài (xác suất mua giữ không kém: {vn(lo['p'], 2)}, {lo['n']} lượt).")
    se_txt = (f"Sai số chuẩn của một Sharpe trên {n_oos} phiên khoảng {vn(d['z']['se_iid_oos'], 2)} (bootstrap {vn(d['z']['se_boot_oos'], 2)}); "
              f"kiểm định chênh lệch Sharpe ngoài mẫu và trong mẫu cho p = {vn(d['z']['p'], 2)}.")
    return (f'<section class="panel-sec" id="p-{m}" data-m="{m}" role="tabpanel" aria-labelledby="t-{m}" tabindex="0"{" hidden" if hidden else ""}>{hero}'
            f'<div class="kpis">{"".join(kp)}</div>'
            f'<h2 class="sec">1. PHÍ LÀM SHARPE GIẢM BAO NHIÊU</h2><section class="box"><p class="claim">{e(cl1)}</p><div class="key">{k1}</div>{c1}</section>'
            f'<h2 class="sec">2. SHARPE RÒNG THEO NĂM, {e(ent)}<span class="tag">mô tả, làm sau khi xem mẫu ngoài</span></h2>'
            f'<section class="box"><p class="claim">{e(cl2)}</p><div class="key"><span><i style="background:{COLOR[m]}"></i>{e(d["name"])}</span><span><i style="background:{CL["muted"]};opacity:.4"></i>±1 sai số chuẩn của một năm (250 phiên)</span><span>* năm không đủ 250 phiên</span></div>{c2}</section>'
            f'<h2 class="sec">3. SHARPE NGOÀI MẪU NẰM Ở ĐÂU TRONG MẪU TRONG, {e(ent)}<span class="tag">mô tả, làm sau khi xem mẫu ngoài</span></h2>'
            f'<section class="box"><p class="claim">{e(cl3)}</p><div class="key"><span>Mỗi cột: các cửa sổ {n_oos} phiên liên tiếp trong mẫu trong (chồng lấn, không độc lập)</span></div>{c3}<p class="sub" style="color:{CL["muted"]};font-size:14px">{e(se_txt)}</p></section>'
            f'<h2 class="sec">4. LÃI LỖ RÒNG TÍCH LŨY NGOÀI MẪU, {e(ent)}</h2><section class="box"><p class="claim">{e(cl4)}</p>{c4}</section>'
            f'<h2 class="sec">5. ĐỘ NHẠY CHI PHÍ VÀ CHÂN MUA</h2><section class="box"><p class="claim">{e(cl5)}</p>{t5}<p class="sub" style="color:{CL["muted"]};font-size:14px;margin-top:12px">{e(cl6)}</p></section>'
            f'</section>')


def _compare(D: dict) -> str:
    rows = []
    for r in D["cmp"]:
        sig = "không chứa 0" if (r["lo"] > 0 or r["hi"] < 0) else "chứa 0"
        rows.append([f'{e(NAMES[r["a"]])} {MINUS} {e(NAMES[r["b"]])}', vn(r["median"], 2, True), f'[{vn(r["lo"], 2, True)}; {vn(r["hi"], 2, True)}] ({sig})', e(r["verdict"])])
    he = {(h["a"], h["b"]): h for h in D["he"]}
    k, ml = he[("1", "0b")], he[("3", "0b")]
    return (f'<h2 class="sec">SO VỚI CÁC PHƯƠNG PHÁP KHÁC</h2><section class="box">'
            f'<p class="claim">Kalman và ML-β phòng hộ tốt hơn OLS trượt ở mẫu trong (giảm {vn(k["reduction_pct"], 0)}% và {vn(ml["reduction_pct"], 0)}% phương sai), nhưng điều đó chưa chuyển thành Sharpe ròng tốt hơn ngoài mẫu.</p>'
            f'{_table(["Chênh lệch Sharpe ròng ngoài mẫu (a − b)", "Trung vị 28 cặp", "Khoảng tin cậy 95%", "Kết luận"], rows)}'
            f'<p class="sub" style="color:{CL["muted"]};font-size:14px;margin-top:10px">Hai so sánh chính (ML-β với Kalman và với OLS trượt) dùng hiệu chỉnh Bonferroni ×4; các dòng còn lại chỉ mô tả.</p></section>')


def _coint(D: dict) -> str:
    ct = D["coint"]
    n = len(ct)
    n_raw, n_bf, n_bh = (sum(1 for r in ct if r[k] < .05) for k in ("p_value", "p_bonf", "p_bh"))
    rows = [[f'<b>{e(r["pair"])}</b>' if r["pair"] == D["pair"] else e(r["pair"]), vn(r["p_value"], 4), vn(r["p_bonf"], 4), vn(r["p_bh"], 4)] for r in ct]
    return (f'<h2 class="sec">ĐỒNG LIÊN KẾT: {n_bf}/{n} CẶP QUA KIỂM ĐỊNH</h2><section class="box">'
            f'<p class="claim">{n_raw}/{n} cặp có p thô dưới 0,05 (kỳ vọng ngẫu nhiên khoảng {vn(n * .05, 1)}), nhưng {n_bf}/{n} qua Bonferroni và {n_bh}/{n} qua Benjamini-Hochberg.</p>'
            f'<details class="d"><summary>Xem bảng {n} cặp</summary>{_table(["Cặp", "p thô", "p Bonferroni", "p BH"], rows)}</details></section>')


def render_backtest(D: dict, nav: bool = False) -> str:
    M, ds = D["methods"], D["ds"]
    order = ["0a"] + [m for m in METHODS if m != "0a"]
    tabs = ('<div class="tabs" role="tablist" aria-label="Chọn phương pháp ước lượng hệ số phòng hộ">' + "".join(
        f'<button class="tab" role="tab" id="t-{m}" data-m="{m}" aria-controls="p-{m}" aria-selected="{"true" if m == "0a" else "false"}" tabindex="{0 if m == "0a" else -1}">'
        f'{e(NAMES[m])}<span class="tc n">ngoài mẫu {vn(M[m]["med"]["OOS"]["sharpe_net"], 2, True)}</span></button>' for m in order) + '</div>'
        '<div class="tabnote">OLS tĩnh là phương pháp trọng tâm. Các phương pháp còn lại chưa chứng minh được hiệu quả hơn nên chỉ để tham khảo; '
        'bản thân OLS tĩnh cũng chưa được kiểm chứng đầy đủ (xem mục Giới hạn và lưu ý).</div>')
    panels = "".join(_panel(D, m, m != "0a") for m in order)
    lim = "".join(f"<li>{x}</li>" for x in limits(D))
    ent = D["pair"].replace("-", "–")
    noscript = "<noscript><style>[hidden]{display:block!important}.tabs,.tabnote{display:none}</style></noscript>"
    return (f'<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>Backtest {e(ent)}</title><style>{render.CSS}{EXTRA_CSS}</style>{noscript}</head><body>{render.nav_html("backtest") if nav else ""}<div class="wrap">'
            f'<header class="box"><div><h1>BACKTEST · PAIRS TRADING {e(ent)}</h1>'
            f'<div class="sub">Số liệu đóng băng đến {vn_date(ds["last"])} · mẫu trong {vn_int(ds["n_is"])} phiên (đến {vn_date(ds["is_last"])}) · mẫu ngoài {vn_int(ds["n_oos"])} phiên · '
            f'{len(D["coint"])} cặp từ {ds["n_symbols"]} ngân hàng VN30 · phí {vn(D["p"]["FEE"] * 100, 2)}%/chân</div></div><span class="chip grey">ĐÃ ĐÓNG BĂNG</span></header>'
            f'{tabs}<div style="margin-top:4px">{panels}</div>{_compare(D)}{_coint(D)}'
            f'<h2 class="sec" id="gioi-han">GIỚI HẠN VÀ LƯU Ý</h2><section class="box" style="border-color:{CL["amber"]}"><ul class="lim">{lim}</ul></section>'
            f'<div style="margin-top:22px"><div class="foot">Nguồn: kết quả chạy mô hình đã đóng băng (outputs/{e(D["mode"])}/), không tính lại ở đây; từng con số được đối chiếu với docs/research_note.md. '
            f'Giá: vnstock (DNSE). Sharpe năm hóa với lãi suất phi rủi ro bằng 0, tính trên mọi phiên kể cả phiên không giữ vị thế.</div></div></div><script>{render.JS}</script></body></html>')


def build(mode: str = "real", out: Path | None = None, nav: bool = False) -> Path:
    out = Path(out or ROOT / "dashboard" / "local" / "backtest.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_backtest(load(mode), nav=nav), encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", nargs="?", default="real")
    ap.add_argument("--out", default=None)
    ap.add_argument("--nav", action="store_true", help="thêm thanh chuyển sang trang khuyến nghị (cần khuyen-nghi.html cùng thư mục)")
    a = ap.parse_args()
    print("Đã ghi", build(a.mode, a.out, a.nav))
