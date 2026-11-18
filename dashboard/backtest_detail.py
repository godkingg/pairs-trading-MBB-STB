"""Dashboard BACKTEST CHI TIẾT: chỉ chạy trên máy, KHÔNG bao giờ gửi lên Discord hay đưa vào báo cáo định kỳ.

Khác `dashboard/backtest.py` (tóm tắt kết quả đã đóng băng của chuyên đề), trang này đi vào chi tiết từng phương pháp:
chỉ số theo giai đoạn (trong mẫu, ngoài mẫu, phiên mới, 60 phiên gần nhất), lãi lỗ cộng dồn, sụt giảm, lãi lỗ theo tháng,
TỪNG LỆNH, bảng mọi cặp, và so sánh bốn phương pháp. Chọn phương pháp bằng tab (hoặc `#0b`, `#1`, `#3` trên địa chỉ), và
`--focus` / `--methods` trên dòng lệnh. Hai nguồn số liệu:
  * không tải giá (`--no-fetch`): đọc thẳng file nhánh đóng băng của nghiên cứu, không tính lại, chạy trong vài giây;
  * có dữ liệu mới: tải giá, nối phiên mới, chạy lại pipeline (xem tools/backtest_report.py); các phiên sau bản đóng băng
    được tách thành giai đoạn "Phiên mới" và KHÔNG thuộc kết quả của chuyên đề.

    python tools/backtest_report.py [--no-fetch] [--focus 0b] [--methods 0a,1] [--pair MBB-STB]
"""
from __future__ import annotations

import html
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dashboard import backtest as BT  # noqa: E402
from dashboard import render, svg  # noqa: E402
from src import btdetail as BD  # noqa: E402
from src import compare as CP  # noqa: E402
from src import config as C  # noqa: E402
from src import regime as RG  # noqa: E402
from src.io_utils import read_json  # noqa: E402
from src.recommend import vn, vn_date, vn_int  # noqa: E402

e = html.escape
CL = render.C
COLOR = BT.COLOR
OUT_DEFAULT = ROOT / "dashboard" / "local" / "backtest-chi-tiet.html"
SEG_LABEL = dict(BD.SEGMENTS)
SEG_TAG = {"is": "trong mẫu", "oos": "ngoài mẫu", "new": "phiên mới"}

EXTRA_CSS = BT.EXTRA_CSS + f"""
.heat td{{text-align:center;padding:7px 6px;font-size:13.5px;min-width:54px}} .heat th{{text-align:center}} .heat td:first-child,.heat th:first-child{{text-align:left}}
.heat{{min-width:760px}} .tt{{min-width:780px;font-size:14.5px}} .tt td,.tt th{{padding:8px 9px}} .tt td:first-child,.tt th:first-child{{text-align:right;color:{CL['muted']}}}
.tt th:nth-child(2),.tt td:nth-child(2){{text-align:left}} .tt th:nth-child(3),.tt td:nth-child(3),.tt th:nth-child(4),.tt td:nth-child(4){{text-align:left}}
.local{{background:{CL['amber']}}} .seg{{font-size:11.5px;color:{CL['muted']};margin-left:6px}} .mt td:first-child,.mt th:first-child{{text-align:left}}
.sg th:nth-child(2),.sg td:nth-child(2){{text-align:right}} .sg table{{min-width:640px}} .mt{{min-width:640px}} .hl td{{background:{CL['panel2']};font-weight:700}} .okc{{color:{CL['green']}}} .badc{{color:{CL['red']}}}
"""


# ------------------------------------------------------------------ dữ liệu đầu vào
def make_data(mode: str, dfs: dict, *, frozen_last: pd.Timestamp | None, pair: str | None = None, methods: list[str] | None = None,
              focus: str | None = None, source: str = "frozen", fetch_status: str = "", integrity: dict | None = None,
              check: dict | None = None, now: datetime | None = None) -> dict:
    """Gói dữ liệu cho trang. `dfs`: {phương pháp: bảng P&L như file nhánh}. `frozen_last`: phiên cuối của bản đóng băng, chỉ khi có
    dữ liệu mới nối thêm (None: không có phiên mới)."""
    out = C.out_dir(mode)
    mp = read_json(out / "main_pair.json")
    dp = read_json(out / "declared_params.json")
    methods = [m for m in (methods or BD.METHODS) if m in dfs]
    if not methods:
        raise ValueError("Không có phương pháp nào để vẽ")
    pair = pair or mp["pair"]
    pairs = sorted(dfs[methods[0]]["pair"].unique())
    if pair not in pairs:
        raise ValueError(f"Cặp {pair!r} không có trong dữ liệu; các cặp có sẵn: {', '.join(pairs)}")
    focus = focus if focus in methods else ("0a" if "0a" in methods else methods[0])
    last = pd.Timestamp(dfs[methods[0]]["date"].max())
    has_new = frozen_last is not None and last > frozen_last
    fl = frozen_last if has_new else None
    reports, tables = {}, {}
    for m in methods:
        d = dfs[m]
        reports[m] = BD.pair_report(d[d["pair"] == pair], fl)
        tables[m] = BD.pairs_table(d, fl)
    return {"mode": mode, "pair": pair, "main_pair": mp["pair"], "pairs": pairs, "methods": methods, "focus": focus, "reports": reports, "tables": tables,
            "frozen_last": fl, "last": last, "has_new": has_new, "source": source, "fetch_status": fetch_status, "integrity": integrity or {}, "check": check or {},
            "p": dp, "now": (now or datetime.now()).strftime("%d/%m/%Y %H:%M")}


def load_frozen(mode: str = "real", pair: str | None = None, methods: list[str] | None = None, focus: str | None = None) -> dict:
    """Không tải giá, không tính lại: đọc file nhánh đóng băng của nghiên cứu."""
    out = C.out_dir(mode)
    need = [out / "main_pair.json", out / "declared_params.json"]
    miss = [p.name for p in need if not p.exists()] + [f"branch_{b}" for b in BD.METHODS if not any((out / f"branch_{b}{x}").exists() for x in (".parquet", ".csv.gz"))]
    if miss:
        raise FileNotFoundError(f"Thiếu {', '.join(miss)} trong {out}. Chạy notebook 01 đến 05 trước.")
    dfs, _ = CP.load_branches(out)
    return make_data(mode, {m: dfs[m] for m in BD.METHODS}, frozen_last=None, pair=pair, methods=methods, focus=focus,
                     fetch_status="không tải giá mới (--no-fetch): đọc kết quả đóng băng")


# ------------------------------------------------------------------ định dạng
def pct(x: float | None, d: int = 2, sign: bool = True) -> str:
    return "—" if x is None or not np.isfinite(x) else vn(100 * x, d, sign) + "%"


def cls(x: float | None) -> str:
    return "n" if x is None or not np.isfinite(x) or abs(x) < 1e-12 else "g" if x > 0 else "r"


def span(text: str, c: str) -> str:
    return f'<span class="{c}">{text}</span>'


def sh(x: float | None, d: int = 2) -> str:
    return "—" if x is None or not np.isfinite(x) else span(vn(x, d, True), cls(x))


def _segs_present(D: dict, R: dict) -> list[str]:
    return [k for k, _ in BD.SEGMENTS if R["segs"].get(k) and (k != "new" or D["has_new"])]


def _se_note(n: int) -> str:
    return f"Sai số chuẩn của một Sharpe trên {n} phiên khoảng {vn(RG.se_sharpe_iid(0.0, n), 2)}"


# ------------------------------------------------------------------ các khối
def _metrics_table(D: dict, m: str) -> str:
    R = D["reports"][m]
    ks = _segs_present(D, R)
    head = ["Chỉ số"] + [SEG_LABEL[k] for k in ks]
    S = {k: R["segs"][k] for k in ks}
    T = {k: R["tstats"][k] for k in ks}

    def row(label, f):
        return [label] + [f(S[k], T[k]) for k in ks]

    rows = [
        row("Khoảng ngày", lambda s, t: f'{vn_date(s["first"])} → {vn_date(s["last"])}'),
        row("Số phiên", lambda s, t: vn_int(s["n_days"])),
        row("Sharpe trước phí", lambda s, t: sh(s["sharpe_gross"])),
        row("Sharpe ròng", lambda s, t: sh(s["sharpe_net"])),
        row("Lãi lỗ ròng (% vốn gộp, cộng dồn)", lambda s, t: span(pct(s["total_net"]), cls(s["total_net"]))),
        row("Lãi lỗ trước phí", lambda s, t: pct(s["total_gross"])),
        row("Tổng phí", lambda s, t: pct(-s["total_cost"], 2, False)),
        row("Sụt giảm tối đa", lambda s, t: pct(s["max_dd"], 2, False)),
        row("Calmar (lãi ròng / sụt giảm tối đa)", lambda s, t: vn(s["calmar"], 2, True) if s["calmar"] is not None else "—"),
        row("Số lệnh vào (cách đếm của chuyên đề)", lambda s, t: vn_int(s["n_trades"])),
        row("Lệnh đã đóng, tính theo ngày vào", lambda s, t: vn_int(t["n"]) + (f' (+{t["n_open"]} đang mở)' if t["n_open"] else "")),
        row("Tỷ lệ lệnh thắng", lambda s, t: pct(t["win_rate"], 0, False)),
        row("Lãi trung bình lệnh thắng", lambda s, t: pct(t["avg_win"])),
        row("Lỗ trung bình lệnh thua", lambda s, t: pct(t["avg_loss"])),
        row("Hệ số lãi lỗ (tổng lãi / tổng lỗ)", lambda s, t: vn(t["profit_factor"], 2) if t["profit_factor"] is not None else "—"),
        row("Lãi lỗ kỳ vọng mỗi lệnh", lambda s, t: pct(t["expectancy"])),
        row("Số phiên giữ trung bình", lambda s, t: vn(t["avg_days"], 1) if t["avg_days"] is not None else "—"),
        row("Tỷ lệ phiên giữ vị thế", lambda s, t: pct(s["days_in_market"], 0, False)),
    ]
    return '<div class="sg">' + BT._table(head, rows, small=True) + "</div>"


def _heatmap(R: dict) -> str:
    mo = R["monthly"]
    if not mo:
        return ""
    mx = max([abs(v) for r in mo.values() for v in r["m"] if v is not None] + [1e-9])
    ths = "".join(f"<th>T{i}</th>" for i in range(1, 13)) + "<th>Cả năm</th>"
    body = []
    for y in sorted(mo):
        cells = []
        for v in mo[y]["m"]:
            if v is None:
                cells.append('<td style="color:' + CL["muted"] + '">·</td>')
            else:
                a = min(0.14 + 0.62 * abs(v) / mx, 0.76)
                col = "38,166,154" if v > 0 else "239,83,80" if v < 0 else "139,148,158"
                cells.append(f'<td style="background:rgba({col},{a:.2f})">{vn(v, 1, True)}</td>')
        t = mo[y]["total"]
        cells.append(f'<td class="{cls(t)}"><b>{vn(t, 1, True)}</b></td>')
        body.append(f"<tr><td>{y}</td>{''.join(cells)}</tr>")
    return f'<div class="tw small"><table class="heat"><thead><tr><th>Năm</th>{ths}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def _trade_rows(trades: list[dict]) -> str:
    out = []
    for t in trades:
        side = span(t["side"], "g" if t["side"].startswith("LONG") else "r")
        ex = f'{vn_date(t["exit"])} <small class="n">z {vn(t["exit_z"], 2, True)}</small>' if t["exit"] else span("đang mở", "b")
        out.append(f'<tr><td>{t["n"]}</td><td>{side}<span class="seg">{SEG_TAG[t["seg"]]}</span></td>'
                   f'<td>{vn_date(t["entry"])} <small class="n">z {vn(t["entry_z"], 2, True)}</small></td><td>{ex}</td>'
                   f'<td>{t["days"]}</td><td>{pct(t["gross"])}</td><td>{pct(-t["cost"], 2, False)}</td><td class="{cls(t["net"])}"><b>{pct(t["net"])}</b></td></tr>')
    return "".join(out)


def _trades(R: dict) -> str:
    tr = list(reversed(R["trades"]))
    head = "".join(f"<th>{h}</th>" for h in ["#", "Hướng", "Vào", "Ra", "Số phiên", "Lãi lỗ gộp", "Phí", "Lãi lỗ ròng"])
    tbl = lambda rows: f'<div class="tw"><table class="tt"><thead><tr>{head}</tr></thead><tbody>{_trade_rows(rows)}</tbody></table></div>'
    if not tr:
        return '<p class="sub">Chưa có lệnh nào.</p>'
    more = f'<details class="d"><summary>Xem toàn bộ {len(tr)} lệnh (mới nhất ở trên)</summary>{tbl(tr)}</details>' if len(tr) > 12 else ""
    return tbl(tr[:12]) + more


def _pairs_table(D: dict, m: str) -> str:
    t = D["tables"][m].copy()
    t = t.sort_values("sharpe_oos", ascending=False)
    cols = [("sharpe_is", "Sharpe trong mẫu"), ("sharpe_oos", "Sharpe ngoài mẫu")] + ([("sharpe_new", "Sharpe phiên mới")] if D["has_new"] else []) + \
           [("sharpe_recent", "Sharpe 60 phiên"), ("trades_oos", "Số lệnh ngoài mẫu"), ("mdd_oos", "Sụt giảm tối đa ngoài mẫu")]
    head = ["Cặp"] + [c for _, c in cols]
    rows = []
    med = ["<b>Trung vị các cặp</b>"] + [(sh(t[k].median()) if k.startswith("sharpe") else vn(t[k].median(), 1, False) + ("%" if k.startswith("mdd") else "")) for k, _ in cols]
    rows.append(med)
    for _, r in t.iterrows():
        lab = f"<b>{e(r['pair'])}</b>" if r["pair"] == D["pair"] else e(r["pair"])
        rows.append([lab] + [(sh(r[k]) if k.startswith("sharpe") else (vn(r[k], 1, False) + "%" if k.startswith("mdd") else vn_int(r[k]))) for k, _ in cols])
    n = len(t)
    return f'<details class="d"><summary>Xem bảng {n} cặp</summary>{BT._table(head, rows)}</details>'


def _markers(D: dict, R: dict) -> list[tuple[str, str]]:
    """Vạch đứng: đầu ngoài mẫu và (nếu có) đầu các phiên mới."""
    is_end = pd.Timestamp(C.IS_END).strftime("%Y-%m-%d")
    mk = []
    first_oos = next((d for d in R["dates"] if d > is_end), None)
    if first_oos:
        mk.append((first_oos, "Ngoài mẫu"))
    if D["has_new"]:
        nxt = next((d for d in R["dates"] if d > D["frozen_last"].strftime("%Y-%m-%d")), None)
        if nxt:
            mk.append((nxt, "Phiên mới"))
    return mk


def _panel(D: dict, m: str, hidden: bool) -> str:
    R, name, pair = D["reports"][m], BD.NAMES[m], D["pair"].replace("-", "–")
    S = R["segs"]
    so, si, sa, sn, sr = S["oos"], S["is"], S["all"], S.get("new"), S["recent"]
    to = R["tstats"]["oos"]
    fee = D["p"]["FEE"] * 100
    tone = "hold" if (so and so["sharpe_net"] > 0) else "flat"
    big = f'Sharpe ròng ngoài mẫu {vn(so["sharpe_net"], 2, True)}, trong mẫu {vn(si["sharpe_net"], 2, True)}' if so and si else "Chưa đủ dữ liệu"
    if D["has_new"] and sn:
        big += f' · {vn_int(sn["n_days"])} phiên mới {pct(sn["total_net"])}'
    hero = (f'<section class="box hero {tone}"><div class="big">{big}</div><div class="sub">{e(name)} · cặp {e(pair)} · {so["n_trades"] if so else 0} lệnh ngoài mẫu · '
            f'phí {vn(fee, 2)}%/chân · lãi lỗ tính theo % vốn gộp, cộng dồn</div></section>')
    k4 = sn if (D["has_new"] and sn) else sr
    k4lab = "Phiên mới" if (D["has_new"] and sn) else "60 phiên gần nhất"
    kp = [BT._kpi("Sharpe ròng ngoài mẫu", vn(so["sharpe_net"], 2, True), f'trong mẫu {vn(si["sharpe_net"], 2, True)} · toàn bộ {vn(sa["sharpe_net"], 2, True)}', "b"),
          BT._kpi("Lãi lỗ ròng ngoài mẫu", pct(so["total_net"]), f'trước phí {pct(so["total_gross"])} · phí {pct(-so["total_cost"], 2, False)}'),
          BT._kpi("Sụt giảm tối đa", pct(sa["max_dd"], 1, False), f'ngoài mẫu {pct(so["max_dd"], 1, False)} · hiện tại {vn(R["dd_info"]["current"], 1)}%'),
          BT._kpi(k4lab, pct(k4["total_net"]), f'{vn_int(k4["n_days"])} phiên · Sharpe {vn(k4["sharpe_net"], 2, True)}')] if so and si else []
    mk = _markers(D, R)
    eq = svg.lines(R["dates"], [{"label": name, "color": COLOR[m], "values": R["cum"]}], height=260, markers=mk,
                   aria=f"Lãi lỗ ròng cộng dồn của {name} trên cặp {D['pair']}")
    ddc = svg.lines(R["dates"], [{"label": name, "color": CL["red"], "values": R["dd"]}], height=210, markers=mk,
                    aria=f"Sụt giảm của lãi lỗ cộng dồn của {name} trên cặp {D['pair']}")
    di = R["dd_info"]
    cl_eq = (f"Cộng dồn cả giai đoạn {pct(sa['total_net'] , 1)}: trong mẫu {pct(si['total_net'], 1)}, ngoài mẫu {pct(so['total_net'], 1)}"
             + (f", phiên mới {pct(sn['total_net'], 1)}" if D["has_new"] and sn else "") + ".") if so and si else ""
    cl_dd = (f"Sụt giảm sâu nhất {vn(di['max'], 1)} điểm % ({vn_date(di['max_date'])}); hiện đang cách đỉnh {vn(-di['current'], 1)} điểm %; "
             f"chuỗi dài nhất chưa lập đỉnh mới là {vn_int(di['longest_days'])} phiên.")
    se_n = k4["n_days"]
    note_recent = (f"{_se_note(se_n)}, nên Sharpe của {k4lab.lower()} gần như không mang thông tin.")
    return (f'<section class="panel-sec" id="p-{m}" data-m="{m}" role="tabpanel" aria-labelledby="t-{m}" tabindex="0"{" hidden" if hidden else ""}>{hero}'
            f'<div class="kpis">{"".join(kp)}</div>'
            f'<h2 class="sec">1. CHỈ SỐ THEO GIAI ĐOẠN, {e(pair)}</h2><section class="box"><p class="claim">{e(note_recent)}</p>{_metrics_table(D, m)}</section>'
            f'<h2 class="sec">2. LÃI LỖ RÒNG CỘNG DỒN, {e(pair)}</h2><section class="box"><p class="claim">{e(cl_eq)}</p>{eq}</section>'
            f'<h2 class="sec">3. SỤT GIẢM TỪ ĐỈNH, {e(pair)}</h2><section class="box"><p class="claim">{e(cl_dd)}</p>{ddc}</section>'
            f'<h2 class="sec">4. LÃI LỖ THEO THÁNG (% vốn gộp)</h2><section class="box">{_heatmap(R)}</section>'
            f'<h2 class="sec">5. TỪNG LỆNH, {e(pair)}</h2><section class="box"><p class="claim">{R["tstats"]["all"]["n"]} lệnh đã đóng'
            f'{f" và {R["tstats"]["all"]["n_open"]} lệnh đang mở" if R["tstats"]["all"]["n_open"] else ""}; lãi lỗ mỗi lệnh = lãi lỗ ngày giữ trừ phí vào và phí ra.</p>{_trades(R)}</section>'
            f'<h2 class="sec">6. MỌI CẶP, {e(name.upper())}</h2><section class="box">{_pairs_table(D, m)}</section></section>')


def _compare(D: dict) -> str:
    ms = D["methods"]
    ks = [k for k, _ in BD.SEGMENTS if k != "all" and (k != "new" or D["has_new"])]
    head = ["Phương pháp"] + [f"{SEG_LABEL[k]}: Sharpe ròng" for k in ks] + [f"{SEG_LABEL['oos']}: lãi lỗ ròng", "Số lệnh ngoài mẫu"]
    rows = []
    for m in ms:
        S = D["reports"][m]["segs"]
        rows.append([e(BD.NAMES[m])] + [sh(S[k]["sharpe_net"]) if S.get(k) else "—" for k in ks] + [pct(S["oos"]["total_net"]) if S.get("oos") else "—",
                     vn_int(S["oos"]["n_trades"]) if S.get("oos") else "—"])
    first_oos = next(d for d in D["reports"][ms[0]]["dates"] if d > pd.Timestamp(C.IS_END).strftime("%Y-%m-%d"))
    series = []
    for m in ms:
        R = D["reports"][m]
        i0 = R["dates"].index(first_oos)
        base = R["cum"][i0 - 1] if i0 > 0 else 0.0
        series.append({"label": BD.NAMES[m], "color": COLOR[m], "values": [v - base for v in R["cum"][i0:]]})
    dates = D["reports"][ms[0]]["dates"][D["reports"][ms[0]]["dates"].index(first_oos):]
    mk = [(d, "Phiên mới") for d in dates if D["has_new"] and d > D["frozen_last"].strftime("%Y-%m-%d")][:1]
    ch = svg.lines(dates, series, height=270, markers=mk, aria=f"Lãi lỗ ròng cộng dồn từ đầu ngoài mẫu của các phương pháp, cặp {D['pair']}")
    key = '<div class="key">' + "".join(f'<span><i style="background:{COLOR[m]}"></i>{e(BD.NAMES[m])}</span>' for m in ms) + "</div>"
    return (f'<h2 class="sec">SO SÁNH CÁC PHƯƠNG PHÁP, {e(D["pair"].replace("-", "–"))}</h2><section class="box">'
            f'<p class="claim">Lãi lỗ ròng cộng dồn từ đầu giai đoạn ngoài mẫu (mốc 0 ở phiên cuối của mẫu trong).</p>{key}{ch}'
            f'<div style="margin-top:14px">{BT._table(head, rows)}</div></section>')


def _consistency(D: dict) -> str:
    if D["source"] != "fresh":
        return ""
    rows, ok = [], True
    for m in D["methods"]:
        c = D["check"].get(m)
        if not c:
            continue
        ok &= c["ok"]
        rows.append([e(BD.NAMES[m]), vn_int(c["n_rows"]), f'{c["max_abs_diff"]:.2e}' if np.isfinite(c["max_abs_diff"]) else "—", vn_date(c["checked_until"]),
                     span("khớp", "okc") if c["ok"] else span("LỆCH", "badc")])
    ig = D["integrity"]
    ig_txt = ("Giá lịch sử tải lại trùng bản đóng băng (độ lệch tương đối lớn nhất " + f'{ig["max_rel_diff"]:.1e}' + ")." if ig.get("ok") else
              "<b>Giá lịch sử tải lại KHÔNG trùng bản đóng băng</b>" + (f' (độ lệch tương đối lớn nhất {ig["max_rel_diff"]:.1e})' if ig.get("max_rel_diff") is not None else "") +
              ": nguồn có thể đã điều chỉnh lại giá quá khứ, kết quả mới không còn so sánh trực tiếp được với chuyên đề." if ig.get("ok") is False else "Chưa kiểm được giá lịch sử.")
    return (f'<h2 class="sec">KIỂM TRA TÍNH NHẤT QUÁN VỚI BẢN ĐÓNG BĂNG</h2><section class="box"><p class="claim">'
            f'{"Chạy lại trên dữ liệu mới không làm đổi lịch sử: kết quả khớp bản đóng băng." if ok else "Kết quả tính lại KHÁC bản đóng băng ở một số phương pháp; đừng so trực tiếp với chuyên đề trước khi tìm nguyên nhân."}</p>'
            f'<p class="sub" style="color:{CL["muted"]};font-size:14px">{ig_txt} Bỏ 2 phiên cuối của bản đóng băng khi so vì pipeline nghiên cứu ép vị thế về 0 ở phiên cuối dữ liệu; vì vậy Sharpe ngoài mẫu tính lại có thể lệch rất nhỏ so với số trong chuyên đề (do một phiên đó), không phải do dữ liệu mới.</p>'
            f'{BT._table(["Phương pháp", "Số dòng so", "Lệch P&L ngày lớn nhất", "So đến ngày", "Kết quả"], rows)}</section>')


def limits(D: dict) -> list[str]:
    first_new = None
    if D["has_new"]:
        n_new = int((pd.DatetimeIndex(D["reports"][D["methods"][0]]["dates"]) > D["frozen_last"]).sum())
        first_new = n_new
    out = ["<b>Trang này chỉ dùng trên máy.</b> Nó không bao giờ được gửi lên Discord, không nằm trong báo cáo định kỳ hay lệnh /chi_bao, và không chạy trên GitHub Actions.",
           "<b>Kết quả ngoài mẫu của chuyên đề chỉ mang tính mô tả.</b> Ngưỡng vào 2 và ra 0 được đổi sau khi đã xem mẫu ngoài; phân tích theo năm và theo cửa sổ cũng làm sau đó. "
           "OLS tĩnh được ước lượng trên chính mẫu trong nên thuận lợi trong mẫu trong.",
           f"<b>Vài lệnh không đủ để kết luận.</b> {_se_note(60)}; trên 162 phiên ngoài mẫu con số này vẫn khoảng {vn(RG.se_sharpe_iid(0.0, 162), 2)}."]
    if first_new:
        out.append(f"<b>Các phiên mới ({vn_int(first_new)} phiên sau {vn_date(D['frozen_last'].strftime('%Y-%m-%d'))}) nằm NGOÀI nghiên cứu.</b> Chuyên đề không dùng chúng; "
                   "tham số, mô hình ML-β và ngưỡng được giữ như đã khóa, không chọn lại. Đây là phép thử tiếp tục, không phải bằng chứng mới đủ mạnh.")
    out += ["<b>Phiên cuối của dữ liệu:</b> pipeline không mở lệnh mới vì chưa có hệ số phòng hộ của ngày kế; lệnh có thể xuất hiện ở thẻ khuyến nghị nhưng chưa nằm trong backtest.",
            f"<b>Phí và khả năng thực thi là giả định.</b> Phí {vn(D['p']['FEE'] * 100, 2)}% mỗi chân mỗi lần giao dịch (chưa có nguồn đối chiếu); chưa tính thuế, phí lưu ký, trượt giá, biên độ trần sàn; quy tắc T+ chưa xác minh. "
            "Không có cắt lỗ trong chiến lược của chuyên đề.",
            "<b>Chân bán khống chưa khả thi phổ biến tại Việt Nam.</b> Chiến lược đầy đủ (mua và bán) chỉ dùng để so sánh phương pháp; xem phần chỉ giữ chân mua trong dashboard backtest.",
            "<b>Công cụ nghiên cứu, KHÔNG phải khuyến nghị đầu tư.</b> Kết quả quá khứ không bảo đảm kết quả tương lai."]
    return out


def render_detail(D: dict, nav: bool = True) -> str:
    ms, focus, pair = D["methods"], D["focus"], D["pair"].replace("-", "–")
    order = [focus] + [m for m in ms if m != focus]
    tabs = ('<div class="tabs" role="tablist" aria-label="Chọn phương pháp ước lượng hệ số phòng hộ">' + "".join(
        f'<button class="tab" role="tab" id="t-{m}" data-m="{m}" aria-controls="p-{m}" aria-selected="{"true" if m == focus else "false"}" tabindex="{0 if m == focus else -1}">'
        f'{e(BD.NAMES[m])}<span class="tc {cls(D["reports"][m]["segs"]["oos"]["sharpe_net"] if D["reports"][m]["segs"].get("oos") else None)}">ngoài mẫu '
        f'{vn(D["reports"][m]["segs"]["oos"]["sharpe_net"], 2, True) if D["reports"][m]["segs"].get("oos") else "—"}</span></button>' for m in order) + "</div>"
        f'<div class="tabnote">{e(BD.NAMES[focus])} đang mở. Chọn phương pháp bằng tab, phím mũi tên, hoặc thêm <b>#0a</b>, <b>#0b</b>, <b>#1</b>, <b>#3</b> vào địa chỉ.</div>')
    panels = "".join(_panel(D, m, m != focus) for m in order)
    if D["has_new"]:
        chip = f'<span class="chip green">CÓ DỮ LIỆU MỚI ĐẾN {vn_date(D["last"].strftime("%Y-%m-%d"))}</span>'
    elif D["source"] == "fresh":
        chip = '<span class="chip grey">KHÔNG CÓ PHIÊN MỚI</span>'
    else:
        chip = '<span class="chip grey">ĐÃ ĐÓNG BĂNG · KHÔNG TẢI GIÁ</span>'
    lim = "".join(f"<li>{x}</li>" for x in limits(D))
    noscript = "<noscript><style>[hidden]{display:block!important}.tabs,.tabnote{display:none}</style></noscript>"
    n_all = D["reports"][D["methods"][0]]["segs"]["all"]
    sub = (f'Dữ liệu {vn_date(n_all["first"])} → {vn_date(n_all["last"])} · {vn_int(n_all["n_days"])} phiên · mẫu trong đến {vn_date(pd.Timestamp(C.IS_END).strftime("%Y-%m-%d"))} · '
           f'{len(D["pairs"])} cặp · phí {vn(D["p"]["FEE"] * 100, 2)}%/chân · nguồn: {e(D["fetch_status"] or D["source"])}')
    cmp_ = _compare(D) if len(ms) > 1 else ""
    return (f'<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>Backtest chi tiết {e(pair)}</title><style>{render.CSS}{EXTRA_CSS}</style>{noscript}</head><body>{render.nav_html("detail") if nav else ""}<div class="wrap">'
            f'<header class="box"><div><h1>BACKTEST CHI TIẾT · PAIRS TRADING {e(pair)}</h1><div class="sub">{sub}</div></div>{chip}</header>'
            f'<div class="warn" style="margin-top:10px"><span class="chip local" style="padding:3px 10px;font-size:12px">CHỈ DÙNG TRÊN MÁY</span> '
            f'Trang này không được gửi đi: không có trên Discord, báo cáo định kỳ hay lệnh /chi_bao.</div>'
            f'{tabs}<div style="margin-top:4px">{panels}</div>{cmp_}{_consistency(D)}'
            f'<h2 class="sec" id="gioi-han">GIỚI HẠN VÀ LƯU Ý</h2><section class="box" style="border-color:{CL["amber"]}"><ul class="lim">{lim}</ul></section>'
            f'<div style="margin-top:22px"><div class="foot">Tạo lúc {e(D["now"])}. Lãi lỗ ngày trên vốn gộp, cộng dồn, Sharpe năm hóa 252 phiên với lãi suất phi rủi ro 0, tính trên mọi phiên kể cả phiên không giữ vị thế. '
            f'Giá: vnstock (DNSE).</div></div></div><script>{render.JS}</script></body></html>')


def write(D: dict, out: Path | None = None, nav: bool = True) -> Path:
    """Ghi trang. Từ chối ghi vào dashboard/dist (thư mục chứa bản gửi đi) để không lẫn vào bản gửi."""
    out = Path(out or OUT_DEFAULT)
    if out.resolve().is_relative_to((ROOT / "dashboard" / "dist").resolve()):
        raise ValueError("Không ghi trang backtest chi tiết vào thư mục dist (chứa bản gửi đi); dùng dashboard/local/")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_detail(D, nav=nav), encoding="utf-8")
    return out


def build_frozen(mode: str = "real", out: Path | None = None, nav: bool = True, pair: str | None = None, methods: list[str] | None = None, focus: str | None = None) -> Path:
    return write(load_frozen(mode, pair, methods, focus), out, nav)
