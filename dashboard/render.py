"""Dựng thẻ khuyến nghị.

Hai dạng, cùng một nguồn dữ liệu:
  * `render_html(rep)`            : HTML TƯƠNG TÁC một file (CSS, SVG và JS nhỏ nội tuyến, không tài nguyên ngoài). Bấm tab để chọn phương pháp;
                                    mặc định mở phương pháp trọng tâm (OLS tĩnh); `#0b`, `#1`, `#3` trên URL mở thẳng phương pháp khác.
                                    Tắt JavaScript thì hiện đủ các phương pháp nối tiếp nhau.
  * `render_html(rep, only="0a")` : trang TĨNH chỉ một phương pháp (không tab, không JS), dùng để chụp PNG gửi Discord.
Không có số liệu backtest.
"""
from __future__ import annotations

import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.recommend import vn, vn_date, vn_int  # noqa: E402

C = {"bg": "#0d1117", "panel": "#161b22", "panel2": "#1c2330", "border": "#30363d", "text": "#e6edf3", "muted": "#8b949e",
     "green": "#26a69a", "red": "#ef5350", "blue": "#58a6ff", "pink": "#fea7e9", "amber": "#d29922", "grey": "#c9d1d9"}
LINE = {"0a": (C["grey"], "6 4"), "0b": (C["blue"], ""), "1": (C["amber"], ""), "3": (C["pink"], "")}
KIND_TITLE = {"open": "ĐẦU PHIÊN 10:00", "mid": "GIỮA PHIÊN 14:00", "close": "CUỐI PHIÊN 15:00", "dash": "LỆNH TỨC THỜI"}
ACTION_CLS = {"VÀO LỆNH": "g", "ĐANG GIỮ": "b", "ĐÓNG VỊ THẾ": "r", "CẮT LỖ": "r", "ĐÃ CẮT LỖ": "n", "KHÔNG VÀO LỆNH": "n", "KHÔNG CÓ LỆNH": "n"}
SIDE_CLS = {"MUA": "g", "MUA LẠI": "g", "BÁN": "r", "BÁN KHỐNG": "r"}
e = html.escape

CSS = f"""
*{{box-sizing:border-box}} html{{background:{C['bg']}}}
body{{margin:0;padding:24px;color:{C['text']};font:16px/1.5 Inter,'Segoe UI',system-ui,'DejaVu Sans',Arial,sans-serif;-webkit-text-size-adjust:100%}}
.wrap{{max-width:1000px;margin:0 auto}}
.box{{background:{C['panel']};border:1px solid {C['border']};border-radius:10px;padding:18px 22px}}
header{{display:flex;justify-content:space-between;align-items:center;gap:16px}}
h1{{margin:0;font-size:25px;line-height:1.25;font-weight:700}} .sub{{color:{C['muted']};font-size:14px;margin-top:4px}}
.chip{{white-space:nowrap;font-weight:800;font-size:15px;padding:9px 18px;border-radius:9px;color:#0d1117}}
.chip.amber{{background:{C['amber']}}} .chip.green{{background:{C['green']}}} .chip.grey{{background:{C['muted']}}}
.hero{{margin-top:16px;border-left:6px solid {C['muted']}}} .hero.buy{{border-left-color:{C['green']}}} .hero.sell{{border-left-color:{C['red']}}} .hero.hold{{border-left-color:{C['blue']}}}
.hero .big{{font-size:30px;font-weight:800;line-height:1.25}} .hero .sub{{font-size:16px;margin-top:6px}}
.kpis{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-top:16px}}
.kpi .lbl{{color:{C['muted']};font-size:14px}} .kpi .val{{font-size:30px;font-weight:800;margin:2px 0}} .kpi .ctx{{color:{C['muted']};font-size:14px}}
h2{{margin:28px 0 10px;font-size:17px;letter-spacing:.03em;color:{C['blue']};font-weight:700}}
.m{{margin-bottom:12px;padding:0;overflow:hidden}}
.mh{{display:flex;align-items:center;gap:12px;padding:12px 18px;background:{C['panel2']};flex-wrap:wrap}}
.mh .nm{{font-weight:800;font-size:18px}} .mh .st{{font-weight:800;font-size:13px;padding:5px 10px;border-radius:6px;color:#0d1117}}
.st.g{{background:{C['green']}}} .st.b{{background:{C['blue']}}} .st.r{{background:{C['red']}}} .st.n{{background:{C['muted']}}}
.mh .zz{{margin-left:auto;color:{C['muted']};font-size:15px}} .mh .zz b{{color:{C['text']}}}
.tw{{overflow-x:auto}} table{{border-collapse:collapse;width:100%;min-width:860px;font-size:15.5px}}
th{{color:{C['muted']};font-weight:600;font-size:12.5px;text-align:right;padding:8px 10px;border-bottom:1px solid {C['border']}}}
td{{padding:10px 10px;text-align:right;font-variant-numeric:tabular-nums;border-bottom:1px solid {C['border']}}}
th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){{text-align:left}} tr:last-child td{{border-bottom:0}}
.stop small{{color:{C['muted']};font-size:12.5px}}
.g{{color:{C['green']}}} .r{{color:{C['red']}}} .b{{color:{C['blue']}}} .n{{color:{C['muted']}}} td.act{{font-weight:800}} td.sym{{font-weight:800}}
.note{{padding:10px 18px;color:{C['muted']};font-size:14px;border-top:1px solid {C['border']}}} .m .note:first-of-type{{border-top:0}}
.warn{{color:{C['amber']};font-size:14px;margin:6px 0}} .foot{{color:{C['muted']};font-size:13px;margin:6px 0}}
svg text{{font-family:inherit}}
[hidden]{{display:none!important}}
.topnav{{display:flex;gap:6px;max-width:1000px;margin:0 auto 14px;padding:0}}
.topnav a{{flex:1;text-align:center;padding:11px 14px;border-radius:9px;border:2px solid {C['border']};background:{C['panel']};color:{C['muted']};text-decoration:none;font-weight:800;font-size:15px;min-height:44px}}
.topnav a:hover{{border-color:{C['muted']};color:{C['text']}}} .topnav a[aria-current="page"]{{border-color:{C['blue']};color:{C['text']};background:{C['panel2']}}}
.tabs{{display:flex;gap:8px;flex-wrap:wrap;margin-top:16px}}
.tab{{flex:1 1 190px;min-height:56px;display:flex;flex-direction:column;align-items:flex-start;justify-content:center;gap:4px;padding:8px 16px;border-radius:10px;border:2px solid {C['border']};
 background:{C['panel']};color:{C['text']};font:inherit;font-weight:800;font-size:17px;cursor:pointer;text-align:left}}
.tab:hover{{border-color:{C['muted']}}} .tab[aria-selected="true"]{{border-color:{C['blue']};background:{C['panel2']}}}
.tab:focus-visible{{outline:3px solid {C['blue']};outline-offset:2px}}
.tc{{font-size:12px;font-weight:800;padding:3px 8px;border-radius:5px;color:#0d1117}}
.tc.g{{background:{C['green']}}} .tc.b{{background:{C['blue']}}} .tc.r{{background:{C['red']}}} .tc.n{{background:{C['muted']}}}
.tabnote{{color:{C['muted']};font-size:14px;margin:8px 2px 0}}
.panel-sec{{margin-top:0}}
.legend{{display:flex;gap:18px;flex-wrap:wrap;color:{C['muted']};font-size:14px;margin:0 0 8px}} .legend i{{display:inline-block;width:22px;border-top:3px solid;vertical-align:middle;margin-right:6px}}
@media (max-width:720px){{.tab{{flex-basis:46%}} body{{padding:12px}} h1{{font-size:20px}} .kpis{{grid-template-columns:1fr 1fr}} .hero .big{{font-size:24px}} header{{flex-wrap:wrap}}}}
"""


def _price(x: float) -> str:
    return vn(x, 2)


def chart_svg(chart: dict, width: int = 940, height: int = 250, keys: list | None = None, solid: bool = False) -> str:
    """Z-score 60 phiên của các phương pháp, đường ±ngưỡng và 0, nhãn giá trị cuối. Trục y đối xứng, tối thiểu ±3."""
    L, R, T, B = 46, 70, 14, 28
    n = len(chart["dates"])
    series = {k: v for k, v in chart["series"].items() if keys is None or k in keys}
    vals = [abs(v) for ser in series.values() for v in ser if v is not None]
    SZ = chart.get("stop_z")
    lim = float(max(3, int(-(-max(vals + [0]) // 1)), int(chart["entry_z"]) + 1, (int(SZ) + 1) if SZ else 0))
    ymin, ymax = -lim, lim
    X = lambda i: L + (width - L - R) * (i / max(n - 1, 1))
    Y = lambda v: T + (height - T - B) * (1 - (min(max(v, ymin), ymax) - ymin) / (ymax - ymin))
    E = chart["entry_z"]
    s = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="Z-score các phiên gần nhất">']
    lines = [(E, "5 4", C["muted"]), (-E, "5 4", C["muted"]), (0, "", C["border"])] + ([(SZ, "2 3", C["red"]), (-SZ, "2 3", C["red"])] if SZ else [])
    for v, dash, col in lines:
        s.append(f'<line x1="{L}" x2="{width - R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{col}" stroke-width="1.2"' + (f' stroke-dasharray="{dash}"' if dash else "") + "/>")
        s.append(f'<text x="{L - 8}" y="{Y(v) + 5:.1f}" fill="{C["red"] if SZ and abs(v) == SZ else C["muted"]}" font-size="14" text-anchor="end">{vn(v, 0, True) if v else "0"}</text>')
    ends = []
    for key, ser in series.items():
        col, dash = LINE.get(key, (C["text"], ""))
        dash = "" if solid else dash
        pts = [(X(i), Y(v)) for i, v in enumerate(ser) if v is not None]
        if len(pts) > 1:
            path = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
            s.append(f'<path d="{path}" fill="none" stroke="{col}" stroke-width="2.4"' + (f' stroke-dasharray="{dash}"' if dash else "") + ' stroke-linejoin="round"/>')
            ends.append([pts[-1][0], pts[-1][1], col, ser[-1]])
    ends.sort(key=lambda t: t[1])
    for i in range(1, len(ends)):                      # tránh nhãn đè nhau
        ends[i][1] = max(ends[i][1], ends[i - 1][1] + 17)
    for x, y, col, v in ends:
        s.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{col}"/><text x="{x + 9:.1f}" y="{y + 5:.1f}" fill="{col}" font-size="14" font-weight="700">{vn(v, 2, True)}</text>')
    s.append(f'<text x="{L}" y="{height - 6}" fill="{C["muted"]}" font-size="13">{vn_date(chart["dates"][0])[:5]}</text>'
             f'<text x="{width - R}" y="{height - 6}" fill="{C["muted"]}" font-size="13" text-anchor="end">{vn_date(chart["dates"][-1])[:5]}</text></svg>')
    return "".join(s)


def _stop_cell(g: dict) -> str:
    if g.get("stop_price") is None:
        return "—"
    return f'{g["stop_dir"]} {_price(g["stop_price"])} <small>({vn(g["stop_pct"] * 100, 1, True)}%)</small>'


def _legs_table(r: dict) -> str:
    head = ("<tr><th>Hành động</th><th>Mã</th><th>Giá (nghìn đ)</th><th>Khối lượng (cp)</th><th>Giá trị (triệu đ)</th>"
            "<th>Tỷ trọng</th><th>Giá cắt lỗ</th><th>Giá vào</th><th>Lãi/lỗ chân</th></tr>")
    rows = []
    for g in r["legs"]:
        star = "*" if g["short"] else ""
        shares = "toàn bộ" if g["shares"] is None else (vn_int(g["shares"]) if g["shares"] else "&lt; 1 lô")
        pnl = g.get("pnl")
        rows.append(
            f'<tr><td class="act {SIDE_CLS[g["side"]]}">{e(g["side"])}{star}</td><td class="sym">{e(g["symbol"])}</td><td>{_price(g["price"])}</td>'
            f'<td>{shares}</td><td>{"—" if g["value"] is None else vn(g["value"] / 1e6, 1)}</td><td>{"—" if g["weight"] is None else vn(g["weight"] * 100, 0) + "%"}</td>'
            f'<td class="stop r">{_stop_cell(g)}</td>'
            f'<td>{"—" if g.get("entry_price") is None else _price(g["entry_price"])}</td>'
            f'<td class="{"g" if (pnl or 0) > 0 else "r" if (pnl or 0) < 0 else "n"}">{"—" if pnl is None else vn(pnl * 100, 2, True) + "%"}</td></tr>')
    return f'<div class="tw"><table>{head}{"".join(rows)}</table></div>'


def _method(r: dict) -> str:
    z = "—" if r["z"] is None else vn(r["z"], 2, True)
    meta = f'z = <b>{z}</b>' + ("" if r["beta"] is None else f' · β {vn(r["beta"], 4)}')
    if r["action"] == "ĐANG GIỮ" and r["entry_date"]:
        meta = f'từ {vn_date(r["entry_date"])[:5]} ({r["days_held"]} phiên) · ' + meta
    return (f'<section class="box m"><div class="mh"><span class="nm">{e(r["name"])}</span>'
            f'<span class="st {ACTION_CLS[r["action"]]}">{e(r["action"])}</span><span class="zz">{meta}</span></div>'
            f'{_legs_table(r) if r["legs"] else ""}<div class="note">{e(r["note"])}</div></section>')


def _kpis(rep: dict, r: dict) -> str:
    m, pr = rep["meta"], rep["prices"]
    out = []
    for k in ("y", "x"):
        p = pr[k]
        col = "g" if p["day_ret"] > 0 else "r" if p["day_ret"] < 0 else "n"
        out.append(f'<div class="box kpi"><div class="lbl">Giá {e(p["symbol"])} (nghìn đ)</div><div class="val">{_price(p["price"])}</div>'
                   f'<div class="ctx {col}">{vn(p["day_ret"] * 100, 2, True)}% so với phiên trước ({_price(p["prev"])})</div></div>')
    stop = f' · cắt lỗ ∓{vn(m["stop_z"], 0)}' if m.get("stop_z") else ""
    out.append(f'<div class="box kpi"><div class="lbl">Z-score hôm nay</div><div class="val b">{"—" if r["z"] is None else vn(r["z"], 2, True)}</div>'
               f'<div class="ctx">vào khi |z| &gt; {vn(m["entry_z"], 0)}{stop} · thoát khi z về {vn(m["exit_z"], 0)}</div></div>')
    out.append(f'<div class="box kpi"><div class="lbl">Vốn giả định</div><div class="val">{vn(m["capital"] / 1e6, 0)} triệu</div>'
               f'<div class="ctx">lô {m["lot"]} cp · phí {vn(m["fee"] * 100, 2)}%/chân</div></div>')
    return f'<div class="kpis">{"".join(out)}</div>'


def _panel(rep: dict, r: dict, hidden: bool, tabbed: bool) -> str:
    m = rep["meta"]
    legend = (f'<span><i style="border-color:{LINE[r["key"]][0]}"></i>{e(r["name"])}</span><span>- - - ngưỡng vào ±{vn(m["entry_z"], 0)}</span>'
              + (f'<span style="color:{C["red"]}">··· cắt lỗ ∓{vn(m["stop_z"], 0)}</span>' if m.get("stop_z") else ""))
    warns = "".join(f'<div class="warn">⚠ {e(w)}</div>' for w in r["warnings"])
    aria = f' role="tabpanel" aria-labelledby="t-{r["key"]}" tabindex="0"' if tabbed else ""
    return (f'<section class="panel-sec" id="p-{r["key"]}" data-m="{r["key"]}"{aria}{" hidden" if hidden else ""}>'
            f'<section class="box hero {r["head_tone"]}"><div class="big">{e(r["head_text"])}</div><div class="sub">{e(r["name"])} · {e(r["head_sub"])}</div></section>'
            f'{_kpis(rep, r)}<h2>LỆNH</h2>{_method(r)}'
            f'<h2>SPREAD ĐANG CÁCH NGƯỠNG BAO XA (Z-SCORE, {len(rep["chart"]["dates"])} PHIÊN)</h2>'
            f'<section class="box"><div class="legend">{legend}</div>{chart_svg(rep["chart"], keys=[r["key"]], solid=True)}</section>'
            f'<div style="margin-top:14px">{warns}</div></section>')


JS = """(function(){var tabs=[].slice.call(document.querySelectorAll('[role=tab]')),panels=[].slice.call(document.querySelectorAll('[role=tabpanel]'));
function sel(k,push){tabs.forEach(function(t){var on=t.getAttribute('data-m')===k;t.setAttribute('aria-selected',on?'true':'false');t.tabIndex=on?0:-1;});
panels.forEach(function(p){p.hidden=p.getAttribute('data-m')!==k;});if(push&&history.replaceState){history.replaceState(null,'','#'+k);}}
tabs.forEach(function(t,i){t.addEventListener('click',function(){sel(t.getAttribute('data-m'),true);});
t.addEventListener('keydown',function(ev){if(ev.key==='ArrowRight'||ev.key==='ArrowLeft'){var n=tabs[(i+(ev.key==='ArrowRight'?1:tabs.length-1))%tabs.length];n.focus();sel(n.getAttribute('data-m'),true);ev.preventDefault();}});});
var h=location.hash.slice(1);if(h&&tabs.some(function(t){return t.getAttribute('data-m')===h;})){sel(h,false);}})();"""


def nav_html(active: str) -> str:
    """Thanh chuyển giữa các trang khi dùng trên máy (các file cùng thư mục dashboard/local/). Bản gửi đi KHÔNG có thanh này."""
    items = (('card', 'khuyen-nghi.html', 'Khuyến nghị hôm nay'), ('backtest', 'backtest.html', 'Backtest'), ('detail', 'backtest-chi-tiet.html', 'Chi tiết từng phương pháp'))
    return ('<nav class="topnav" aria-label="Chuyển giữa các trang">' + ''.join(
        f'<a href="{h}"' + (' aria-current="page"' if k == active else '') + f'>{t}</a>' for k, h, t in items) + '</nav>')


def render_html(rep: dict, only: str | None = None, nav: bool = False) -> str:
    """only=None: HTML tương tác với tab chọn phương pháp. only='0a': trang tĩnh một phương pháp (để chụp PNG).
    nav=True: thêm thanh chuyển sang trang backtest (chỉ dùng trên máy, cần file backtest.html cùng thư mục)."""
    m = rep["meta"]
    kind = KIND_TITLE.get(m.get("kind", "dash"), "")
    rows = {r["key"]: r for r in rep["methods"]}
    focus = only or m.get("focus", "0a")
    focus = focus if focus in rows else next(iter(rows))
    if m.get("provisional"):
        chip = '<span class="chip amber">TẠM TÍNH</span>'
    elif m.get("as_of") == m.get("today"):
        chip = '<span class="chip green">ĐÃ CHỐT</span>'
    else:
        chip = '<span class="chip grey">PHIÊN TRƯỚC</span>'
    order = [focus] + [k for k in rows if k != focus]
    if only:
        title_extra, body = f' · {rows[focus]["name"].upper()}', _panel(rep, rows[focus], False, False)
        tabs, script = "", ""
    else:
        title_extra = ""
        body = "".join(_panel(rep, rows[k], k != focus, True) for k in order)
        tabs = ('<div class="tabs" role="tablist" aria-label="Chọn phương pháp ước lượng hệ số phòng hộ">' + "".join(
            f'<button class="tab" role="tab" id="t-{k}" data-m="{k}" aria-controls="p-{k}" aria-selected="{"true" if k == focus else "false"}" tabindex="{0 if k == focus else -1}">'
            f'{e(rows[k]["name"])}<span class="tc {ACTION_CLS[rows[k]["action"]]}">{e(rows[k]["action"])}</span></button>' for k in order) + '</div>'
            f'<div class="tabnote">{e(rows[focus]["name"])} là phương pháp trọng tâm; các phương pháp còn lại chỉ để tham khảo.</div>')
        script = f"<script>{JS}</script>"
    warns = "".join(f'<div class="warn">⚠ {e(w)}</div>' for w in rep["warnings"])
    foot = (f'<div class="foot">Khối lượng chia vốn gộp theo hệ số phòng hộ β, làm tròn xuống lô {m["lot"]} cp; giá khớp giả định là giá đóng cửa (hoặc giá gần nhất nếu tạm tính). '
            f'Giới hạn của chiến lược và các cảnh báo nghiên cứu: xem dashboard backtest (bản chạy trên máy).</div>'
            f'<div class="foot">Công cụ nghiên cứu, KHÔNG phải khuyến nghị đầu tư. Nguồn giá: {e(m.get("source", ""))} · tạo lúc {e(m.get("generated_at", ""))}.</div>')
    noscript = "<noscript><style>[hidden]{display:block!important}.tabs,.tabnote{display:none}</style></noscript>" if not only else ""
    return (f'<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>Khuyến nghị {e(m["pair"])}{e(title_extra)} · {e(kind)}</title><style>{CSS}</style>{noscript}</head><body>{nav_html("card") if nav else ""}<div class="wrap">'
            f'<header class="box"><div><h1>PAIRS TRADING {e(m["pair"].replace("-", "–"))}{e(title_extra)} · {e(kind)}</h1>'
            f'<div class="sub">Phiên {vn_date(m["as_of"])} · cập nhật {e(m.get("generated_at", ""))}</div></div>{chip}</header>'
            f'{tabs}<div style="margin-top:4px">{body}</div>'
            f'<div style="margin-top:22px">{warns}{foot}</div></div>{script}</body></html>')


def render_png(html_path: Path, png_path: Path, width: int = 1048, scale: float = 1.6) -> None:
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": width, "height": 900}, device_scale_factor=scale)
        pg.goto(Path(html_path).resolve().as_uri())
        pg.screenshot(path=str(png_path), full_page=True)
        b.close()
