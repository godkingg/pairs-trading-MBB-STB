import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dashboard import render  # noqa: E402
from tests.test_recommend import COINT, META, P, fake  # noqa: E402
from src import recommend as R  # noqa: E402

NAMES = ("OLS tĩnh", "OLS trượt", "Kalman", "ML-β")


def make(pos_by_method, provisional=False, focus="0a", **kw):
    close = None
    res = {}
    for k, (pos, z) in pos_by_method.items():
        d, close = fake(pos, z)
        res[k] = d
    meta = {**META, "as_of": str(close.index[-1].date()), "today": str(close.index[-1].date()), "provisional": provisional, "provisional_time": "14:00", **kw}
    return R.build_report(res, close, meta, P, COINT, focus=focus)


FULL = {"0a": ([0, 1, 1, 1], [0, -2.2, -1.0, -0.4]), "0b": ([0, 0, 0, 0], [0, 0.2, 0.1, 0.3]), "1": ([0, 0, 0, -1], [0, 0, 0, 2.6]), "3": ([0, 1, 1, 0], [0, -2.1, -1.0, 0.2])}
BAD = ("NaN", "undefined", ">None<", "Infinity")


def test_interactive_html_is_selfcontained_with_all_methods_and_one_inline_script():
    h = render.render_html(make(FULL))
    assert h.lower().count("<script") == 1 and not re.search(r"(src|href)=\"https?:", h) and "url(http" not in h and "fetch(" not in h and "XMLHttpRequest" not in h
    for n in NAMES:
        assert f'>{n}<span class="tc' in h                                           # đủ bốn tab
    assert h.count('role="tab"') == 4 and h.count('role="tabpanel"') == 4 and h.count("hidden>") == 3        # chỉ mở sẵn phương pháp trọng tâm
    assert 'id="t-0a" data-m="0a" aria-controls="p-0a" aria-selected="true"' in h and "phương pháp trọng tâm" in h and "chỉ để tham khảo" in h
    assert not any(t in h for t in BAD) and not any(k in h.lower() for k in ("sharpe", "drawdown", "calmar", "p-value", "bonferroni"))
    for moved in ("đồng liên kết", "thiên lệch sống sót", "mẫu ngoài ngắn", "chưa được kiểm chứng đầy đủ", "đổi sau khi đã xem"):
        assert moved not in h, moved                                              # disclaimer nghiên cứu đã chuyển sang dashboard backtest
    assert "KHÔNG phải khuyến nghị đầu tư" in h and "dashboard backtest" in h and 'class="topnav"' not in h     # bản gửi đi không có thanh chuyển trang
    for s in ("ĐÃ CHỐT", "KHÔNG phải khuyến nghị đầu tư", "VÀO LỆNH", "ĐANG GIỮ", "ĐÓNG VỊ THẾ", "KHÔNG CÓ LỆNH", "Giá cắt lỗ"):
        assert s in h, s


def test_default_tab_follows_focus_and_order_puts_focus_first():
    h = render.render_html(make(FULL, focus="1"))
    assert h.index('id="t-1"') < h.index('id="t-0a"') and 'id="t-1" data-m="1" aria-controls="p-1" aria-selected="true"' in h
    assert re.search(r'id="p-0a"[^>]*hidden', h) and not re.search(r'id="p-1"[^>]*hidden', h)


def test_static_page_shows_only_the_focus_method():
    rep = make(FULL)
    h = render.render_html(rep, only="0a")
    assert "<script" not in h.lower() and 'role="tab"' not in h and "OLS TĨNH" in h and "ĐANG GIỮ VỊ THẾ" in h
    for other in ("OLS trượt", "Kalman", "ML-β", "phương pháp trọng tâm"):
        assert other not in h, other
    assert 'class="legend"' in h and not any(t in h for t in BAD)
    k = render.render_html(rep, only="1")
    assert "KALMAN" in k and "OLS tĩnh" not in k and "VÀO LỆNH" in k


def test_chip_states_and_provisional_banner():
    assert "TẠM TÍNH" in render.render_html(make(FULL, provisional=True)) and "ĐÃ CHỐT" not in render.render_html(make(FULL, provisional=True))
    assert "PHIÊN TRƯỚC" in render.render_html(make(FULL, today="2099-01-01"))
    assert "TẠM TÍNH lúc 14:00" in render.render_html(make(FULL, provisional=True), only="0a")


def test_text_is_escaped():
    rep = make(FULL)
    rep["warnings"].append("<img src=x onerror=alert(1)> & co")
    rep["methods"][0]["warnings"].append("<script>alert(2)</script>")
    h = render.render_html(rep)
    assert "<img src=x" not in h and "&lt;img src=x" in h and "&amp; co" in h and "<script>alert(2)" not in h and h.lower().count("<script") == 1


def test_chart_svg_handles_gaps_clamps_and_single_series():
    chart = {"dates": [f"2026-01-{i:02d}" for i in range(1, 6)], "series": {"0a": [None, None, 1.0, 9.0, -9.0], "1": [None] * 5}, "entry_z": 2.0}
    svg = render.chart_svg(chart)
    assert svg.count("<path") == 1 and "NaN" not in svg and "nan" not in svg.lower()
    assert all(0 <= float(y) <= 250 for y in re.findall(r'cy="([\d.]+)"', svg))
    assert render.chart_svg(chart, keys=["1"]).count("<path") == 0 and "stroke-dasharray=\"6 4\"" not in render.chart_svg(chart, keys=["0a"], solid=True).split("<path")[1]


def _lum(h):
    h = h.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    f = lambda v: v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    return 0.2126 * f(c[0]) + 0.7152 * f(c[1]) + 0.0722 * f(c[2])


def test_text_colors_meet_wcag_aa():
    C = render.C
    for fg in ("text", "muted", "green", "red", "blue", "amber", "pink", "grey"):
        for bg in ("bg", "panel", "panel2"):
            a, b = sorted([_lum(C[fg]), _lum(C[bg])], reverse=True)
            assert (a + .05) / (b + .05) >= 4.5, (fg, bg)
    for chip in ("green", "amber", "blue", "red", "muted"):
        a, b = sorted([_lum(C[chip]), _lum("#0d1117")], reverse=True)
        assert (a + .05) / (b + .05) >= 4.5, chip


# ---------------------------------------------------------------- hành vi trong trình duyệt thật
@pytest.fixture()
def browser():
    pytest.importorskip("playwright")
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch()
        yield b
        b.close()


def open_page(browser, tmp_path, rep, width=1048, js=True, suffix=""):
    f = tmp_path / "c.html"
    f.write_text(render.render_html(rep), encoding="utf-8")
    ctx = browser.new_context(viewport={"width": width, "height": 900}, java_script_enabled=js)
    pg = ctx.new_page()
    log = []
    pg.on("pageerror", lambda e: log.append(str(e)))
    pg.on("console", lambda m: log.append(m.text) if m.type == "error" else None)
    pg.on("request", lambda r: log.append("NET " + r.url) if not r.url.startswith("file:") else None)
    pg.goto(f.as_uri() + suffix)
    return pg, log


def visible(pg):
    return pg.evaluate("[...document.querySelectorAll('[role=tabpanel]')].filter(p=>!p.hidden).map(p=>p.dataset.m)")


def test_click_selects_method_and_updates_aria_and_hash(browser, tmp_path):
    pg, log = open_page(browser, tmp_path, make(FULL))
    assert visible(pg) == ["0a"] and "ĐANG GIỮ VỊ THẾ" in pg.inner_text("#p-0a") and pg.get_attribute("#t-0a", "aria-selected") == "true"
    pg.click("#t-1")
    assert visible(pg) == ["1"] and pg.get_attribute("#t-1", "aria-selected") == "true" and pg.get_attribute("#t-0a", "aria-selected") == "false"
    assert "VÀO LỆNH" in pg.inner_text("#p-1") and pg.evaluate("location.hash") == "#1" and pg.get_attribute("#t-0a", "tabindex") == "-1"
    pg.click("#t-0a")
    assert visible(pg) == ["0a"] and log == []


def test_keyboard_arrows_move_between_tabs(browser, tmp_path):
    pg, log = open_page(browser, tmp_path, make(FULL))
    pg.focus("#t-0a")
    pg.keyboard.press("ArrowRight")
    assert visible(pg) == ["0b"] and pg.evaluate("document.activeElement.id") == "t-0b"
    pg.keyboard.press("ArrowLeft"); pg.keyboard.press("ArrowLeft")
    assert visible(pg) == ["3"]                                                    # quay vòng
    assert log == []


def test_hash_opens_method_directly_and_ignores_garbage(browser, tmp_path):
    pg, _ = open_page(browser, tmp_path, make(FULL), suffix="#3")
    assert visible(pg) == ["3"]
    pg2, _ = open_page(browser, tmp_path, make(FULL), suffix="#<img src=x>")
    assert visible(pg2) == ["0a"]


def test_without_javascript_every_method_is_shown_and_tabs_are_hidden(browser, tmp_path):
    pg, log = open_page(browser, tmp_path, make(FULL), js=False)
    assert pg.evaluate("[...document.querySelectorAll('[role=tabpanel]')].every(p=>p.offsetParent!==null)")
    assert not pg.locator(".tabs").is_visible()
    text = pg.inner_text("body")
    assert all(n in text for n in NAMES) and log == []


@pytest.mark.parametrize("width", [1048, 390])
def test_no_horizontal_page_scroll_and_no_network(browser, tmp_path, width):
    pg, log = open_page(browser, tmp_path, make(FULL, provisional=True), width=width)
    for k in ("0a", "0b", "1", "3"):
        pg.click(f"#t-{k}")
        assert not pg.evaluate("document.documentElement.scrollWidth > document.documentElement.clientWidth"), k
    text = pg.inner_text("body")
    assert "TẠM TÍNH" in text and not any(t in text for t in ("NaN", "undefined", "null")) and log == []


def test_png_export_is_the_static_focus_page(tmp_path):
    pytest.importorskip("playwright")
    f = tmp_path / "c.html"
    f.write_text(render.render_html(make(FULL), only="0a"), encoding="utf-8")
    png = tmp_path / "c.png"
    render.render_png(f, png)
    from PIL import Image
    w, h = Image.open(png).size
    assert w == round(1048 * 1.6) and h > 1500 and png.stat().st_size > 30_000


def test_local_version_has_nav_and_sent_version_does_not():
    rep = make(FULL)
    assert 'class="topnav"' not in render.render_html(rep) and 'class="topnav"' not in render.render_html(rep, only="0a")
    h = render.render_html(rep, nav=True)
    assert 'href="khuyen-nghi.html" aria-current="page"' in h and 'href="backtest.html"' in h
