import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dashboard import backtest as BT  # noqa: E402
from dashboard import render, svg  # noqa: E402
from src import config as C  # noqa: E402
from src.recommend import vn  # noqa: E402
from tools import live_report as LR  # noqa: E402

HAS_OUT = (C.out_dir("real") / "tables" / "is_vs_oos_sharpe.json").exists() and (C.out_dir("real") / "tables" / "pair_summary.csv").exists()
needs_out = pytest.mark.skipif(not HAS_OUT, reason="cần outputs/real (chạy notebook và tools/export_research_tables.py)")
BAD = ("NaN", "undefined", ">None<", "Infinity", "null")


# ---------------------------------------------------------------- bộ vẽ SVG
def test_nice_ticks_cover_range_with_few_round_marks():
    for lo, hi in ((-0.5, 0.55), (-2.3, 2.4), (-5, 16), (0.1, 0.12), (-0.01, 0.02), (3, 3)):
        t = svg.nice_ticks(lo, hi)
        assert t[0] <= lo + 1e-9 and t[-1] >= hi - 1e-9 and len(t) <= 8 and t == sorted(t)
    assert svg.nice_ticks(-2.3, 2.4) == [-3, -2, -1, 0, 1, 2, 3]            # không kéo trục tới ±4


def test_tick_labels_are_distinct_and_not_over_rounded():
    for lo, hi in ((-0.5, 0.55), (0.1, 0.12), (-0.3, 0.55)):
        t = svg.nice_ticks(lo, hi)
        f = svg.tick_fmt(t)
        labels = [f(v) for v in t]
        assert len(set(labels)) == len(labels), labels
    assert svg.tick_fmt([0, 0.25, 0.5])(0.25) == "+0,25"


def test_bars_skip_missing_values_and_never_print_nan():
    s = svg.bars(["a", "b", "c"], [{"label": "x", "color": "#fff", "values": [1.0, None, float("nan")]}], band=(-1, 1), aria="t")
    assert s.count("<rect") == 2 and "nan" not in s.lower() and "None" not in s and s.startswith("<svg") and s.endswith("</svg>")   # 1 dải + 1 cột
    assert 'aria-label="t"' in s and "+1,00" in s


def test_hist_marker_and_empty_input():
    s = svg.hist(np.random.default_rng(0).normal(0, 1, 300), 1.5, marker_label="Ngoài mẫu +1,50")
    assert "Ngoài mẫu +1,50" in s and "nan" not in s.lower()
    assert svg.hist([None, float("nan")], 1.0, marker_label="x") == ""
    assert "Ngoài mẫu" in svg.hist([0.0, 0.1], 5.0, marker_label="Ngoài mẫu")          # marker ngoài khoảng dữ liệu vẫn vẽ được


def test_lines_handles_gaps_and_label_collision():
    d = [f"2026-01-{i:02d}" for i in range(1, 6)]
    s = svg.lines(d, [{"label": "a", "color": "#111", "values": [None, 1.0, 2.0, 3.0, 4.0]}, {"label": "b", "color": "#222", "values": [None, 1.0, 2.0, 3.0, 4.05]}])
    ys = [float(y) for y in re.findall(r'<text x="[\d.]+" y="([\d.]+)"[^>]*font-weight="700"', s)]
    assert len(ys) == 2 and abs(ys[0] - ys[1]) >= 16 and "nan" not in s.lower()
    assert svg.lines(d, [{"label": "a", "color": "#111", "values": [None] * 5}]) == ""


def test_load_explains_what_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "out_dir", lambda mode: tmp_path)
    with pytest.raises(FileNotFoundError, match="export_research_tables"):
        BT.load("real")


def test_drop_text_cases():
    assert BT.drop_text(0.4860, 0.1116) == "giảm 77% so với trước phí"
    assert "sau phí −0,20" in BT.drop_text(0.27, -0.20) and "giảm" not in BT.drop_text(0.27, -0.20)
    assert "trước phí" in BT.drop_text(0.02, -0.66) and "giảm" not in BT.drop_text(0.02, -0.66)


# ---------------------------------------------------------------- trang backtest trên số liệu thật
@pytest.fixture(scope="module")
def D():
    return BT.load("real")


@pytest.fixture(scope="module")
def page(D):
    return BT.render_backtest(D)


@needs_out
def test_page_is_selfcontained_and_complete(page):
    assert page.lower().count("<script") == 1 and not re.search(r"(src|href)=\"https?:", page) and "url(http" not in page
    assert page.count('role="tab"') == 4 and page.count('role="tabpanel"') == 4 and page.count("hidden>") == 3
    assert 'id="t-0a" data-m="0a" aria-controls="p-0a" aria-selected="true"' in page and 'class="topnav"' not in page
    shown = re.sub(r"<(script|style)>.*?</\1>", "", page, flags=re.S)                  # chỉ kiểm phần hiển thị, không kiểm mã JS/CSS
    assert not any(t in shown for t in BAD)
    for s in ("BACKTEST · PAIRS TRADING MBB–STB", "ĐÃ ĐÓNG BĂNG", "PHÍ LÀM SHARPE GIẢM BAO NHIÊU", "SHARPE RÒNG THEO NĂM", "SHARPE NGOÀI MẪU NẰM Ở ĐÂU", "LÃI LỖ RÒNG TÍCH LŨY",
              "ĐỘ NHẠY CHI PHÍ", "SO VỚI CÁC PHƯƠNG PHÁP KHÁC", "ĐỒNG LIÊN KẾT", "GIỚI HẠN VÀ LƯU Ý"):
        assert s in page, s


@needs_out
def test_numbers_come_from_the_frozen_tables(D, page):
    import pandas as pd
    ps = pd.read_csv(C.out_dir("real") / "tables" / "pair_summary.csv", dtype={"method": str})
    for m in ("0a", "0b", "1", "3"):
        oos = ps[(ps["method"] == m) & (ps["segment"] == "OOS")]["sharpe_net"].median()
        assert vn(oos, 2, True) in page, m
        assert D["methods"][m]["med"]["OOS"]["sharpe_net"] == pytest.approx(oos)
    iv = json.loads((C.out_dir("real") / "tables" / "is_vs_oos_sharpe.json").read_text(encoding="utf-8"))
    w = iv["methods"]["0a"]["windows"]
    assert vn(w["share_ge_pct"], 1) + "% số cửa sổ" in page and vn(iv["methods"]["0a"]["yearly"]["2021"], 2, True) in page
    ct = D["coint"]
    assert f"{sum(1 for r in ct if r['p_bonf'] < .05)}/{len(ct)} CẶP QUA KIỂM ĐỊNH" in page


@needs_out
def test_disclaimers_moved_here_are_all_present(page):
    for s in ("chưa qua kiểm định đồng liên kết", "Beta động chưa chứng tỏ hơn beta tĩnh", "Chi phí bào mòn", "Mẫu ngoài ngắn và rất ít lệnh", "chọn sau khi đã xem mẫu ngoài",
              "Cắt lỗ z = ∓3 và giá cắt trên thẻ khuyến nghị KHÔNG nằm trong", "Chân bán khống chưa khả thi", "Phí và khả năng thực thi là giả định", "thiên lệch sống sót",
              "ép vị thế về 0", "KHÔNG phải khuyến nghị đầu tư"):
        assert s in page, s
    assert 'id="gioi-han"' in page and "mô tả, làm sau khi xem mẫu ngoài" in page


@needs_out
def test_card_and_backtest_have_disjoint_research_content(page):
    from tests.test_render import FULL, make
    card = render.render_html(make(FULL))
    assert "Sharpe" not in card and "Bonferroni" not in card and "đồng liên kết" not in card
    assert "Sharpe" in page and "Bonferroni" in page


@needs_out
def test_limits_numbers_follow_data(D):
    items = BT.limits(D)
    assert len(items) >= 10 and all("nan" not in x.lower() for x in items)
    first = items[0]
    sel = next(r for r in D["coint"] if r["pair"] == D["pair"])
    assert vn(sel["p_value"], 4) in first and vn(sel["p_bonf"], 4) in first
    D2 = json.loads(json.dumps(D))
    for r in D2["coint"]:
        r["p_bonf"], r["p_bh"] = 0.01, 0.01                         # nếu mọi cặp qua kiểm định thì câu chữ phải đổi theo
    assert f"{len(D2['coint'])}/{len(D2['coint'])} qua Bonferroni" in BT.limits(D2)[0]


# ---------------------------------------------------------------- hành vi trong trình duyệt
@pytest.fixture()
def browser():
    pytest.importorskip("playwright")
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch()
        yield b
        b.close()


def visible(pg):
    return pg.evaluate("[...document.querySelectorAll('[role=tabpanel]')].filter(p=>!p.hidden).map(p=>p.dataset.m)")


@needs_out
def test_tabs_switch_and_layout_fits_on_phone(browser, tmp_path, D):
    f = tmp_path / "b.html"
    f.write_text(BT.render_backtest(D), encoding="utf-8")
    for width in (1048, 390):
        ctx = browser.new_context(viewport={"width": width, "height": 900})
        pg = ctx.new_page()
        log = []
        pg.on("pageerror", lambda e: log.append(str(e)))
        pg.on("console", lambda m: log.append(m.text) if m.type == "error" else None)
        pg.on("request", lambda r: log.append("NET " + r.url) if not r.url.startswith("file:") else None)
        pg.goto(f.as_uri())
        assert visible(pg) == ["0a"]
        for k in ("1", "0b", "3", "0a"):
            pg.click(f"#t-{k}")
            assert visible(pg) == [k] and pg.evaluate("location.hash") == f"#{k}"
            assert not pg.evaluate("document.documentElement.scrollWidth > document.documentElement.clientWidth"), (width, k)
        assert not any(t in pg.inner_text("body") for t in BAD) and log == []
        ctx.close()


@needs_out
def test_without_javascript_every_method_is_visible(browser, tmp_path, D):
    f = tmp_path / "b.html"
    f.write_text(BT.render_backtest(D), encoding="utf-8")
    pg = browser.new_context(java_script_enabled=False).new_page()
    pg.goto(f.as_uri())
    assert pg.evaluate("[...document.querySelectorAll('[role=tabpanel]')].every(p=>p.offsetParent!==null)") and not pg.locator(".tabs").is_visible()


@needs_out
def test_local_mode_writes_both_pages_and_nav_switches_between_them(browser, tmp_path, monkeypatch):
    """Luồng thật trên máy: `--local` ghi hai file cạnh nhau; bấm thanh chuyển để đổi qua lại."""
    monkeypatch.setattr(LR, "ROOT", tmp_path)
    LR.run("dash", "real", fetch=False, local=True)
    d = tmp_path / "dashboard" / "local"
    assert (d / "khuyen-nghi.html").exists() and (d / "backtest.html").exists()
    pg = browser.new_page(viewport={"width": 1048, "height": 900})
    pg.goto((d / "khuyen-nghi.html").as_uri())
    assert pg.get_attribute(".topnav a[aria-current=page]", "href") == "khuyen-nghi.html" and "PAIRS TRADING" in pg.inner_text("h1") and "BACKTEST" not in pg.inner_text("h1")
    pg.click("text=Backtest")
    assert pg.url.endswith("backtest.html") and "BACKTEST" in pg.inner_text("h1") and pg.get_attribute(".topnav a[aria-current=page]", "href") == "backtest.html"
    pg.click("text=Khuyến nghị hôm nay")
    assert pg.url.endswith("khuyen-nghi.html") and "BACKTEST" not in pg.inner_text("h1")
