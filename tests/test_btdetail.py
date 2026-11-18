"""Backtest chi tiết (src/btdetail.py, dashboard/backtest_detail.py, tools/backtest_report.py).

Hầu hết test chạy trên dữ liệu giả lập, không cần outputs/real, không cần mạng. Test cuối cùng đối chiếu với kết quả thật khi có."""
import inspect
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dashboard import backtest_detail as BDt  # noqa: E402
from dashboard import render  # noqa: E402
from src import btdetail as BD  # noqa: E402
from src import config as C  # noqa: E402
from src import data  # noqa: E402
from src import estimators as E  # noqa: E402
from src.branches import run_branch  # noqa: E402
from tools import live_report as LR  # noqa: E402

BAD = ("NaN", "undefined", ">None<", "Infinity")
HAS_OUT = (C.out_dir("real") / "tables" / "pair_summary.csv").exists() and (C.out_dir("real") / "branch_0a_meta.json").exists()
needs_out = pytest.mark.skipif(not HAS_OUT, reason="cần outputs/real (chạy notebook 01 đến 05 và tools/export_research_tables.py)")


def long_close(n: int = 760, seed: int = 3) -> pd.DataFrame:
    """Hai mã đồng liên kết giả lập, lịch cắt qua ranh giới mẫu trong / mẫu ngoài (31/12/2025)."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2023-09-01", periods=n)
    stb = 20 * np.exp(np.cumsum(rng.normal(0, 0.012, n)))
    u = np.zeros(n)
    for t in range(1, n):
        u[t] = 0.9 * u[t - 1] + rng.normal(0, 0.4)
    return pd.DataFrame({"CTG": 5 + 0.5 * stb + u, "STB": stb}, index=idx)


def branch(close: pd.DataFrame, m: str = "0b") -> pd.DataFrame:
    return run_branch(close, [("CTG", "STB")], BD.estimators("level")[m])[0]


# ---------------------------------------------------------------- phân tích
def test_trades_add_up_to_total_net_and_flag_open_trade():
    df = branch(long_close())
    tr = BD.trade_list(df)
    assert len(tr) > 5 and abs(sum(t["net"] for t in tr) - df["net"].sum()) < 1e-12
    assert all(t["days"] > 0 and t["cost"] >= 0 and abs(t["gross"] - t["cost"] - t["net"]) < 1e-12 for t in tr)
    held = [i for i in range(100, len(df)) if df["pos"].iloc[i] != 0]
    cut = df.iloc[:held[len(held) // 2] + 1]                      # cắt đúng lúc đang giữ lệnh
    t2 = BD.trade_list(cut)
    assert t2[-1]["open"] and t2[-1]["exit"] is None and abs(sum(t["net"] for t in t2) - cut["net"].sum()) < 1e-12
    st = BD.trade_stats(t2)
    assert st["n_open"] == 1 and st["n"] == len(t2) - 1                 # lệnh mở không vào thống kê lệnh đã đóng


def test_segments_partition_and_match_research_summary():
    df = branch(long_close())
    fl = pd.Timestamp(df["date"].iloc[-30])
    m = BD.seg_masks(df, fl)
    assert (m["is"].astype(int) + m["oos"] + m["new"] == 1).all() and m["all"].all() and m["recent"].sum() == BD.RECENT_DAYS
    assert m["new"].sum() == 29 and (pd.to_datetime(df["date"])[m["new"]] > fl).all()
    from src.pnl import bt_summary
    s = BD.seg_summary(df, m["oos"])
    ref = bt_summary(df[m["oos"]])
    assert s["sharpe_net"] == ref["sharpe_net"] and s["n_trades"] == ref["n_trades"] and s["max_dd"] == ref["max_dd"]
    assert BD.seg_summary(df, np.zeros(len(df), bool)) is None


def test_pair_report_shapes_drawdown_and_monthly():
    df = branch(long_close())
    R = BD.pair_report(df, None)
    assert len(R["dates"]) == len(R["cum"]) == len(R["dd"]) == len(df) and max(R["dd"]) <= 1e-9 and R["segs"]["new"] is None
    assert abs(R["cum"][-1] - 100 * df["net"].sum()) < 1e-9
    assert abs(sum(r["total"] for r in R["monthly"].values()) - R["cum"][-1]) < 1e-9
    assert abs(R["dd_info"]["max"] - min(R["dd"])) < 1e-9 and R["dd_info"]["longest_days"] >= 0


def test_recompute_extended_data_leaves_history_unchanged():
    """Nối thêm phiên mới KHÔNG được làm đổi lãi lỗ của các ngày đã có (trừ phiên cuối bị pipeline ép về 0)."""
    full = long_close(780)
    old = full.iloc[:760]
    a = BD.recompute(old, [("CTG", "STB")], "level", None, ["0a", "0b", "1"])
    b = BD.recompute(full, [("CTG", "STB")], "level", None, ["0a", "0b", "1"])
    for m in a:
        c = BD.compare_with_frozen(b[m], a[m], old.index[-1])
        assert c["ok"] and c["n_rows"] > 600, (m, c)
    assert len(b["0a"]) == 780 and b["0a"]["is_oos"].iloc[-1]
    broken = b["0a"].copy()
    broken.loc[broken.index[200], "net"] += 0.01                 # làm hỏng một ngày cũ: phải bị phát hiện
    assert not BD.compare_with_frozen(broken, a["0a"], old.index[-1])["ok"]


# ---------------------------------------------------------------- trang HTML
def fake_outputs(tmp_path, monkeypatch):
    (tmp_path / "main_pair.json").write_text(json.dumps({"pair": "CTG-STB"}), encoding="utf-8")
    (tmp_path / "declared_params.json").write_text(json.dumps({"FEE": 0.0023, "ENTRY_Z": 2.0, "EXIT_Z": 0.0}), encoding="utf-8")
    monkeypatch.setattr(C, "out_dir", lambda mode: tmp_path)


def data_for(tmp_path, monkeypatch, with_new: bool, methods=("0a", "0b", "1")):
    fake_outputs(tmp_path, monkeypatch)
    close = long_close(780)
    dfs = {m: branch(close, m) for m in methods}
    fl = close.index[-21] if with_new else None
    return BDt.make_data("real", dfs, frozen_last=fl, focus="0b", source="fresh" if with_new else "frozen", fetch_status="thử",
                         check={m: BD.compare_with_frozen(dfs[m], dfs[m], close.index[-21]) for m in methods} if with_new else None,
                         integrity={"ok": True, "max_rel_diff": 0.0} if with_new else None, now=datetime(2026, 9, 1, 10, 0))


def visible(h: str) -> str:
    t = re.sub(r"<script.*?</script>|<style.*?</style>|<svg.*?</svg>", "", h, flags=re.S)
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", t))


def test_page_has_method_tabs_focus_and_no_broken_values(tmp_path, monkeypatch):
    D = data_for(tmp_path, monkeypatch, with_new=False)
    h = BDt.render_detail(D)
    assert h.count('role="tab"') == 3 and 'id="t-0b" data-m="0b" aria-controls="p-0b" aria-selected="true"' in h     # --focus 0b mở sẵn
    assert h.count('role="tabpanel"') == 3 and h.count(" hidden>") == 2 and "CHỈ DÙNG TRÊN MÁY" in h and "KHÔNG TẢI GIÁ" in h
    assert not any(b in visible(h) for b in BAD) and "Phiên mới" not in visible(h).split("GIỚI HẠN")[0].split("SO SÁNH")[0]
    assert "Sharpe ròng" in h and "SUY GIẢM" not in h and "TỪNG LỆNH" in h and "LÃI LỖ THEO THÁNG" in h and "MỌI CẶP" in h
    assert 'class="topnav"' in h and 'aria-current="page">Chi tiết từng phương pháp' in h
    assert 'class="topnav"' not in BDt.render_detail(D, nav=False)


def test_page_with_new_data_adds_segment_marker_and_consistency_section(tmp_path, monkeypatch):
    D = data_for(tmp_path, monkeypatch, with_new=True)
    assert D["has_new"] and D["frozen_last"] is not None
    h = BDt.render_detail(D)
    v = visible(h)
    assert "CÓ DỮ LIỆU MỚI ĐẾN" in h and "Phiên mới" in v and "KIỂM TRA TÍNH NHẤT QUÁN" in v and "nằm NGOÀI nghiên cứu" in v
    assert 'stroke-dasharray="5 4"' in h and not any(b in v for b in BAD)


def test_pair_and_method_selection_errors_are_clear(tmp_path, monkeypatch):
    fake_outputs(tmp_path, monkeypatch)
    close = long_close(700)
    dfs = {"0a": branch(close, "0a")}
    with pytest.raises(ValueError, match="không có trong dữ liệu"):
        BDt.make_data("real", dfs, frozen_last=None, pair="AAA-BBB")
    with pytest.raises(ValueError):
        BDt.make_data("real", dfs, frozen_last=None, methods=["1"])
    D = BDt.make_data("real", dfs, frozen_last=None, methods=["0a", "3"], focus="3")
    assert D["methods"] == ["0a"] and D["focus"] == "0a"                         # phương pháp không có dữ liệu bị bỏ, focus quay về 0a


# ---------------------------------------------------------------- chỉ chạy trên máy
def test_never_written_into_dist_and_never_in_sent_paths(tmp_path, monkeypatch):
    D = data_for(tmp_path, monkeypatch, with_new=False)
    with pytest.raises(ValueError, match="dist"):
        BDt.write(D, ROOT / "dashboard" / "dist" / "x.html")
    assert BDt.write(D, tmp_path / "ok.html").exists()
    assert BDt.OUT_DEFAULT.parent.name == "local"
    for p in [ROOT / ".github" / "workflows" / "report.yml", ROOT / "worker" / "src" / "index.js", ROOT / "worker" / "register_commands.mjs"]:
        assert "backtest" not in p.read_text(encoding="utf-8").lower(), p
    # trong live_report, trang chi tiết chỉ được dựng ở nhánh --local; đường gửi Discord (run) không nhắc tới
    assert "backtest_detail" not in inspect.getsource(LR.run) and "backtest_detail" in inspect.getsource(LR._write_local)
    assert "post_webhook" not in inspect.getsource(BDt) and "patch_original" not in inspect.getsource(BDt)
    from tools import backtest_report as BR
    assert "post_webhook" not in inspect.getsource(BR) and "patch_original" not in inspect.getsource(BR) and "DISCORD" not in inspect.getsource(BR)


def test_nav_lists_detail_page_but_sent_card_has_no_nav():
    h = render.nav_html("detail")
    assert 'href="backtest-chi-tiet.html" aria-current="page"' in h and 'href="khuyen-nghi.html"' in h and 'href="backtest.html"' in h


# ---------------------------------------------------------------- kết quả thật
@needs_out
def test_frozen_numbers_match_research_tables_exactly():
    D = BDt.load_frozen("real")
    ps = pd.read_csv(C.out_dir("real") / "tables" / "pair_summary.csv", dtype={"method": str})
    for m in D["methods"]:
        R = D["reports"][m]
        for seg, name in (("is", "IS"), ("oos", "OOS")):
            row = ps[(ps["method"] == m) & (ps["segment"] == name) & (ps["pair"] == D["pair"])].iloc[0]
            s = R["segs"][seg]
            assert abs(s["sharpe_net"] - row["sharpe_net"]) < 1e-9 and abs(s["total_net"] - row["pnl_net"]) < 1e-9 and abs(s["max_dd"] - row["max_dd"]) < 1e-9
        assert abs(sum(t["net"] for t in R["trades"]) - R["cum"][-1] / 100) < 1e-9
    h = BDt.render_detail(D)
    assert not any(b in visible(h) for b in BAD) and h.count('role="tab"') == 4


@needs_out
def test_cli_fetch_with_fake_loader_adds_new_sessions_and_stays_consistent(tmp_path):
    from tools import backtest_report as BR
    fc = data.load_close("real")
    rng = np.random.default_rng(1)
    idx = pd.bdate_range(fc.index[-1] + pd.offsets.BDay(1), periods=5)
    com = rng.normal(0, 0.01, len(idx))
    new = pd.DataFrame({c: fc[c].iloc[-1] * np.exp(np.cumsum(com + rng.normal(0, 0.005, len(idx)))) for c in fc.columns}, index=idx)
    fresh = pd.concat([fc, new]).rename_axis(fc.index.name)
    out = BR.run("real", fetch=True, methods=["0a", "0b", "1"], loader=lambda s, a, b: fresh, now=datetime(2026, 9, 9, 16, 0, tzinfo=LR.ICT), out=tmp_path / "p.html", progress=lambda s: None)
    h = out.read_text(encoding="utf-8")
    assert "CÓ DỮ LIỆU MỚI ĐẾN" in h and "kết quả khớp bản đóng băng" in visible(h) and h.count('role="tab"') == 3
    # tải giá lỗi: dùng bản đóng băng và ghi rõ lý do
    def boom(s, a, b):
        raise ConnectionError("không có mạng")
    out2 = BR.run("real", fetch=True, loader=boom, now=datetime(2026, 9, 9, 16, 0, tzinfo=LR.ICT), out=tmp_path / "q.html", progress=lambda s: None)
    t2 = visible(out2.read_text(encoding="utf-8"))
    assert "không tải được giá" in t2 and "ConnectionError" in t2 and "CÓ DỮ LIỆU MỚI" not in t2
