import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C  # noqa: E402
from src import data  # noqa: E402
from tests.helpers import synth_small  # noqa: E402
from tools import live_report as LR  # noqa: E402

NOW = datetime(2026, 9, 3, 14, 0, tzinfo=LR.ICT)


def _fresh(frozen, n_new=3, partial_last=False, scale=1.0):
    idx = pd.bdate_range(frozen.index[-1] + pd.Timedelta(days=1), periods=n_new)
    rng = np.random.default_rng(0)
    new = pd.DataFrame({c: frozen[c].iloc[-1] * np.cumprod(1 + rng.normal(0, .01, n_new)) for c in frozen.columns}, index=idx)
    if partial_last:
        new.iloc[-1, 0] = np.nan
    old = frozen * scale
    out = pd.concat([old, new])
    out.index.name = frozen.index.name
    return out


def test_get_close_appends_new_sessions_and_keeps_frozen_history():
    frozen, _, _ = synth_small()
    c, info = LR.get_close(frozen, lambda s, a, b: _fresh(frozen), NOW)
    assert len(c) == len(frozen) + 3 and info["status"] == "ok" and info["integrity"]["ok"]
    pd.testing.assert_frame_equal(c.iloc[: len(frozen)], frozen)


def test_get_close_drops_partial_session_and_flags_adjusted_history():
    frozen, _, _ = synth_small()
    c, info = LR.get_close(frozen, lambda s, a, b: _fresh(frozen, partial_last=True), NOW)
    assert len(c) == len(frozen) + 2 and info["dropped_partial"] == 1
    c2, info2 = LR.get_close(frozen, lambda s, a, b: _fresh(frozen, scale=0.95), NOW)
    assert info2["integrity"]["ok"] is False and len(c2) == len(frozen) + 3


def test_get_close_falls_back_to_cache_on_error_or_missing_symbol():
    frozen, _, _ = synth_small()

    def boom(*a):
        raise TimeoutError("mạng")
    c, info = LR.get_close(frozen, boom, NOW)
    assert c is frozen and info["status"].startswith("cache: TimeoutError") and info["integrity"]["ok"] is None
    c, info = LR.get_close(frozen, lambda s, a, b: _fresh(frozen).drop(columns=frozen.columns[0]), NOW)
    assert c is frozen and info["status"].startswith("cache")
    c, info = LR.get_close(frozen, boom, NOW, fetch=False)
    assert c is frozen and "--no-fetch" in info["status"]


def test_is_provisional():
    d = pd.Timestamp("2026-09-03")
    assert LR.is_provisional(d, datetime(2026, 9, 3, 14, 0, tzinfo=LR.ICT))
    assert not LR.is_provisional(d, datetime(2026, 9, 3, 15, 0, tzinfo=LR.ICT))
    assert not LR.is_provisional(pd.Timestamp("2026-09-02"), datetime(2026, 9, 3, 11, 0, tzinfo=LR.ICT))


def test_embed_is_about_the_focus_method_only_and_respects_discord_limits():
    from tests.test_render import FULL, make
    rep = make(FULL, provisional=True)
    emb = LR.build_embed(rep, "x.png")
    text = str(emb)
    assert emb["title"].startswith("MBB-STB · OLS tĩnh") and emb["image"]["url"] == "attachment://x.png"
    assert not any(n in text for n in ("OLS trượt", "Kalman", "ML-β")) and "file HTML đính kèm" in emb["footer"]["text"]
    assert len(emb["title"]) <= 256 and len(emb["description"]) <= 4096 and len(emb["fields"]) <= 25 and all(len(f["value"]) <= 1024 and len(f["name"]) <= 256 for f in emb["fields"])
    assert emb["color"] == 0xD29922 and emb["description"].startswith("**ĐANG GIỮ VỊ THẾ**")
    assert emb["fields"][0]["name"].startswith("🔵 ĐANG GIỮ") and "`MUA MBB`" in emb["fields"][0]["value"] and "BÁN KHỐNG*" in emb["fields"][0]["value"]
    warn = " ".join(f["value"] for f in emb["fields"] if f["name"].startswith("⚠"))
    assert "TẠM TÍNH" in warn and "BÁN KHỐNG" in warn and "xem ảnh" not in warn and "đồng liên kết" not in warn   # cảnh báo thực hiện lệnh không bị cắt bỏ; cảnh báo nghiên cứu ở dashboard backtest
    assert sum(len(f["name"]) + len(f["value"]) for f in emb["fields"]) + len(emb["title"]) + len(emb["description"]) + len(emb["footer"]["text"]) <= 6000
    assert not any(k in text.lower() for k in ("sharpe", "drawdown", "bonferroni")) and "dashboard backtest" in emb["footer"]["text"]


def test_embed_follows_other_focus_and_flat_has_note_not_legs():
    from tests.test_render import FULL, make
    emb = LR.build_embed(make(FULL, focus="1"), "x.png")
    assert emb["title"].startswith("MBB-STB · Kalman") and "OLS tĩnh" not in str(emb) and "`MUA STB`" in emb["fields"][0]["value"]
    flat = LR.build_embed(make(FULL, focus="0b"), "x.png")
    assert flat["fields"][0]["name"].startswith("⚪ KHÔNG CÓ LỆNH") and "chưa vượt" in flat["fields"][0]["value"] and flat["color"] == 0x8B949E


@pytest.mark.skipif(not (C.out_dir("real") / "ml_beta_choice.json").exists(), reason="cần outputs/real")
def test_end_to_end_provisional_dry_run_and_mock_discord(tmp_path, monkeypatch):
    pytest.importorskip("playwright")
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    got = []

    class H(BaseHTTPRequestHandler):
        def _h(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            i = body.find(b'name="payload_json"')
            pj = body[i:].split(b"\r\n\r\n", 1)[1].split(b"\r\n--", 1)[0]
            got.append((self.command, self.path, json.loads(pj), body.count(b"filename=")))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")
        do_POST = _h
        do_PATCH = _h

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"
    monkeypatch.setenv("DISCORD_API_BASE", base)
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", base + "/webhook/SECRET")
    monkeypatch.setenv("DISCORD_APPLICATION_ID", "123")
    monkeypatch.setenv("DISCORD_INTERACTION_TOKEN", "tok")
    frozen = data.load_close("real")
    loader = lambda s, a, b: _fresh(frozen, n_new=4)
    rep = LR.run("mid", "real", out=tmp_path, now=NOW, loader=loader, capital=50_000_000)
    m = rep["meta"]
    assert m["provisional"] and m["as_of"] == "2026-09-03" and m["capital"] == 50_000_000 and len(rep["methods"]) == 4
    htmls = list(tmp_path.glob("*.html"))
    assert len(htmls) == 1 and not list(tmp_path.glob("*.static.html"))                                  # trang tĩnh để chụp ảnh đã được dọn
    html = htmls[0].read_text(encoding="utf-8")
    assert "TẠM TÍNH" in html and html.count('role="tab"') == 4 and html.lower().count("<script") == 1 and next(tmp_path.glob("*.png")).stat().st_size > 50_000
    LR.run("dash", "real", out=tmp_path, now=NOW, loader=loader)
    srv.shutdown()
    assert [g[0] for g in got] == ["POST", "PATCH"] and got[0][1].startswith("/webhook/SECRET") and "/webhooks/123/tok/messages/@original" in got[1][1]
    assert all(g[3] == 2 and g[2]["embeds"][0]["image"]["url"].startswith("attachment://") for g in got)
    assert all(g[2]["embeds"][0]["title"].startswith("MBB-STB · OLS tĩnh") and "Kalman" not in str(g[2]["embeds"][0]) for g in got)
    assert [a["filename"].rsplit(".", 1)[1] for a in got[0][2]["attachments"]] == ["png", "html"]
    assert "LỆNH TỨC THỜI" in got[1][2]["embeds"][0]["title"] and "LỆNH TỨC THỜI" not in got[0][2]["embeds"][0]["title"]       # lệnh /chi_bao có nhãn riêng
    assert got[1][2]["attachments"][0]["filename"].endswith("_tuc_thoi.png") and got[0][2]["attachments"][0]["filename"].endswith("_mid.png")


def test_chunks_never_drop_lines():
    lines = [f"• dòng {i} " + "x" * 300 for i in range(9)]
    ch = LR._chunks(lines)
    assert all(len(c) <= 1000 for c in ch) and len(ch) >= 3 and "\n".join(ch).count("• dòng") == 9
    assert LR._chunks([]) == [] and LR._chunks(["a" * 2000])[0].endswith("…") and len(LR._chunks(["a" * 2000])[0]) <= 1000
