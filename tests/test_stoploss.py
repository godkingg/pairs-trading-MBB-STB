import numpy as np
import pandas as pd
import pytest

from src import recommend as R
from src.pnl import zscore
from tools import live_report as LR
from tests.test_recommend import COINT, META, P

N = 20


def zlast(prev, x, window=N):
    return float(zscore(pd.Series(np.r_[prev, x]), window).iloc[-1])


@pytest.mark.parametrize("window,k", [(20, 3.0), (20, 2.5), (30, 3.5), (15, 2.0)])
def test_stop_spread_solves_the_pipeline_zscore_exactly(window, k):
    rng = np.random.default_rng(window)
    prev = rng.normal(0, 1, window - 1).cumsum() * 0.3
    lo, hi = R.stop_spread(prev, k, window)
    assert lo < prev.mean() < hi and zlast(prev, lo, window) == pytest.approx(-k, abs=1e-9) and zlast(prev, hi, window) == pytest.approx(k, abs=1e-9)


def test_stop_spread_returns_none_when_unsolvable():
    prev = np.random.default_rng(0).normal(size=9)
    assert R.stop_spread(prev, 3.0, 10) is None                      # z tối đa với 10 điểm chỉ (n-1)/√n ≈ 2,85 < 3
    assert R.stop_spread(np.ones(19), 3.0, 20) is None              # σ = 0
    assert R.stop_spread(np.r_[np.ones(18), np.nan], 3.0, 20) is None
    assert R.stop_spread(np.ones(5), 3.0, 20) is None               # sai độ dài


def make_df(n=80, seed=0, pos=None):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2026-01-05", periods=n)
    y = pd.Series(20 + rng.normal(0, .15, n).cumsum(), index=idx)
    x = pd.Series(70 + rng.normal(0, .5, n).cumsum(), index=idx)
    a, b = 1.0, 0.25
    spread = y - a - b * x
    d = pd.DataFrame({"beta": b, "beta_next": b, "alpha": a, "alpha_next": a, "spread": spread, "z": zscore(spread, N),
                      "pos": np.zeros(n) if pos is None else np.array(pos, float)}, index=idx)
    return d, pd.DataFrame({"MBB": y, "STB": x}), (a, b)


@pytest.mark.parametrize("pos,adverse", [(1, -3.0), (-1, 3.0)])
def test_stop_prices_make_next_session_z_hit_the_stop(pos, adverse):
    d, close, (a, b) = make_df()
    py, px = float(close["MBB"].iloc[-1]), float(close["STB"].iloc[-1])
    sp = R.stop_prices(d, py, px, pos, 3.0, N)
    prev = d["spread"].iloc[-(N - 1):].to_numpy()
    # đặt giá Y tới mức cắt (X giữ nguyên) và ngược lại: z phiên kế tiếp phải chạm đúng ngưỡng bất lợi
    assert zlast(prev, sp["Y"] - a - b * px) == pytest.approx(adverse, abs=1e-9)
    assert zlast(prev, py - a - b * sp["X"]) == pytest.approx(adverse, abs=1e-9)


def test_stop_price_directions_for_each_leg():
    d, close, _ = make_df()
    py, px = float(close["MBB"].iloc[-1]), float(close["STB"].iloc[-1])
    long_ = R.stop_prices(d, py, px, +1, 3.0, N)       # mua Y, bán X: Y giảm hoặc X tăng là bất lợi
    short_ = R.stop_prices(d, py, px, -1, 3.0, N)      # bán Y, mua X: Y tăng hoặc X giảm là bất lợi
    assert long_["Y"] < py and long_["X"] > px and short_["Y"] > py and short_["X"] < px


def report(pos, z=None, stop_z=3.0, d=None):
    d0, close, _ = make_df(pos=pos)
    d = d0 if d is None else d
    if z is not None:
        d = d.copy(); d["z"] = np.r_[d["z"].to_numpy()[:-len(z)], z]
    res = {"0a": d}
    meta = {**META, "as_of": str(close.index[-1].date()), "today": str(close.index[-1].date())}
    return R.build_report(res, close, meta, {**P, "stop_z": stop_z}, COINT), close


def pos_seq(n, segs):
    p = np.zeros(n)
    for s, e, v in segs:
        p[s:e] = v
    return p


def test_new_entry_shows_stop_levels_per_leg_and_note():
    rep, close = report(pos_seq(80, [(79, 80, 1)]), z=[0.0, -2.4])
    r = rep["methods"][0]
    assert r["action"] == "VÀO LỆNH" and r["stop"]["z"] == -3.0
    buy, sell = r["legs"]
    assert buy["side"] == "MUA" and buy["stop_dir"] == "≤" and buy["stop_price"] < buy["price"] and buy["stop_pct"] < 0
    assert sell["side"] == "BÁN KHỐNG" and sell["stop_dir"] == "≥" and sell["stop_price"] > sell["price"] and sell["stop_pct"] > 0
    assert "Cắt lỗ nếu phiên kế tiếp có z ≤ −3" in r["note"]
    assert any("Cắt lỗ" in w and "chưa được kiểm chứng" in w for w in r["warnings"]) and rep["chart"]["stop_z"] == 3.0


def test_breach_on_entry_day_means_do_not_enter():
    rep, _ = report(pos_seq(80, [(79, 80, 1)]), z=[0.0, -3.4])
    r = rep["methods"][0]
    assert r["action"] == "KHÔNG VÀO LỆNH" and r["legs"] == [] and "không vào lệnh" in r["note"]
    assert rep["headline"]["text"] == "KHÔNG CÓ LỆNH"


def test_breach_while_holding_triggers_cut_with_reversed_legs():
    rep, _ = report(pos_seq(80, [(70, 80, 1)]), z=[-2.2, -3.2])
    r = rep["methods"][0]
    assert r["action"] == "CẮT LỖ" and [(g["side"], g["symbol"]) for g in r["legs"]] == [("BÁN", "MBB"), ("MUA LẠI", "STB")]
    assert all(g["shares"] is None for g in r["legs"]) and "vượt ngưỡng cắt lỗ −3" in r["note"]
    assert rep["headline"]["tone"] == "sell" and "CẮT LỖ" in rep["headline"]["text"] and rep["headline"]["n_cut"] == 1 and rep["headline"]["n_hold"] == 0


def test_short_spread_cut_is_at_plus_k():
    rep, _ = report(pos_seq(80, [(70, 80, -1)]), z=[2.2, 3.3])
    r = rep["methods"][0]
    assert r["action"] == "CẮT LỖ" and [(g["side"], g["symbol"]) for g in r["legs"]] == [("BÁN", "STB"), ("MUA LẠI", "MBB")] and "+3" in r["note"]


def test_after_cut_stays_flat_until_cycle_ends_without_repeating_alerts():
    z_hist = np.zeros(80)
    z_hist[75], z_hist[76:79] = -3.1, [-3.2, -2.5, -1.0]
    d, close, _ = make_df(pos=pos_seq(80, [(70, 79, 1)]))
    d = d.copy(); d["z"] = z_hist
    d2 = d.copy(); d2["pos"] = pos_seq(80, [(70, 80, 1)])                    # cùng chu kỳ nhưng còn kéo dài: đã cắt ở phiên 75
    rep = report(None, d=d2)[0]["methods"][0]
    assert rep["action"] == "ĐÃ CẮT LỖ" and rep["legs"] == []
    d3 = d.copy(); d3["pos"] = pos_seq(80, [(70, 79, 1)]); d3.iloc[-1, d3.columns.get_loc("z")] = 0.1
    end = report(None, d=d3)[0]["methods"][0]
    assert end["action"] == "KHÔNG CÓ LỆNH" and "đã được cắt lỗ" in end["note"]


def test_no_breach_cycle_end_is_a_normal_exit():
    d, _, _ = make_df(pos=pos_seq(80, [(70, 79, 1)]))
    d = d.copy(); d["z"] = np.r_[np.full(70, 0.0), np.full(9, -2.4), 0.1]
    assert report(None, d=d)[0]["methods"][0]["action"] == "ĐÓNG VỊ THẾ"


def test_stop_disabled_removes_everything():
    rep, _ = report(pos_seq(80, [(79, 80, 1)]), z=[0.0, -3.4], stop_z=None)
    r = rep["methods"][0]
    assert r["action"] == "VÀO LỆNH" and r["stop"] is None and all("stop_price" not in g for g in r["legs"])
    assert rep["chart"]["stop_z"] is None and not any("Cắt lỗ" in w for w in rep["warnings"] + r["warnings"]) and "cắt lỗ" not in r["note"].lower()


def test_unsolvable_window_gives_no_levels_but_still_works():
    d, close, _ = make_df(pos=pos_seq(80, [(79, 80, 1)]))
    meta = {**META, "as_of": str(close.index[-1].date()), "today": str(close.index[-1].date())}
    rep = R.build_report({"0a": d}, close, meta, {**P, "stop_z": 3.0, "z_window": 10}, COINT)    # k = 3 không đạt được với 10 điểm
    r = rep["methods"][0]
    assert r["stop"] is None and all("stop_price" not in g for g in r["legs"])


def test_card_and_embed_show_stop_prices():
    from dashboard import render
    rep, _ = report(pos_seq(80, [(79, 80, 1)]), z=[0.0, -2.4])
    h = render.render_html(rep, only="0a")
    assert "Giá cắt lỗ" in h and "≤ " in h and "≥ " in h and "cắt lỗ ∓3" in h and "stroke=\"#ef5350\"" in h and "sharpe" not in h.lower()
    rep["meta"].update({"kind": "close"})
    emb = LR.build_embed(rep, "x.png")
    assert "cắt ≤" in emb["fields"][0]["value"] and "cắt ≥" in emb["fields"][0]["value"]
    cut, _ = report(pos_seq(80, [(70, 80, 1)]), z=[-2.2, -3.2])
    cut["meta"]["kind"] = "close"
    assert "CẮT LỖ" in render.render_html(cut, only="0a") and emb["fields"][0]["name"].startswith("🟢") and LR.build_embed(cut, "x.png")["fields"][0]["name"].startswith("🛑")


def test_resolve_stop_z_precedence():
    assert LR.resolve_stop_z(None, {}) == 3.0
    assert LR.resolve_stop_z(None, {"STOP_Z": "2.5"}) == 2.5
    assert LR.resolve_stop_z(4.0, {"STOP_Z": "2.5"}) == 4.0
    assert LR.resolve_stop_z(0, {}) is None and LR.resolve_stop_z(None, {"STOP_Z": "0"}) is None and LR.resolve_stop_z(None, {"STOP_Z": " "}) == 3.0


def test_stop_state_unit():
    n = 10
    pos = np.array([0, 0, 1, 1, 1, 1, 1, 0, 0, 0.0])
    z = np.array([0, 0, -2.1, -2.5, -3.2, -2.0, -1.0, 0.1, 0, 0])
    assert R.stop_state(pos[:6], z[:6], 3.0) == ("cut_before", 2)          # chạm ở phiên 4, hôm nay là phiên 5
    assert R.stop_state(pos[:5], z[:5], 3.0) == ("cut_today", 2)
    assert R.stop_state(pos[:4], z[:4], 3.0) == (None, 2)
    assert R.stop_state(pos[:8], z[:8], 3.0)[0] == "cut_before"            # vừa hết chu kỳ ở phiên cuối, đã cắt trước đó
    assert R.stop_state(pos[:6], z[:6], None) == (None, None) and R.stop_state(pos[:2], z[:2], 3.0) == (None, None)


def test_real_data_stop_price_makes_the_full_pipeline_give_exactly_the_stop_z():
    """Trên giá thật đã lưu: thêm một phiên giả định mà giá Y (hoặc X) đúng bằng mức cắt lỗ, chạy lại toàn bộ pipeline tín hiệu
    (OLS tĩnh, OLS trượt, Kalman): z của phiên mới phải đúng bằng ∓3. Kiểm chứng cả công thức lẫn α, β ngày kế."""
    from src import config as C, data, live
    out = C.out_dir("real")
    if not (out / "coint_table.csv").exists():
        pytest.skip("cần outputs/real")
    close = data.load_close("real")
    screen = pd.read_csv(out / "coint_table.csv")
    pairs = list(zip(screen.sym_y, screen.sym_x))
    base = live.compute(close, pairs, "MBB-STB", "level", None)
    py, px = float(close["MBB"].iloc[-1]), float(close["STB"].iloc[-1])
    nxt = close.index[-1] + pd.offsets.BDay(1)
    for pos, target in ((1, -3.0), (-1, 3.0)):
        for m in ("0a", "0b", "1"):
            sp = R.stop_prices(base[m], py, px, pos, 3.0, 20)
            assert sp is not None, m
            for leg, y, x in (("Y", sp["Y"], px), ("X", py, sp["X"])):
                c2 = close.copy()
                c2.loc[nxt] = close.iloc[-1]
                c2.loc[nxt, "MBB"], c2.loc[nxt, "STB"] = y, x
                z = live.compute(c2, pairs, "MBB-STB", "level", None)[m]["z"].iloc[-1]
                assert z == pytest.approx(target, abs=1e-6), (m, pos, leg, z)
