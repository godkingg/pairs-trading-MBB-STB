import numpy as np
import pandas as pd
import pytest

from src import recommend as R

P = {"entry_z": 2.0, "exit_z": 0.0, "z_window": 20, "fee": 0.0023, "capital": 100_000_000}
META = {"pair": "MBB-STB", "sym_y": "MBB", "sym_x": "STB", "as_of": "2026-01-09", "today": "2026-01-09", "kind": "close", "provisional": False,
        "fetch_status": "ok", "integrity": {"ok": True}, "source": "vnstock (DNSE)", "generated_at": "09/01/2026 15:05 ICT"}
COINT = {"n_pairs": 28, "n_bonferroni": 0, "selected_passes": False}


def fake(pos, z=None, beta=0.3, n=None):
    """Dữ liệu giả cho một phương pháp: pos là chuỗi vị thế cuối cùng; giá Y = 20, X = 70 (nghìn đồng), có chỗ để kiểm tra giá vào."""
    n = n or len(pos)
    idx = pd.bdate_range("2025-12-15", periods=n)
    z = z if z is not None else [0.0] * n
    d = pd.DataFrame({"beta": beta, "beta_next": beta, "alpha": 0.0, "spread": 0.0, "z": z, "pos": np.array(pos, float)}, index=idx)
    close = pd.DataFrame({"MBB": np.linspace(20, 22, n), "STB": np.linspace(70, 77, n)}, index=idx)
    return d, close


def report(pos, z, **kw):
    d, close = fake(pos, z)
    res = {"0a": d, "0b": d, "1": d, "3": d}
    return R.build_report(res, close, {**META, "as_of": str(close.index[-1].date()), "today": str(close.index[-1].date()), **kw}, P, COINT), close


def test_vn_formatting():
    assert R.vn(1234.5, 1) == "1.234,5" and R.vn(-0.37, 2, True) == "−0,37" and R.vn(0.001, 2, True) == "0,00"
    assert R.vn(None) == "—" and R.vn(float("nan")) == "—" and R.vn_int(2100) == "2.100" and R.vn_date("2026-08-28") == "28/08/2026"


def test_size_legs_lots_and_weights():
    s = R.size_legs(20.0, 70.0, 0.3, 100_000_000)
    assert all(x % 100 == 0 for x in s["shares"]) and abs(sum(s["weight"]) - 1) < 1e-12
    assert s["total"] <= 100_000_000 and s["total"] > 0.9 * 100_000_000
    assert abs(s["value"][1] / s["value"][0] - 0.3 * 70 / 20) < 0.05      # tỷ lệ giá trị bám β·X : Y
    assert R.size_legs(20.0, 70.0, -0.1, 1e8) is None and R.size_legs(20.0, 70.0, float("nan"), 1e8) is None
    tiny = R.size_legs(20.0, 70.0, 0.3, 1_000_000)
    assert tiny["shares"][1] == 0 or tiny["total"] <= 1_000_000


def test_new_long_spread_buys_y_sells_x():
    rep, close = report([0, 0, 0, 1], [0, 0, 0, -2.3])
    r = rep["methods"][0]
    assert r["action"] == "VÀO LỆNH" and [g["side"] for g in r["legs"]] == ["MUA", "BÁN KHỐNG"] and [g["symbol"] for g in r["legs"]] == ["MBB", "STB"]
    assert r["legs"][0]["shares"] > 0 and "rẻ tương đối" in r["note"] and "−2,30" in r["note"]
    assert rep["headline"]["tone"] == "buy" and rep["headline"]["n_new"] == 4 and "MUA MBB · BÁN KHỐNG STB" in rep["headline"]["text"]


def test_new_short_spread_sells_y_buys_x():
    rep, _ = report([0, 0, 0, -1], [0, 0, 0, 2.4])
    r = rep["methods"][0]
    assert [g["side"] for g in r["legs"]] == ["MUA", "BÁN KHỐNG"] and [g["symbol"] for g in r["legs"]] == ["STB", "MBB"]   # chân MUA luôn đứng trước
    assert "đắt tương đối" in r["note"] and "MUA STB · BÁN KHỐNG MBB" in rep["headline"]["text"]


def test_holding_has_entry_price_pnl_and_days():
    rep, close = report([0, 1, 1, 1, 1], [0, -2.2, -1.5, -1.0, -0.5])
    r = rep["methods"][0]
    assert r["action"] == "ĐANG GIỮ" and r["days_held"] == 3 and r["entry_date"] == str(close.index[1].date())
    buy, sell = r["legs"]
    assert abs(buy["entry_price"] - close["MBB"].iloc[1]) < 1e-12 and abs(buy["pnl"] - (close["MBB"].iloc[-1] / close["MBB"].iloc[1] - 1)) < 1e-12
    assert abs(sell["pnl"] + (close["STB"].iloc[-1] / close["STB"].iloc[1] - 1)) < 1e-12          # chân bán: lãi khi giá giảm
    assert rep["headline"]["text"] == "KHÔNG CÓ LỆNH MỚI" and rep["headline"]["n_hold"] == 4


def test_exit_reverses_both_legs_without_sizes():
    rep, _ = report([0, 1, 1, 0], [0, -2.2, -1.0, 0.1])
    r = rep["methods"][0]
    assert r["action"] == "ĐÓNG VỊ THẾ" and [(g["side"], g["symbol"]) for g in r["legs"]] == [("BÁN", "MBB"), ("MUA LẠI", "STB")]
    assert all(g["shares"] is None for g in r["legs"]) and rep["headline"]["tone"] == "sell"


def test_flat_has_no_legs_and_headline():
    rep, _ = report([0, 0, 0, 0], [0, 0.5, -0.4, 0.3])
    r = rep["methods"][0]
    assert r["action"] == "KHÔNG CÓ LỆNH" and r["legs"] == [] and "chưa vượt 2" in r["note"]
    assert rep["headline"]["text"] == "KHÔNG CÓ LỆNH" and rep["headline"]["tone"] == "flat"


def test_nonpositive_beta_explains_missing_sizes():
    d, close = fake([0, 0, 0, 1], [0, 0, 0, -2.5], beta=-0.2)
    rep = R.build_report({"0a": d}, close, {**META, "as_of": str(close.index[-1].date()), "today": str(close.index[-1].date())}, P, COINT)
    assert rep["methods"][0]["legs"] == [] and "β không dương" in rep["methods"][0]["note"]


def test_warnings_are_data_driven():
    rep, _ = report([0, 0, 0, 1], [0, 0, 0, -2.5])
    w = " ".join(rep["warnings"])
    assert rep["warnings"] == [] and "đồng liên kết" not in w                      # cảnh báo nghiên cứu đã chuyển sang dashboard backtest
    assert any("BÁN KHỐNG" in x for x in rep["methods"][0]["warnings"])           # câu ảnh hưởng đến việc thực hiện lệnh vẫn ở lại
    rep, _ = report([0, 0, 0, 0], [0, 0, 0, 0.1], provisional=True, provisional_time="14:00", fetch_status="cache: TimeoutError", dropped_partial=1, stale_days=5)
    w = " ".join(rep["warnings"])
    assert "TẠM TÍNH lúc 14:00" in w and "Không tải được giá mới" in w and "Bỏ 1 phiên" in w and "5 ngày làm việc" in w and rep["methods"][0]["warnings"] == []
    rep, _ = report([0, 0, 0, 0], [0, 0, 0, 0.1], expect_today=True, today="2099-01-01")
    assert any("Chưa có giá phiên hôm nay" in x for x in rep["warnings"])
    ok = R.build_report({"0a": fake([0, 0, 0, 0])[0]}, fake([0, 0, 0, 0])[1], {**META, "as_of": "2026-01-09"}, P, {"n_pairs": 28, "n_bonferroni": 1, "selected_passes": True})
    assert not any("đồng liên kết" in x for x in ok["warnings"])


def test_chart_data_last_60_sessions_and_no_backtest_fields():
    d, close = fake([0] * 90, [0.1] * 90)
    rep = R.build_report({"0a": d}, close, {**META, "as_of": str(close.index[-1].date())}, P, COINT)
    assert len(rep["chart"]["dates"]) == 60 and len(rep["chart"]["series"]["0a"]) == 60
    blob = str(rep).lower()
    assert not any(k in blob for k in ("sharpe", "drawdown", "calmar", "p-value"))


def test_live_pipeline_output_feeds_recommendation():
    from src import live
    from tests.helpers import synth_small
    close, pairs, _ = synth_small()
    res = live.compute(close, pairs, "MBB-STB", "level", None)
    rep = R.build_report(res, close, {**META, "as_of": str(close.index[-1].date()), "today": str(close.index[-1].date())}, P, COINT)
    assert len(rep["methods"]) == 3 and all(r["action"] in R_ACTIONS for r in rep["methods"])
    assert rep["prices"]["y"]["price"] == pytest.approx(close["MBB"].iloc[-1])


R_ACTIONS = {"VÀO LỆNH", "ĐANG GIỮ", "ĐÓNG VỊ THẾ", "KHÔNG CÓ LỆNH"}


def test_method_headline_and_focus_meta():
    rep, _ = report([0, 1, 1, 1, 1], [0, -2.2, -1.5, -1.0, -0.5])
    r = rep["methods"][0]
    assert r["head_text"] == "ĐANG GIỮ VỊ THẾ" and r["head_tone"] == "hold" and "MUA MBB · BÁN KHỐNG STB" in r["head_sub"] and "3 phiên" in r["head_sub"]
    assert rep["meta"]["focus"] == "0a"
    rep2, _ = report([0, 0, 0, 1], [0, 0, 0, -2.3])
    assert rep2["methods"][0]["head_text"] == "VÀO LỆNH: MUA MBB · BÁN KHỐNG STB" and rep2["methods"][0]["head_tone"] == "buy"
    rep3, _ = report([0, 1, 1, 0], [0, -2.2, -1.0, 0.1])
    assert rep3["methods"][0]["head_text"] == "ĐÓNG VỊ THẾ" and rep3["methods"][0]["head_tone"] == "sell"
    rep4, _ = report([0, 0, 0, 0], [0, 0.1, 0.2, 0.3])
    assert rep4["methods"][0]["head_text"] == "KHÔNG CÓ LỆNH" and rep4["methods"][0]["head_tone"] == "flat" and rep4["methods"][0]["warnings"] == []
    d, close = fake([0, 0, 0, 0], [0, 0, 0, 0])
    f = R.build_report({"0a": d, "1": d}, close, {**META, "as_of": str(close.index[-1].date())}, P, COINT, focus="1")
    assert f["meta"]["focus"] == "1"
