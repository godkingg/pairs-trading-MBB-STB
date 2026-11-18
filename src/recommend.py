"""Từ tín hiệu của bốn phương pháp (`live.compute`) tạo ra KHUYẾN NGHỊ hôm nay cho cặp đang theo dõi.

Chỉ nói về hôm nay: mua/bán mã nào, giá, khối lượng, giá trị, tỷ trọng, lý do. Không chứa số liệu backtest.
Hàm thuần (không I/O) để kiểm thử được.

Cắt lỗ (BỔ SUNG của thẻ, KHÔNG thuộc chiến lược của chuyên đề): đóng vị thế khi z đi ngược chiều tới ∓`stop_z` (mặc định 3).
Mức giá cắt là giá đóng cửa phiên kế tiếp của từng chân làm z chạm ngưỡng, giải chính xác từ công thức z (cửa sổ gồm cả phiên đó).

Quy ước (khớp pipeline nghiên cứu):
  pos = +1 "mua spread"  : MUA Y, BÁN X  (khi z < -vào)
  pos = -1 "bán spread"  : BÁN Y, MUA X  (khi z > +vào)
  thoát khi z quay về 0.
Chân BÁN là bán khống: thị trường chưa cho phổ biến, nên chỉ áp dụng nếu người dùng đang nắm mã đó.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .live import NAMES, METHODS, events

LOT = 100                       # đơn vị giao dịch HOSE
DEFAULT_CAPITAL = 100_000_000   # vốn giả định (đồng) cho mỗi cặp; đổi bằng --capital hoặc CAPITAL_VND
CHART_DAYS = 60
DEFAULT_STOP_Z = 3.0            # ngưỡng cắt lỗ (số độ lệch chuẩn); None hoặc 0 = tắt


# ------------------------------------------------------------------ định dạng kiểu Việt Nam
def vn(x: float | None, d: int = 2, sign: bool = False) -> str:
    if x is None or not np.isfinite(x):
        return "—"
    s = f"{abs(x):,.{d}f}".replace(",", "_").replace(".", ",").replace("_", ".")
    zero = float(f"{abs(x):.{d}f}") == 0
    return ("−" if x < 0 and not zero else "+" if sign and not zero else "") + s


def vn_int(x: float) -> str:
    return f"{int(round(x)):,}".replace(",", ".")


def vn_date(iso: str) -> str:
    return f"{iso[8:10]}/{iso[5:7]}/{iso[:4]}"


# ------------------------------------------------------------------ khối lượng
def size_legs(py: float, px: float, beta: float, capital: float, lot: int = LOT) -> dict | None:
    """Chia vốn gộp theo hệ số phòng hộ: giá trị chân Y : chân X = Y : |β|·X, làm tròn xuống theo lô.
    Giá nhập vào đơn vị nghìn đồng. Trả None nếu β không dùng được."""
    if not (np.isfinite(beta) and beta > 0 and py > 0 and px > 0):
        return None
    gross = py + beta * px
    sy = int(capital * (py / gross) / (py * 1000) // lot * lot)
    sx = int(capital * (beta * px / gross) / (px * 1000) // lot * lot)
    vy, vx = sy * py * 1000, sx * px * 1000
    tot = vy + vx
    return {"shares": (sy, sx), "value": (vy, vx), "weight": (vy / tot, vx / tot) if tot > 0 else (0.0, 0.0), "total": tot}


# ------------------------------------------------------------------ cắt lỗ
def stop_spread(prev: np.ndarray, k: float, window: int) -> tuple[float, float] | None:
    """Spread của phiên kế tiếp làm z = -k và z = +k. `prev` là window-1 spread gần nhất (z của phiên kế tiếp dùng cửa sổ
    gồm prev và chính spread mới, độ lệch chuẩn ddof=1, đúng như `pnl.zscore`). Trả None nếu không giải được
    (σ = 0, hoặc k vượt mức z tối đa có thể đạt (window-1)/√window)."""
    prev = np.asarray(prev, float)
    if len(prev) != window - 1 or not np.all(np.isfinite(prev)):
        return None
    a = float(prev.mean())
    q = float(((prev - a) ** 2).sum())
    den = (window - 1) ** 3 / window ** 2 - k ** 2 * (window - 1) / window
    if q <= 1e-12 or den <= 0:
        return None
    d = k * np.sqrt(q) / np.sqrt(den)
    return a - d, a + d


def stop_prices(d: pd.DataFrame, py: float, px: float, pos: int, k: float, window: int) -> dict | None:
    """Giá cắt lỗ của hai chân cho vị thế `pos`, giả định chân còn lại giữ nguyên giá và dùng α, β của ngày kế.
    S = Y - α - β·X  =>  Y* = S + α + β·X ;  X* = (Y - α - S)/β."""
    last = len(d) - 1
    lo_hi = stop_spread(d["spread"].iloc[last - window + 2: last + 1].to_numpy(), k, window)
    b = float(d["beta_next"].iloc[last]) if "beta_next" in d else float("nan")
    a = float(d["alpha_next"].iloc[last]) if "alpha_next" in d else float(d["alpha"].iloc[last])
    if lo_hi is None or not (np.isfinite(b) and b > 0 and np.isfinite(a)):
        return None
    y_of = lambda sp: sp + a + b * px
    x_of = lambda sp: (py - a - sp) / b
    if pos > 0:     # mua Y, bán X; bất lợi khi spread giảm tới z = -k
        sp = lo_hi[0]
        return {"spread": sp, "Y": y_of(sp), "X": x_of(sp), "buy_dir": "≤", "sell_dir": "≥"}
    sp = lo_hi[1]   # bán Y, mua X; bất lợi khi spread tăng tới z = +k
    return {"spread": sp, "Y": y_of(sp), "X": x_of(sp), "buy_dir": "≤", "sell_dir": "≥"}


def stop_state(pos: np.ndarray, z: np.ndarray, k: float | None) -> tuple[str | None, int | None]:
    """Trạng thái cắt lỗ của chu kỳ vị thế hiện tại (hoặc vừa kết thúc ở phiên cuối), không cần sổ lệnh:
      'skip'       z đã vượt ngưỡng ngay phiên phát tín hiệu: không vào lệnh (kéo dài đến khi z về 0)
      'cut_today'  lần đầu vượt ngưỡng ở phiên cuối: cắt lỗ
      'cut_before' đã vượt ngưỡng ở phiên trước đó của chu kỳ: đã cắt, đứng ngoài đến khi z về 0
      None         chưa chạm. Trả thêm chỉ số phiên bắt đầu chu kỳ."""
    if not k:
        return None, None
    last = len(pos) - 1
    ref = last if pos[last] != 0 else last - 1          # chu kỳ đang giữ, hoặc chu kỳ vừa kết thúc hôm nay
    if ref < 1 or pos[ref] == 0:
        return None, None
    i0 = ref
    while i0 > 0 and pos[i0 - 1] == pos[ref]:
        i0 -= 1
    adverse = lambda i: np.isfinite(z[i]) and ((pos[i] > 0 and z[i] <= -k) or (pos[i] < 0 and z[i] >= k))
    first = next((i for i in range(i0, ref + 1) if adverse(i)), None)
    if first is None:
        return None, i0
    if first == i0:
        return "skip", i0
    return ("cut_today" if first == last else "cut_before"), i0


def _leg(sym: str, side: str, price: float, shares: int | None, value: float | None, weight: float | None, **kw) -> dict:
    return {"symbol": sym, "side": side, "price": float(price), "shares": shares, "value": value, "weight": weight,
            "short": side in ("BÁN KHỐNG", "MUA LẠI"), **kw}


FOCUS = "0a"                    # phương pháp trọng tâm (PNG và Discord chỉ hiển thị phương pháp này)

_HEAD = {"VÀO LỆNH": ("buy", "VÀO LỆNH"), "ĐANG GIỮ": ("hold", "ĐANG GIỮ VỊ THẾ"), "ĐÓNG VỊ THẾ": ("sell", "ĐÓNG VỊ THẾ"),
         "CẮT LỖ": ("sell", "CẮT LỖ: ĐÓNG TOÀN BỘ VỊ THẾ"), "ĐÃ CẮT LỖ": ("flat", "ĐÃ CẮT LỖ: ĐỨNG NGOÀI"),
         "KHÔNG VÀO LỆNH": ("flat", "KHÔNG VÀO LỆNH: Z VƯỢT NGƯỠNG CẮT LỖ"), "KHÔNG CÓ LỆNH": ("flat", "KHÔNG CÓ LỆNH")}


def method_headline(r: dict) -> dict:
    """Câu kết luận của MỘT phương pháp: hôm nay làm gì."""
    tone, text = _HEAD[r["action"]]
    legs = " · ".join(f"{g['side']} {g['symbol']}" for g in r["legs"])
    if r["action"] == "VÀO LỆNH" and legs:
        text = f"VÀO LỆNH: {legs}"
    z = vn(r["z"], 2, True)
    if r["action"] == "ĐANG GIỮ":
        since = f"từ {vn_date(r['entry_date'])[:5]} ({r['days_held']} phiên)" if r["entry_date"] else "đang mở"
        sub = f"{since} · z = {z}" + (f" · {legs}" if legs else "")
    elif r["action"] in ("ĐÓNG VỊ THẾ", "CẮT LỖ"):
        sub = f"{legs} (toàn bộ) · z = {z}"
    else:
        sub = f"z = {z}"
    return {"text": text, "sub": sub, "tone": tone}


def method_warnings(r: dict, stop_z: float | None) -> list[str]:
    """Chỉ giữ những câu ảnh hưởng trực tiếp đến việc thực hiện lệnh hôm nay. Các cảnh báo nghiên cứu (đồng liên kết,
    cắt lỗ chưa kiểm chứng, mẫu ngắn, phí giả định...) nằm ở dashboard backtest."""
    w = []
    if any(g["short"] for g in r["legs"]):
        w.append("* Chân BÁN KHỐNG / MUA LẠI chỉ áp dụng nếu bạn đang nắm mã đó; nếu không, chỉ thực hiện chân MUA.")
    if stop_z and (r["stop"] or r["action"] in ("CẮT LỖ", "ĐÃ CẮT LỖ", "KHÔNG VÀO LỆNH")):
        w.append(f"Cắt lỗ z = ∓{vn(stop_z, 0)} và giá cắt là bổ sung chưa được kiểm chứng (xem dashboard backtest).")
    return w


# ------------------------------------------------------------------ một phương pháp
def _method_row(m: str, d: pd.DataFrame, evs: list[dict], close: pd.DataFrame, sy: str, sx: str, p: dict) -> dict:
    last, E, K = len(d) - 1, p["entry_z"], p.get("stop_z")
    pos_arr, z_arr = d["pos"].to_numpy(), d["z"].to_numpy()
    cur, prev = int(pos_arr[last]), int(pos_arr[last - 1])
    z, beta = float(z_arr[last]), float(d["beta"].iloc[last])
    py, px = float(close[sy].iloc[last]), float(close[sx].iloc[last])
    row = {"key": m, "name": NAMES[m], "z": z if np.isfinite(z) else None, "beta": beta if np.isfinite(beta) else None,
           "pos": cur, "prev_pos": prev, "legs": [], "entry_date": None, "days_held": None, "note": "", "stop": None}
    zs = vn(z, 2, True)
    sz = size_legs(py, px, beta, p["capital"], p["lot"]) if cur != 0 else None
    stop_st, i0 = stop_state(pos_arr, z_arr, K)

    def open_legs(pos: int) -> list[dict]:
        buy, sell = (sy, sx) if pos > 0 else (sx, sy)
        pb, ps = (py, px) if pos > 0 else (px, py)
        if sz is None:
            return []
        ib, is_ = (0, 1) if pos > 0 else (1, 0)
        legs = [_leg(buy, "MUA", pb, sz["shares"][ib], sz["value"][ib], sz["weight"][ib]),
                _leg(sell, "BÁN KHỐNG", ps, sz["shares"][is_], sz["value"][is_], sz["weight"][is_])]
        sp = stop_prices(d, py, px, pos, K, p["z_window"]) if K else None
        if sp:
            row["stop"] = {"z": -K if pos > 0 else K, "spread": sp["spread"]}
            for lg in legs:
                lg["stop_price"] = sp["Y"] if lg["symbol"] == sy else sp["X"]
                lg["stop_dir"] = sp["buy_dir"] if lg["side"] == "MUA" else sp["sell_dir"]
                lg["stop_pct"] = lg["stop_price"] / lg["price"] - 1
        return legs

    def close_legs(pos: int) -> list[dict]:
        buy, sell = (sy, sx) if pos > 0 else (sx, sy)
        pb, ps = (py, px) if pos > 0 else (px, py)
        return [_leg(buy, "BÁN", pb, None, None, None), _leg(sell, "MUA LẠI", ps, None, None, None)]

    kk = vn(K, 0) if K else ""
    if cur != 0 and stop_st == "skip":
        row["action"] = "KHÔNG VÀO LỆNH"
        row["note"] = f"z = {zs} đã vượt ngưỡng cắt lỗ ∓{kk} ngay khi có tín hiệu: spread lệch quá xa, không vào lệnh. Đứng ngoài đến khi z về {vn(p['exit_z'], 0)}."
    elif cur != 0 and stop_st == "cut_today":
        row["action"] = "CẮT LỖ"
        row["legs"] = close_legs(cur)
        row["note"] = f"z = {zs} vượt ngưỡng cắt lỗ {'−' if cur > 0 else '+'}{kk}: đóng toàn bộ vị thế. Quy tắc cắt lỗ là bổ sung của thẻ, chưa được kiểm chứng."
    elif cur != 0 and stop_st == "cut_before":
        row["action"] = "ĐÃ CẮT LỖ"
        row["note"] = f"Đã chạm ngưỡng cắt lỗ ∓{kk} trước đó trong chu kỳ này (z hiện {zs}). Đứng ngoài đến khi z về {vn(p['exit_z'], 0)}."
    elif cur != 0 and prev == 0:
        row["action"] = "VÀO LỆNH"
        row["legs"] = open_legs(cur)
        row["note"] = (f"z = {zs} < −{vn(E, 0)}: {sy} rẻ tương đối so với {sx}" if cur > 0 else f"z = {zs} > +{vn(E, 0)}: {sy} đắt tương đối so với {sx}")
        row["note"] += f". Thoát khi z về {vn(p['exit_z'], 0)}."
    elif cur != 0:
        row["action"] = "ĐANG GIỮ"
        row["legs"] = open_legs(cur)
        started = [e for e in evs if e["type"] in ("LONG", "SHORT")]
        if started:
            ed = started[-1]["date"]
            row["entry_date"] = ed
            idx = close.index.strftime("%Y-%m-%d")
            i1 = int(np.where(idx == ed)[0][0])
            row["days_held"] = last - i1
            for lg in row["legs"]:
                p0 = float(close[lg["symbol"]].iloc[i1])
                lg["entry_price"] = p0
                chg = lg["price"] / p0 - 1
                lg["pnl"] = chg if lg["side"] == "MUA" else -chg
        row["note"] = f"Giữ vị thế (z = {zs}); thoát khi z về {vn(p['exit_z'], 0)}. Khối lượng là mục tiêu theo β hôm nay."
    elif prev != 0 and stop_st in ("cut_before", "cut_today", "skip"):
        row["action"] = "KHÔNG CÓ LỆNH"
        row["note"] = f"Chu kỳ vị thế vừa kết thúc (z về {zs}); vị thế đã được cắt lỗ hoặc không vào trước đó, nên không còn gì phải đóng."
    elif prev != 0:
        row["action"] = "ĐÓNG VỊ THẾ"
        row["legs"] = close_legs(prev)
        row["note"] = f"z đã về {zs} (qua 0): đóng toàn bộ vị thế đã mở."
    else:
        row["action"] = "KHÔNG CÓ LỆNH"
        row["note"] = f"|z| = {vn(abs(z), 2)} chưa vượt {vn(E, 0)}: chưa đủ để vào lệnh." if np.isfinite(z) else "Chưa đủ dữ liệu để tính z."
    if cur != 0 and row["action"] in ("VÀO LỆNH", "ĐANG GIỮ") and not row["legs"]:
        row["note"] += " Không tính được khối lượng (β không dương)."
    if row["stop"]:
        sg = "≤" if cur > 0 else "≥"
        row["note"] += f" Cắt lỗ nếu phiên kế tiếp có z {sg} {vn(row['stop']['z'], 0, True)} (spread {sg} {vn(row['stop']['spread'], 3)})."
    row.update({f"head_{k}": v for k, v in method_headline(row).items()})
    row["warnings"] = method_warnings(row, K)
    return row


# ------------------------------------------------------------------ toàn báo cáo
def headline(rows: list[dict], sy: str, sx: str) -> dict:
    n = len(rows)
    by = lambda a: [r for r in rows if r["action"] == a]
    new, cut, ext, hold = by("VÀO LỆNH"), by("CẮT LỖ"), by("ĐÓNG VỊ THẾ"), by("ĐANG GIỮ")
    names = lambda rs: ", ".join(r["name"] for r in rs)
    parts, subs = [], []
    if new:
        combos = sorted({" · ".join(f"{g['side']} {g['symbol']}" for g in r["legs"]) for r in new})
        parts.append(f"{len(new)}/{n} phương pháp báo LỆNH MỚI: {' / '.join(combos)}")
        subs.append(f"Lệnh mới theo {names(new)}.")
    if cut:
        parts.append(f"{len(cut)}/{n} phương pháp báo CẮT LỖ")
        subs.append(f"Cắt lỗ theo {names(cut)}.")
    if ext:
        parts.append(f"{len(ext)}/{n} phương pháp báo ĐÓNG VỊ THẾ")
        subs.append(f"Đóng vị thế theo {names(ext)}.")
    if parts:
        text, sub = "; ".join(parts), " ".join(subs)
        tone = "sell" if cut else "buy" if new else "sell"
        if len(parts) > 1:
            tone = "sell" if cut else tone
    elif hold:
        text, tone = "KHÔNG CÓ LỆNH MỚI", "hold"
        sub = f"{len(hold)}/{n} phương pháp đang giữ vị thế: {names(hold)}."
    else:
        text, tone = "KHÔNG CÓ LỆNH", "flat"
        sub = f"Cả {n} phương pháp đang đứng ngoài: spread chưa lệch đủ xa."
    return {"text": text, "sub": sub, "tone": tone, "n_new": len(new), "n_exit": len(ext) + len(cut), "n_cut": len(cut), "n_hold": len(hold), "n_methods": n}


def build_report(res: dict[str, pd.DataFrame], close: pd.DataFrame, meta: dict, params: dict, coint: dict | None = None, focus: str = FOCUS) -> dict:
    """res: kết quả `live.compute`; close: giá nghìn đồng, cùng chỉ số với res.
    params: entry_z, exit_z, z_window, fee, capital, lot, stop_z (tùy chọn). coint: giữ để tương thích, không còn tạo cảnh báo (thông tin đồng liên kết nằm ở dashboard backtest).
    focus: phương pháp trọng tâm (mặc định OLS tĩnh). Cảnh báo chung (trạng thái dữ liệu) ở report['warnings']; cảnh báo thực hiện lệnh theo phương pháp ở row['warnings']."""
    p = {"lot": LOT, "capital": DEFAULT_CAPITAL, "stop_z": DEFAULT_STOP_Z, **params}
    sy, sx = meta["sym_y"], meta["sym_x"]
    rows = [_method_row(m, res[m], events(res[m]["pos"].to_numpy(), res[m]["z"].to_numpy(), close.index), close, sy, sx, p)
            for m in METHODS if m in res]
    px = lambda s: {"symbol": s, "price": float(close[s].iloc[-1]), "prev": float(close[s].iloc[-2]),
                    "day_ret": float(close[s].iloc[-1] / close[s].iloc[-2] - 1)}
    n = min(CHART_DAYS, len(close))
    chart = {"dates": [d.strftime("%Y-%m-%d") for d in close.index[-n:]],
             "series": {r["key"]: [None if not np.isfinite(v) else round(float(v), 3) for v in res[r["key"]]["z"].iloc[-n:]] for r in rows},
             "entry_z": p["entry_z"], "stop_z": p["stop_z"] or None}
    warns = []
    if meta.get("provisional"):
        warns.append(f"Phiên hôm nay chưa đóng cửa: giá và z là TẠM TÍNH lúc {meta['provisional_time']}; lệnh có thể đổi khi chốt phiên lúc 15:00.")
    if meta.get("expect_today") and meta.get("as_of") != meta.get("today") and not meta.get("provisional"):
        warns.append(f"Chưa có giá phiên hôm nay đủ cho mọi mã (nghỉ lễ hoặc nguồn chưa cập nhật): lệnh dựa trên phiên {vn_date(meta['as_of'])}.")
    if meta.get("fetch_status", "ok") != "ok":
        warns.append(f"Không tải được giá mới, đang dùng bản lưu đến {vn_date(meta['as_of'])}.")
    if meta.get("integrity", {}).get("ok") is False:
        warns.append("Lịch sử giá tải lại khác bản đã lưu: nguồn có thể đã điều chỉnh giá quá khứ, tín hiệu có thể lệch.")
    if meta.get("dropped_partial"):
        warns.append(f"Bỏ {meta['dropped_partial']} phiên mới vì thiếu giá của một số mã.")
    if meta.get("stale_days"):
        warns.append(f"Dữ liệu cuối ngày {vn_date(meta['as_of'])}, cách hôm nay khoảng {meta['stale_days']} ngày làm việc.")
    return {"meta": {**meta, "pair": meta["pair"], "capital": p["capital"], "lot": p["lot"], "fee": p["fee"], "entry_z": p["entry_z"],
                     "exit_z": p["exit_z"], "z_window": p["z_window"], "stop_z": p["stop_z"] or None, "focus": focus},
            "prices": {"y": px(sy), "x": px(sx)}, "methods": rows, "headline": headline(rows, sy, sx), "chart": chart, "warnings": warns}
