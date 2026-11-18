"""Khuyến nghị hôm nay: tải giá mới -> tính tín hiệu 4 phương pháp -> dựng thẻ khuyến nghị -> gửi Discord.

PNG và embed chỉ nói về phương pháp trọng tâm (OLS tĩnh); file HTML đính kèm là bản tương tác, bấm tab để xem các phương pháp khác.

    python tools/live_report.py --kind open|mid|close|dash   (dash = lệnh tức thời /chi_bao) [--mode real] [--capital 100000000] [--stop-z 3] [--focus 0a] [--dry-run] [--local] [--no-fetch]

Biến môi trường:
    DISCORD_WEBHOOK_URL                                  báo cáo định kỳ (open/mid/close) gửi vào kênh qua webhook
    DISCORD_APPLICATION_ID, DISCORD_INTERACTION_TOKEN    lệnh /chi_bao (kind=dash): sửa phản hồi "đang nghĩ" của tương tác
    CAPITAL_VND                                          vốn giả định cho cặp (đồng), mặc định 100.000.000
    STOP_Z                                               ngưỡng cắt lỗ theo z (mặc định 3; 0 = tắt)
    DNSE_API_KEY, DNSE_API_SECRET                        khoá tải giá (vnstock 6); local: file .env, Actions: secret
    DISCORD_API_BASE                                     (kiểm thử) mặc định https://discord.com/api/v10
Không in webhook/token ra log. `--dry-run` chỉ dựng file trong dashboard/dist, không gửi.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import pandas as pd

from dashboard import render
from src import config as C
from src import data, live, recommend
from src.io_utils import read_json

ICT = timezone(timedelta(hours=7))
CLOSE_TIME = (15, 0)
SOURCE = "vnstock (DNSE)"
FILE_TAG = {"dash": "tuc_thoi"}  # đuôi tên file của lệnh tức thời; các loại khác dùng chính `kind`


def now_ict() -> datetime:
    return datetime.now(ICT)


# ------------------------------------------------------------------ dữ liệu
def get_close(frozen: pd.DataFrame, loader, now: datetime, fetch: bool = True) -> tuple[pd.DataFrame, dict]:
    """Ghép các phiên mới vào chuỗi giá đóng băng (chuỗi mẫu trong đã khoá, không bị ghi đè).

    Chỉ nhận phiên mới khi đủ giá của mọi mã. Trả (close, {status, integrity, dropped_partial})."""
    info = {"status": "ok", "integrity": {"ok": True, "max_rel_diff": 0.0, "n_overlap": 0, "missing": []}, "dropped_partial": 0}
    if not fetch:
        info["status"] = "cache: không tải giá mới (--no-fetch)"
        return frozen, info
    try:
        fresh = loader(list(frozen.columns), str(frozen.index[0].date()), str((now + timedelta(days=1)).date()))
        fresh = fresh[[c for c in frozen.columns if c in fresh.columns]]
        if fresh.empty or len(fresh.columns) < len(frozen.columns):
            raise ValueError(f"thiếu mã: có {list(fresh.columns)}")
    except Exception as e:  # mạng, giới hạn truy cập, đổi API...
        info["status"] = f"cache: {type(e).__name__}: {str(e)[:120]}"
        info["integrity"] = {"ok": None, "max_rel_diff": None, "n_overlap": 0, "missing": []}
        return frozen, info
    info["integrity"] = live.integrity(frozen, fresh)
    new = fresh.loc[fresh.index > frozen.index[-1]]
    good = new.dropna()
    info["dropped_partial"] = int(len(new) - len(good))
    return pd.concat([frozen, good]).rename_axis(frozen.index.name), info


def is_provisional(last: pd.Timestamp, now: datetime) -> bool:
    return last.date() == now.date() and (now.hour, now.minute) < CLOSE_TIME


def resolve_stop_z(arg: float | None, env: dict | None = None) -> float | None:
    """Ưu tiên: tham số dòng lệnh, rồi biến môi trường STOP_Z, rồi mặc định 3. 0 hoặc rỗng nghĩa là tắt cắt lỗ (trả None)."""
    env = os.environ if env is None else env
    v = arg if arg is not None else (float(env["STOP_Z"]) if str(env.get("STOP_Z", "")).strip() else recommend.DEFAULT_STOP_Z)
    return float(v) if v and v > 0 else None


def coint_summary(outd: Path, pair: str) -> dict:
    ct = pd.read_csv(outd / "coint_table.csv")
    sel = ct[ct["pair"] == pair].iloc[0]
    return {"n_pairs": int(len(ct)), "n_bonferroni": int((ct["p_bonf"] < .05).sum()), "selected_passes": bool(sel["p_bonf"] < .05)}


# ------------------------------------------------------------------ Discord
ICON = {"VÀO LỆNH": "🟢", "ĐANG GIỮ": "🔵", "ĐÓNG VỊ THẾ": "🔴", "CẮT LỖ": "🛑", "ĐÃ CẮT LỖ": "⚫", "KHÔNG VÀO LỆNH": "⚪", "KHÔNG CÓ LỆNH": "⚪"}
TONE_COLOR = {"buy": 0x26A69A, "sell": 0xEF5350, "hold": 0x58A6FF, "flat": 0x8B949E}
FIELD_MAX = 1000


def _clip(lines: list[str], limit: int = FIELD_MAX) -> str:
    out, total = [], 0
    for i, ln in enumerate(lines):
        if total + len(ln) + 1 > limit:
            out.append(f"… và {len(lines) - i} dòng nữa (xem ảnh)")
            break
        out.append(ln)
        total += len(ln) + 1
    return "\n".join(out) or "—"


def _chunks(lines: list[str], limit: int = FIELD_MAX) -> list[str]:
    """Chia các dòng thành nhiều khối ≤ limit ký tự, KHÔNG cắt bỏ dòng nào (dùng cho cảnh báo, không được mất)."""
    out, cur = [], ""
    for ln in lines:
        ln = ln if len(ln) <= limit else ln[: limit - 1] + "…"
        if cur and len(cur) + len(ln) + 1 > limit:
            out.append(cur)
            cur = ""
        cur = f"{cur}\n{ln}" if cur else ln
    return out + ([cur] if cur else [])


def _leg_line(g: dict) -> str:
    qty = "toàn bộ" if g["shares"] is None else f"{recommend.vn_int(g['shares'])} cp"
    val = "" if g["value"] is None else f" · {recommend.vn(g['value'] / 1e6, 1)} tr · {recommend.vn(g['weight'] * 100, 0)}%"
    stop = "" if g.get("stop_price") is None else f" · cắt {g['stop_dir']} {recommend.vn(g['stop_price'], 2)} ({recommend.vn(g['stop_pct'] * 100, 1, True)}%)"
    return f"`{g['side']}{'*' if g['short'] else ''} {g['symbol']}` {qty} @ {recommend.vn(g['price'], 2)}{val}{stop}"


def build_embed(rep: dict, png_name: str) -> dict:
    """Embed chỉ nói về phương pháp trọng tâm (mặc định OLS tĩnh); các phương pháp khác có trong file HTML tương tác đính kèm."""
    m = rep["meta"]
    r = next(x for x in rep["methods"] if x["key"] == m.get("focus", recommend.FOCUS))
    title = f"{m['pair']} · {r['name']} · {render.KIND_TITLE.get(m['kind'], '')} — {recommend.vn_date(m['as_of'])}"
    z = recommend.vn(r["z"], 2, True)
    fields = [{"name": f"{ICON[r['action']]} {r['action']} (z {z})", "value": _clip([_leg_line(g) for g in r["legs"]] or [r["note"]]), "inline": False}]
    if r["legs"]:
        fields.append({"name": "Lý do", "value": _clip([r["note"]]), "inline": False})
    warns = rep["warnings"] + r["warnings"]
    for i, chunk in enumerate(_chunks([f"• {w}" for w in warns])):
        fields.append({"name": "⚠ Lưu ý" if i == 0 else "⚠ Lưu ý (tiếp)", "value": chunk, "inline": False})
    color = 0xD29922 if m.get("provisional") else TONE_COLOR[r["head_tone"]]
    return {"title": title, "description": f"**{r['head_text']}**\n{r['head_sub']}", "color": color, "fields": fields,
            "image": {"url": f"attachment://{png_name}"},
            "footer": {"text": "Phương pháp khác: mở file HTML đính kèm rồi bấm chọn · Giới hạn của chiến lược: xem dashboard backtest (bản trên máy) · Công cụ nghiên cứu, không phải khuyến nghị đầu tư"}}


def _request(method: str, url: str, payload: dict, files: dict[str, tuple[bytes, str]]):
    import requests
    mp = {f"files[{i}]": (n, b, mt) for i, (n, (b, mt)) in enumerate(files.items())}
    payload = {**payload, "attachments": [{"id": i, "filename": n} for i, n in enumerate(files)]} if files else payload
    for attempt in range(4):
        r = requests.request(method, url, data={"payload_json": json.dumps(payload, ensure_ascii=False)}, files=mp or None, timeout=60)
        if r.status_code == 429:
            time.sleep(min(float(r.headers.get("Retry-After", "2")), 10) + attempt)
            continue
        if r.status_code >= 500:
            time.sleep(2 ** attempt)
            continue
        if r.status_code >= 400:
            raise RuntimeError(f"Discord trả {r.status_code}: {r.text[:200]}")
        return r
    raise RuntimeError("Discord giới hạn tốc độ hoặc lỗi máy chủ quá lâu")


def post_webhook(url: str, payload: dict, files: dict) -> None:
    _request("POST", url + ("&" if "?" in url else "?") + "wait=true", payload, files)


def patch_original(app_id: str, token: str, payload: dict, files: dict) -> None:
    base = os.environ.get("DISCORD_API_BASE", "https://discord.com/api/v10")
    _request("PATCH", f"{base}/webhooks/{app_id}/{token}/messages/@original", payload, files)


# ------------------------------------------------------------------ chạy
def run(kind: str, mode: str = "real", fetch: bool = True, dry: bool = False, out: Path | None = None, loader=None,
        now: datetime | None = None, capital: float | None = None, stop_z: float | None = None, focus: str | None = None, local: bool = False) -> dict:
    now = now or now_ict()
    out = Path(out or ROOT / "dashboard" / "dist")
    out.mkdir(parents=True, exist_ok=True)
    outd = C.out_dir(mode)
    C.check_declared(mode)
    frozen_close = data.load_close(mode)
    close, info = get_close(frozen_close, loader or (lambda s, a, b: data.load_prices(s, a, b)), now, fetch)
    screen = pd.read_csv(outd / "coint_table.csv")
    pairs = list(zip(screen["sym_y"], screen["sym_x"]))
    mp = read_json(outd / "main_pair.json")
    dp = read_json(outd / "declared_params.json")
    space = read_json(outd / "beta_space.json")["space"]
    choice = read_json(outd / "ml_beta_choice.json")
    res = live.compute(close, pairs, mp["pair"], space, choice["model"] if choice["use_ml"] else None)

    last = close.index[-1]
    gap = live.business_days_between(last, pd.Timestamp(now.date()))
    meta = {"pair": mp["pair"], "sym_y": mp["sym_y"], "sym_x": mp["sym_x"], "source": SOURCE, "as_of": str(last.date()), "today": str(now.date()),
            "generated_at": now.strftime("%d/%m/%Y %H:%M ICT"), "kind": kind, "provisional": is_provisional(last, now),
            "provisional_time": now.strftime("%H:%M"), "fetch_status": info["status"], "integrity": info["integrity"],
            "dropped_partial": info["dropped_partial"], "stale_days": gap if gap > 3 else 0,
            "expect_today": now.weekday() < 5 and now.hour >= 14}
    params = {"entry_z": dp["ENTRY_Z"], "exit_z": dp["EXIT_Z"], "z_window": dp["Z_WINDOW"], "fee": dp["FEE"],
              "capital": capital or float(os.environ.get("CAPITAL_VND") or recommend.DEFAULT_CAPITAL),
              "stop_z": resolve_stop_z(stop_z)}
    rep = recommend.build_report(res, close, meta, params, coint_summary(outd, mp["pair"]), focus=focus or recommend.FOCUS)

    if local:
        return _write_local(rep, mode)
    stem = f"khuyen_nghi_{mp['pair']}_{last.strftime('%Y%m%d')}_{FILE_TAG.get(kind, kind)}"
    html_p, png_p, static_p = out / f"{stem}.html", out / f"{stem}.png", out / f"{stem}.static.html"
    html_p.write_text(render.render_html(rep), encoding="utf-8")                                   # tương tác, có tab chọn phương pháp
    static_p.write_text(render.render_html(rep, only=rep["meta"]["focus"]), encoding="utf-8")      # tĩnh, chỉ phương pháp trọng tâm
    render.render_png(static_p, png_p)
    static_p.unlink()
    print(f"as_of={meta['as_of']} provisional={meta['provisional']} status={info['status']} headline={rep['headline']['text']!r} png={png_p.stat().st_size // 1024}KB")
    if dry:
        return rep
    payload = {"embeds": [build_embed(rep, png_p.name)]}
    files = {png_p.name: (png_p.read_bytes(), "image/png"), html_p.name: (html_p.read_bytes(), "text/html")}
    if kind == "dash":
        patch_original(os.environ["DISCORD_APPLICATION_ID"], os.environ["DISCORD_INTERACTION_TOKEN"], payload, files)
    else:
        post_webhook(os.environ["DISCORD_WEBHOOK_URL"], payload, files)
    return rep


def _write_local(rep: dict, mode: str) -> dict:
    """Dùng trên máy: ghi hai bản cạnh nhau trong dashboard/local/ (có thanh chuyển qua lại), không gửi gì, không chụp ảnh."""
    from dashboard import backtest
    d = ROOT / "dashboard" / "local"
    d.mkdir(parents=True, exist_ok=True)
    (d / "khuyen-nghi.html").write_text(render.render_html(rep, nav=True), encoding="utf-8")
    print(f"as_of={rep['meta']['as_of']} headline={rep['headline']['text']!r}\nĐã ghi {d / 'khuyen-nghi.html'}")
    try:
        print("Đã ghi", backtest.build(mode, d / "backtest.html", nav=True))
    except FileNotFoundError as ex:
        print(f"Bỏ qua trang backtest: {ex}")
    try:   # trang chi tiết từng phương pháp, từ kết quả đóng băng (không tính lại); muốn có phiên mới: python tools/backtest_report.py
        from dashboard import backtest_detail
        print("Đã ghi", backtest_detail.build_frozen(mode, d / "backtest-chi-tiet.html", nav=True))
    except FileNotFoundError as ex:
        print(f"Bỏ qua trang backtest chi tiết: {ex}")
    return rep


def _notify_failure(kind: str, err: Exception) -> None:
    """Báo lỗi ngắn gọn vào Discord (không lộ chi tiết nhạy cảm) để người dùng không chờ vô ích."""
    msg = {"content": f"⚠ Báo cáo `{kind}` thất bại: {type(err).__name__}. Xem log GitHub Actions."}
    try:
        if kind == "dash" and os.environ.get("DISCORD_INTERACTION_TOKEN"):
            patch_original(os.environ["DISCORD_APPLICATION_ID"], os.environ["DISCORD_INTERACTION_TOKEN"], msg, {})
        elif os.environ.get("DISCORD_WEBHOOK_URL"):
            post_webhook(os.environ["DISCORD_WEBHOOK_URL"], msg, {})
    except Exception:
        pass


def main(argv=None) -> int:
    data.load_env()  # nạp .env (khoá DNSE, DISCORD_WEBHOOK_URL...) khi chạy trên máy; trên Actions dùng secret có sẵn
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", choices=list(render.KIND_TITLE), required=True)
    ap.add_argument("--mode", default="real")
    ap.add_argument("--capital", type=float, default=None, help="vốn giả định (đồng)")
    ap.add_argument("--stop-z", type=float, default=None, help="ngưỡng cắt lỗ theo z (mặc định 3; 0 = tắt)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-fetch", action="store_true")
    ap.add_argument("--local", action="store_true", help="dùng trên máy: ghi khuyen-nghi.html và backtest.html (chuyển qua lại được) vào dashboard/local/, không gửi")
    ap.add_argument("--focus", choices=list(recommend.NAMES), default=None, help="phương pháp trọng tâm cho PNG và Discord (mặc định 0a = OLS tĩnh)")
    a = ap.parse_args(argv)
    try:
        run(a.kind, a.mode, fetch=not a.no_fetch, dry=a.dry_run, capital=a.capital, stop_z=a.stop_z, focus=a.focus, local=a.local)
    except Exception as e:
        print(f"LỖI: {type(e).__name__}: {e}", file=sys.stderr)
        if not a.dry_run and not a.local:
            _notify_failure(a.kind, e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
