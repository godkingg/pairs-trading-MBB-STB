"""Dựng dashboard BACKTEST CHI TIẾT trên máy (dashboard/local/backtest-chi-tiet.html). KHÔNG gửi gì, không có chế độ gửi Discord.

    python tools/backtest_report.py --no-fetch                      # kết quả đóng băng của chuyên đề, vài giây
    python tools/backtest_report.py                                 # tải giá mới, nối phiên mới, chạy lại pipeline (ML-β mất khoảng 1 phút)
    python tools/backtest_report.py --focus 0b --methods 0a,0b,1    # chọn phương pháp mở sẵn / chỉ dựng một số phương pháp
    python tools/backtest_report.py --pair CTG-MBB --no-ml          # xem cặp khác; bỏ ML-β cho nhanh

Có tải giá: các phiên sau bản đóng băng thành giai đoạn "Phiên mới" (không thuộc kết quả chuyên đề); kết quả tính lại được đối chiếu với
file nhánh đóng băng trên các ngày trùng để chắc rằng dữ liệu mới không làm đổi lịch sử. Không tải được giá (mạng, khóa DNSE...) thì
tự dùng bản đóng băng và ghi rõ lý do trên trang.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dashboard import backtest_detail as BDt  # noqa: E402
from src import btdetail as BD  # noqa: E402
from src import compare as CP  # noqa: E402
from src import config as C  # noqa: E402
from src import data  # noqa: E402
from src.io_utils import read_json  # noqa: E402
from tools import live_report as LR  # noqa: E402  (chỉ dùng get_close và is_provisional: cùng cách nối giá mới với thẻ khuyến nghị)


def run(mode: str = "real", fetch: bool = True, methods: list[str] | None = None, pair: str | None = None, focus: str | None = None,
        out: Path | None = None, loader=None, now: datetime | None = None, use_ml: bool = True, progress=print) -> Path:
    now = now or LR.now_ict()
    outd = C.out_dir(mode)
    C.check_declared(mode)                       # tham số khai báo trước phải trùng bản đã khóa
    methods = [m for m in (methods or BD.METHODS) if m in BD.METHODS]
    if not use_ml:
        methods = [m for m in methods if m != "3"]
    if not methods:
        raise ValueError("Không có phương pháp hợp lệ (0a, 0b, 1, 3)")
    frozen_close = data.load_close(mode)
    frozen_last = frozen_close.index[-1]
    frozen_dfs, _ = CP.load_branches(outd)
    frozen_dfs = {m: frozen_dfs[m] for m in methods}

    def frozen_page(status: str, integrity: dict | None = None) -> Path:
        D = BDt.make_data(mode, frozen_dfs, frozen_last=None, pair=pair, methods=methods, focus=focus, fetch_status=status, integrity=integrity, now=now)
        return BDt.write(D, out)

    if not fetch:
        return frozen_page("không tải giá mới (--no-fetch): đọc kết quả đóng băng")
    progress("Tải giá mới từ DNSE...")
    close, info = LR.get_close(frozen_close, loader or (lambda s, a, b: data.load_prices(s, a, b)), now, True)
    if info["status"].startswith("cache"):
        progress(f"Không tải được giá mới ({info['status']}); dùng bản đóng băng.")
        return frozen_page(f"không tải được giá, dùng bản đóng băng ({info['status']})", info["integrity"])
    n_new = len(close) - len(frozen_close)
    if n_new <= 0:
        progress("Không có phiên mới sau bản đóng băng.")
        D = BDt.make_data(mode, frozen_dfs, frozen_last=frozen_last, pair=pair, methods=methods, focus=focus, source="fresh",
                          fetch_status=f"đã tải giá, không có phiên mới sau {frozen_last.date()}", integrity=info["integrity"], now=now)
        return BDt.write(D, out)
    screen = pd.read_csv(outd / "coint_table.csv")
    pairs = list(zip(screen["sym_y"], screen["sym_x"]))
    space = read_json(outd / "beta_space.json")["space"]
    choice = read_json(outd / "ml_beta_choice.json")
    ml_model = choice["model"] if choice["use_ml"] else None
    if "3" in methods and not ml_model:
        progress("Nghiên cứu không dùng ML-β (quay về OLS trượt): bỏ nhánh ML-β.")
        methods = [m for m in methods if m != "3"]
    progress(f"Thêm {n_new} phiên mới ({close.index[len(frozen_close)].date()} đến {close.index[-1].date()}); chạy lại {len(pairs)} cặp...")
    fresh = BD.recompute(close, pairs, space, ml_model, methods, progress)
    check = {m: BD.compare_with_frozen(fresh[m], frozen_dfs[m], frozen_last) for m in fresh}
    status = f"đã tải giá đến {close.index[-1].date()}: +{n_new} phiên mới" + (" (phiên cuối chưa đóng cửa, giá tạm tính)" if LR.is_provisional(close.index[-1], now) else "")
    D = BDt.make_data(mode, fresh, frozen_last=frozen_last, pair=pair, methods=methods, focus=focus, source="fresh", fetch_status=status,
                      integrity=info["integrity"], check=check, now=now)
    return BDt.write(D, out)


def main(argv=None) -> int:
    data.load_env()   # nạp .env (khóa DNSE) khi chạy trên máy
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="real")
    ap.add_argument("--no-fetch", action="store_true", help="không tải giá: đọc kết quả đóng băng, chạy trong vài giây")
    ap.add_argument("--methods", default=None, help="danh sách phương pháp, ví dụ 0a,0b,1,3 (mặc định cả bốn)")
    ap.add_argument("--focus", choices=BD.METHODS, default=None, help="phương pháp mở sẵn (mặc định OLS tĩnh)")
    ap.add_argument("--pair", default=None, help="cặp cần xem chi tiết (mặc định cặp chính)")
    ap.add_argument("--no-ml", action="store_true", help="bỏ ML-β khi tính lại (nhanh hơn)")
    ap.add_argument("--out", default=None, help="đường dẫn file (mặc định dashboard/local/backtest-chi-tiet.html)")
    a = ap.parse_args(argv)
    try:
        p = run(a.mode, fetch=not a.no_fetch, methods=a.methods.split(",") if a.methods else None, pair=a.pair, focus=a.focus,
                out=Path(a.out) if a.out else None, use_ml=not a.no_ml)
    except Exception as e:
        print(f"LỖI: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print("Đã ghi", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
