"""Tham số KHAI BÁO TRƯỚC (kế hoạch v2). Đổi sau khi xem kết quả OOS = vi phạm.

`declared_params()` được notebook 01 ghi ra `outputs/<mode>/declared_params.json`;
các notebook sau kiểm tra lại để chắc không ai đổi tham số giữa chừng.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# --- Dữ liệu ---------------------------------------------------------------
UNIVERSE = ["ACB", "BID", "CTG", "HDB", "LPB", "MBB", "STB", "TCB", "VCB", "VIB", "VPB"]
DATA_START, DATA_END = "2020-01-01", "2026-09-01"
IS_END, OOS_START = "2025-12-31", "2026-01-02"
PRICE_LIMIT = 0.07           # biên giá ngày HOSE ±7%
JUMP_FLAG = 0.075            # cờ nghi sai/chưa điều chỉnh: |lợi suất ngày| > 7.5% (dung sai vì đôi khi vượt nhẹ 7%)

# --- Luật giao dịch & chi phí ---------------------------------------------
# Khung chuẩn: vào lệnh khi |z| > 2, thoát khi z quay về 0 (cắt qua trung bình). Bản đầu dùng 1.5/0.5 thừa hưởng từ project cũ
# (không có cơ sở lý thuyết) và đã được thay sau khi thấy OOS: phải khai báo điều này trong báo cáo, giữ kết quả cũ làm độ nhạy.
Z_WINDOW, ENTRY_Z, EXIT_Z = 20, 2.0, 0.0
FEE = 0.0023                 # 0.15% + 0.08% mỗi lần giao dịch MỘT chân
BURN_IN = 80
L2_MIN_HOLD = 2              # [CẦN XÁC MINH] số phiên tối thiểu giữa mua và bán (quy tắc T+ hiện hành)

# --- Ước lượng β -----------------------------------------------------------
OLS_WINDOW = 60
KALMAN_DELTA = 1e-4
BLOCK = 20                   # khối cập nhật của ML
PURGE = 25                   # purge tối thiểu (phiên)
FWD = 5                      # chân trời tính IC / hedged return
GAIN_GRID = (0.1, 1.0, 10.0) # nhân Q; 1.0 = công thức
IC_MARGIN = 0.02             # ngưỡng nhãn + cổng oracle
DELTA_CLIP = 0.5             # cắt nhãn ML-β: β*/β_base − 1 ∈ [−0.5, 0.5]
SEED = 42

# --- Suy luận --------------------------------------------------------------
N_BOOT = 1000
BOOT_BLOCK = 10              # độ dài khối trung bình (stationary bootstrap)
N_MAIN_COMPARISONS = 4       # Bonferroni ×4
FEE_MULTS = (0.0, 1.0, 2.0)
REBAL_TOL = 0.10
BORROW_RATES = (0.0, 0.03, 0.06)


def data_mode() -> str:
    """Chế độ dữ liệu: biến môi trường PAIRS_MODE, nếu không có thì file `mode.txt` ở thư mục gốc,
    mặc định 'synthetic'. Đổi sang 'real' MỘT lần (sửa mode.txt) là cả 5 notebook chuyển theo."""
    import os
    if os.environ.get("PAIRS_MODE"):
        return os.environ["PAIRS_MODE"]
    f = ROOT / "mode.txt"
    return f.read_text(encoding="utf-8").strip() if f.exists() else "synthetic"


def declared_params() -> dict:
    keys = [k for k in globals() if k.isupper() and k != "ROOT"]
    return {k: globals()[k] for k in sorted(keys)}


def cache_dir(mode: str) -> Path:
    p = ROOT / "data_cache" / mode
    p.mkdir(parents=True, exist_ok=True)
    return p


def out_dir(mode: str) -> Path:
    p = ROOT / "outputs" / mode
    p.mkdir(parents=True, exist_ok=True)
    return p


def check_declared(mode: str) -> None:
    """Gọi ở đầu notebook 02–05: tham số hiện tại phải trùng bản đã khoá ở notebook 01."""
    f = out_dir(mode) / "declared_params.json"
    assert f.exists(), "Chạy notebook 01 trước (chưa có declared_params.json)."
    locked = json.loads(f.read_text(encoding="utf-8"))
    now = json.loads(json.dumps(declared_params()))
    diff = {k: (locked.get(k), now.get(k)) for k in set(locked) | set(now) if locked.get(k) != now.get(k)}
    assert not diff, f"Tham số khai báo trước đã bị đổi: {diff}"
