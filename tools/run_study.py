"""Chạy notebook 01–05 cho một hay nhiều study (mode) không cần mở Jupyter, rồi (tuỳ chọn) notebook 06.

    python tools/run_study.py real_sec real_re            # chạy 01–05 cho từng mode
    python tools/run_study.py real_sec --from 3           # chạy lại từ notebook 03
    python tools/run_study.py --cross                     # chạy notebook 06 (gộp các study đã xong 05)

Bản đã chạy được lưu ở runs/<mode>/NN_*.ipynb (không đè notebook gốc). Dùng executor tối giản trong tools/nbtools.py:
nếu muốn dùng Jupyter thật, đặt mode.txt rồi chạy từng notebook trong `notebooks/`."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nbtools import execute  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"
args = sys.argv[1:]
start = int(args[args.index("--from") + 1]) if "--from" in args else 1
cross = "--cross" in args
modes = [a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or args[i - 1] != "--from")]
for mode in modes:
    os.environ["PAIRS_MODE"] = mode
    for p in sorted(NB.glob("0[1-5]_*.ipynb")):
        if int(p.name[:2]) < start:
            continue
        print(f"[{mode}] {p.name}", flush=True)
        print(f"   xong sau {execute(p, NB, ROOT / 'runs' / mode / p.name):.1f}s", flush=True)
if cross:
    if modes:
        os.environ["PAIRS_MODE"] = modes[0]
    p = NB / "06_cross_universe.ipynb"
    print(f"[cross] {p.name}", flush=True)
    print(f"   xong sau {execute(p, NB, ROOT / 'runs' / 'cross' / p.name):.1f}s", flush=True)
