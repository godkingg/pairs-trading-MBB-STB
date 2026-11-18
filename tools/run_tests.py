"""Runner tối giản khi chưa cài pytest: python tools/run_tests.py  (khuyên dùng `pytest -q` nếu có)."""
import importlib
import pathlib
import sys
import time
import traceback

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
bad = 0
for f in sorted(pathlib.Path(__file__).resolve().parents[1].glob("tests/test_*.py")):
    mod = importlib.import_module(f"tests.{f.stem}")
    for name in [n for n in dir(mod) if n.startswith("test_")]:
        t = time.time()
        try:
            getattr(mod, name)()
            print(f"PASS {f.stem}::{name} ({time.time() - t:.1f}s)")
        except Exception:
            bad += 1
            print(f"FAIL {f.stem}::{name}")
            traceback.print_exc()
print("FAILED" if bad else "ALL PASSED", bad)
sys.exit(1 if bad else 0)
