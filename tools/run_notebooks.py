"""Chạy tuần tự các notebook bằng executor tối giản (khi không có jupyter). Trên máy có jupyter: `jupyter nbconvert --execute`."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nbtools import execute  # noqa: E402

NB = Path(__file__).resolve().parents[1] / "notebooks"
names = sys.argv[1:] or sorted(p.stem for p in NB.glob("0*.ipynb"))
for n in names:
    print(f"== {n}", flush=True)
    print(f"   xong sau {execute(NB / (n + '.ipynb'), NB):.1f}s", flush=True)
