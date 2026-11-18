"""Tạo .ipynb (JSON thuần, không cần nbformat) và một executor tối giản (khi không có jupyter)."""
from __future__ import annotations

import ast
import base64
import contextlib
import io
import json
import os
import sys
import time
import traceback
from pathlib import Path

META = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}}


def _lines(t: str) -> list[str]:
    t = t.strip("\n")
    ls = t.split("\n")
    return [l + "\n" for l in ls[:-1]] + [ls[-1]]


def write_notebook(path: Path, cells: list[tuple[str, str]]) -> None:
    out = []
    for kind, text in cells:
        if kind == "md":
            out.append({"cell_type": "markdown", "metadata": {}, "source": _lines(text)})
        else:
            out.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": _lines(text)})
    path.write_text(json.dumps({"cells": out, "metadata": META, "nbformat": 4, "nbformat_minor": 4}, ensure_ascii=False, indent=1), encoding="utf-8")


def _mime(obj) -> dict:
    d = {"text/plain": repr(obj) if not hasattr(obj, "to_string") else obj.to_string(max_rows=40, max_cols=30)}
    if hasattr(obj, "_repr_html_"):
        try:
            d["text/html"] = obj._repr_html_()
        except Exception:
            pass
    return d


def execute(path: Path, cwd: Path, out_path: Path | None = None) -> float:
    """Chạy lần lượt các ô code trong một process Python, ghi stdout / giá trị cuối / hình vào ô."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nb = json.loads(path.read_text(encoding="utf-8"))
    os.chdir(cwd)
    ns: dict = {"__name__": "__main__"}
    cur: dict = {}

    def _display(*objs):  # giữ thứ tự print / display như trong Jupyter
        txt = cur["buf"].getvalue()
        if txt:
            cur["outs"].append({"output_type": "stream", "name": "stdout", "text": _lines(txt)})
            cur["buf"].seek(0); cur["buf"].truncate()
        for obj in objs:
            cur["outs"].append({"output_type": "display_data", "metadata": {},
                                "data": {k: _lines(v) for k, v in _mime(obj).items()}})
    ns["display"] = _display
    t0, count = time.time(), 0
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        count += 1
        src, outs = "".join(cell["source"]), []
        buf = io.StringIO()
        cur["buf"], cur["outs"] = buf, outs
        try:
            tree = ast.parse(src)
            last = None
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                last = ast.Expression(tree.body.pop().value)
            with contextlib.redirect_stdout(buf):
                exec(compile(tree, "<cell>", "exec"), ns)
                val = eval(compile(last, "<cell>", "eval"), ns) if last else None
        except Exception:
            tb = traceback.format_exc()
            print(f"--- LỖI ở ô code #{count} của {path.name}:\n{src[:600]}\n{tb}", file=sys.stderr)
            raise
        if buf.getvalue():
            outs.append({"output_type": "stream", "name": "stdout", "text": _lines(buf.getvalue())})
        for obj in ([val] if last is not None and val is not None else []):
            outs.append({"output_type": "display_data", "metadata": {}, "data": {k: _lines(v) for k, v in _mime(obj).items()}})
        for num in plt.get_fignums():
            b = io.BytesIO()
            plt.figure(num).savefig(b, format="png", bbox_inches="tight", dpi=110)
            outs.append({"output_type": "display_data", "metadata": {},
                         "data": {"image/png": base64.b64encode(b.getvalue()).decode(), "text/plain": ["<Figure>"]}})
        plt.close("all")
        cell["outputs"], cell["execution_count"] = outs, count
    (out_path or path).parent.mkdir(parents=True, exist_ok=True)
    (out_path or path).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    return time.time() - t0
