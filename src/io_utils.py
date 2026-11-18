"""Đọc/ghi bảng (parquet nếu có pyarrow, ngược lại csv.gz), json, experiment log."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd


def _has_pyarrow() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


def write_table(df: pd.DataFrame, stem: str | Path) -> Path:
    stem = Path(stem)
    if _has_pyarrow():
        path = stem.parent / f"{stem.name}.parquet"
        df.to_parquet(path, index=False)
    else:
        path = stem.parent / f"{stem.name}.csv.gz"
        df.to_csv(path, index=False)
    return path


def read_table(stem: str | Path) -> pd.DataFrame:
    stem = Path(stem)
    pq, cs = stem.parent / f"{stem.name}.parquet", stem.parent / f"{stem.name}.csv.gz"
    if pq.exists():
        return pd.read_parquet(pq)
    if cs.exists():
        df = pd.read_csv(cs)
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
        return df
    raise FileNotFoundError(f"Không thấy {pq.name} hoặc {cs.name} trong {stem.parent}")


def table_exists(stem: str | Path) -> bool:
    stem = Path(stem)
    return any((stem.parent / f"{stem.name}{s}").exists() for s in (".parquet", ".csv.gz"))


def write_json(obj: dict, path: str | Path) -> None:
    Path(path).write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

def read_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def log_experiment(out: Path, notebook: str, name: str, detail: str = "", n_tests: int = 1) -> None:
    """Mỗi phép thử/so sánh được ghi lại (kể cả kết quả xấu) để đếm số phép thử."""
    f = Path(out) / "experiment_log.csv"
    row = pd.DataFrame([{"time": datetime.now().isoformat(timespec="seconds"), "notebook": notebook,
                         "name": name, "detail": detail, "n_tests": n_tests}])
    row.to_csv(f, mode="a", header=not f.exists(), index=False)
