"""Tải / tạo dữ liệu giá đóng cửa, kiểm tra chất lượng, lọc độ phủ."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .io_utils import read_table, write_table


# ---------------------------------------------------------------- tải dữ liệu
def normalize_index(df: pd.DataFrame) -> pd.DataFrame:
    """Về ngày (bỏ giờ 07:00 của vnstock), bỏ trùng, sắp xếp.
    Bắt buộc: nếu không, '2025-12-31 07:00' > '2025-12-31' và ngày cuối IS rơi vào OOS."""
    idx = pd.to_datetime(df.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    out = df.copy()
    out.index = idx.normalize()
    out.index.name = "date"
    return out[~out.index.duplicated(keep="last")].sort_index()


ENV_KEYS = ("DNSE_API_KEY", "DNSE_API_SECRET")


def load_env(path: str | Path | None = None) -> None:
    """Nạp khoá API từ file `.env` ở thư mục gốc repo vào os.environ (không ghi đè biến đã có sẵn,
    ví dụ secret của GitHub Actions). Không cần thêm thư viện: chỉ đọc các dòng KEY=VALUE."""
    p = Path(path) if path else Path(__file__).resolve().parents[1] / ".env"
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and v:
            os.environ.setdefault(k, v)


def _check_keys() -> None:
    load_env()
    missing = [k for k in ENV_KEYS if not os.environ.get(k)]
    if missing:
        raise RuntimeError(f"Thiếu {', '.join(missing)}: điền vào file .env (xem .env.example) "
                           "hoặc đặt biến môi trường / GitHub secret cùng tên.")


def load_prices(symbols=C.UNIVERSE, start=C.DATA_START, end=C.DATA_END,
                retries: int = 3, pause_s: float = 0.3) -> pd.DataFrame:
    """Giá đóng cửa ngày (nghìn đồng) qua vnstock >= 6 (API mới): `Market("dnse").equity(mã).ohlcv(start, end, "1d")`.
    Cần mạng, `pip install vnstock vnstock-oapi` (xem requirements.txt) và khoá DNSE_API_KEY / DNSE_API_SECRET
    (file `.env`). Mỗi mã thử lại tối đa `retries` lần (chờ tăng dần); lỗi hẳn thì dừng, không bỏ qua mã nào lặng lẽ.
    Giá có thể đã điều chỉnh cổ tức/chia tách: phải xem `quality_checks`."""
    import time

    _check_keys()
    import sys
    from importlib import metadata

    try:
        ver = metadata.version("vnstock")
    except metadata.PackageNotFoundError:
        ver = "chưa cài"
    pyexe = sys.executable
    fix = (f'"{pyexe}" -m pip install -U --extra-index-url https://vnstocks.com/api/packages '
           '"vnstock>=6.0.0,<7" "vnstock-oapi>=0.1.1,<1"')
    if ver == "chưa cài" or int(ver.split(".")[0]) < 6:
        raise RuntimeError(f"Kernel đang dùng vnstock {ver} (cần >= 6). Cài vào ĐÚNG môi trường này rồi khởi động lại kernel:\n{fix}")
    from vnstock import Market  # import muộn: sandbox/CI không cần vnstock

    try:
        mkt = Market("dnse")
    except TypeError as e:  # bản vnstock cũ có Market() không nhận tham số
        raise RuntimeError(f"vnstock {ver} tại {sys.modules['vnstock'].__file__} không phải API mới ({e}). Cài lại:\n{fix}") from e
    cols = {}
    for i, s in enumerate(symbols, 1):
        print(f"[{i}/{len(symbols)}] {s}")
        for attempt in range(1, retries + 1):
            try:
                h = mkt.equity(s).ohlcv(str(start), str(end), "1d")
                if h is None or len(h) == 0:
                    raise ValueError(f"{s}: không có dữ liệu")
                h = h.set_index("time") if "time" in h.columns else h
                cols[s] = h["close"]
                break
            except Exception as e:  # mạng, giới hạn truy cập, khoá sai...
                if attempt == retries:
                    raise RuntimeError(f"Tải {s} thất bại sau {retries} lần: {e}") from e
                time.sleep(2 * attempt)
        time.sleep(pause_s)
    return normalize_index(pd.DataFrame(cols))


load_vnstock = load_prices  # tên cũ, giữ để notebook/tools/test cũ vẫn chạy


def make_synthetic(seed: int = C.SEED) -> pd.DataFrame:
    """DỮ LIỆU MẪU (không phải thị trường thật) để chạy thử toàn bộ pipeline.
    - CTG, MBB đồng liên kết với STB (β chậm đổi); ACB đồng liên kết với VPB.
    - LPB thiếu 30% đầu mẫu; HDB và VCB có lỗ hổng NaN nội bộ -> cả ba bị loại bởi quy tắc "mã có NaN".
    - Các mã còn lại: bước ngẫu nhiên chung yếu tố thị trường (không đồng liên kết).
    - Lỗ hổng NaN được khoét SAU khi sinh mọi chuỗi giá (không đổi giá của các chuỗi)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(C.DATA_START, C.DATA_END)
    dates = dates[(rng.random(len(dates)) > 0.035) & ~((dates.month == 1) & (dates.day == 1))]  # ~ngày lễ
    n = len(dates)
    mkt = rng.normal(0, 0.010, n)
    p0 = dict(ACB=20, BID=35, CTG=25, HDB=18, LPB=12, MBB=15, STB=22, TCB=25, VCB=70, VIB=16, VPB=18)
    px = {}
    for s in C.UNIVERSE:
        r = np.clip(0.8 * mkt + rng.normal(0, 0.014, n) + 0.0002, -0.069, 0.069)
        px[s] = p0[s] * np.exp(np.cumsum(r))

    def ou(phi: float, sd: float) -> np.ndarray:
        u = np.zeros(n)
        for t in range(1, n):
            u[t] = phi * u[t - 1] + rng.normal(0, sd)
        return u

    def drifting_beta(b0: float, step: float) -> np.ndarray:
        return np.clip(b0 + np.cumsum(rng.normal(0, step, n)), 0.15, None)

    px["CTG"] = 6 + drifting_beta(0.50, 0.0010) * px["STB"] + ou(0.94, 0.15)
    px["MBB"] = 3 + drifting_beta(0.33, 0.0006) * px["STB"] + ou(0.95, 0.12)
    px["ACB"] = 2 + drifting_beta(0.85, 0.0010) * px["VPB"] + ou(0.93, 0.15)
    df = pd.DataFrame({k: np.round(np.clip(v, 1.0, None), 2) for k, v in px.items()}, index=dates)
    df.index.name = "date"
    df.loc[df.index[rng.choice(np.arange(200, n - 50), 3, replace=False)], "VCB"] = np.nan   # 3 ngày lẻ
    j = int(rng.integers(400, n - 100))
    df.loc[df.index[j:j + 5], "HDB"] = np.nan                                                 # 5 phiên liền
    df.loc[df.index[: int(0.30 * n)], "LPB"] = np.nan                                         # thiếu đầu mẫu
    return df



# ------------------------------------------------------------- kiểm tra / lọc
def make_synthetic_study(symbols: list[str], beta_step: float, seed: int) -> pd.DataFrame:
    """DỮ LIỆU MẪU cho một universe bất kỳ: các mã ghép đôi liên tiếp (0-1, 2-3, 4-5) đồng liên kết với β thật
    trôi theo bước ngẫu nhiên `beta_step`/ngày (0 = β cố định); các mã còn lại là bước ngẫu nhiên. Không có NaN."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(C.DATA_START, C.DATA_END)
    dates = dates[(rng.random(len(dates)) > 0.035) & ~((dates.month == 1) & (dates.day == 1))]
    n = len(dates)
    mkt = rng.normal(0, 0.010, n)
    px = {s: rng.uniform(12, 60) * np.exp(np.cumsum(np.clip(0.8 * mkt + rng.normal(0, 0.014, n) + 0.0002, -0.069, 0.069)))
          for s in symbols}
    for i in range(0, min(6, len(symbols) - 1), 2):
        u = np.zeros(n)
        for t in range(1, n):
            u[t] = 0.94 * u[t - 1] + rng.normal(0, 0.15)
        beta = np.clip(0.5 + np.cumsum(rng.normal(0, beta_step, n)), 0.15, None) if beta_step else np.full(n, 0.5)
        px[symbols[i + 1]] = 4 + beta * px[symbols[i]] + u
    df = pd.DataFrame({k: np.round(np.clip(v, 1.0, None), 2) for k, v in px.items()}, index=dates)
    df.index.name = "date"
    return df


def make_synthetic_for(mode: str) -> pd.DataFrame:
    from . import studies

    if mode == "synthetic":
        return make_synthetic()
    p = studies.SYNTHETIC[mode]
    return make_synthetic_study(p["symbols"], p["beta_step"], C.SEED + 100 * p["seed_shift"])


def drop_tickers_with_nan(df: pd.DataFrame):
    """Loại MỌI mã có ít nhất một ô NaN trên lịch chung (lịch = hợp ngày giao dịch của các mã).
    Không bù, không lấp: mã nào thiếu dữ liệu dù chỉ một phiên đều bị bỏ."""
    tbl = pd.DataFrame({"n_obs": df.notna().sum(), "n_nan": df.isna().sum(),
                        "first_valid": df.apply(lambda c: c.first_valid_index())})
    tbl["keep"] = tbl["n_nan"] == 0
    return df.loc[:, tbl.index[tbl["keep"]]], tbl


def nan_report(df: pd.DataFrame) -> pd.DataFrame:
    """NaN theo mã: đầu chuỗi (chưa niêm yết/chưa có dữ liệu), NỘI BỘ (lỗ hổng giữa chuỗi — nguy hiểm nhất),
    cuối chuỗi; chuỗi NaN liền dài nhất bên trong; inf; giá ≤ 0."""
    rows = []
    for s in df.columns:
        v = df[s]
        first, last = v.first_valid_index(), v.last_valid_index()
        if first is None:
            rows.append({"symbol": s, "n_nan": len(v), "pct_nan": 1.0, "n_leading": len(v), "n_internal": 0,
                         "longest_internal_run": 0, "n_trailing": 0, "first_valid": None, "last_valid": None,
                         "n_inf": 0, "n_nonpositive": 0})
            continue
        inner = v.loc[first:last].isna()
        run = int(inner.groupby((inner != inner.shift()).cumsum()).sum().max()) if inner.any() else 0
        rows.append({"symbol": s, "n_nan": int(v.isna().sum()), "pct_nan": float(v.isna().mean()),
                     "n_leading": int(df.index.get_loc(first)), "n_internal": int(inner.sum()),
                     "longest_internal_run": run, "n_trailing": int(len(v) - 1 - df.index.get_loc(last)),
                     "first_valid": first.date(), "last_valid": last.date(),
                     "n_inf": int(np.isinf(v.to_numpy(float)).sum()), "n_nonpositive": int((v <= 0).sum())})
    return pd.DataFrame(rows).set_index("symbol")


def jump_table(df: pd.DataFrame, ceiling: float = C.PRICE_LIMIT, limit: float = C.JUMP_FLAG) -> pd.DataFrame:
    """Mọi ngày có |lợi suất| > `ceiling` (7%, trần/sàn HOSE), tính giữa hai quan sát hợp lệ liên tiếp.
    - `over_limit`: |r| > `limit` (7.5%) → nghi lỗi dữ liệu / chưa điều chỉnh chia tách, cần xem tay.
    - `gap_sessions`: số phiên NaN nằm giữa hai quan sát (> 0: lợi suất nhiều phiên, vượt 7% có thể hợp lệ)."""
    pos = pd.Series(np.arange(len(df)), index=df.index)
    rows = []
    for s in df.columns:
        v = df[s].dropna()
        if len(v) < 2:
            continue
        ret = v.pct_change().dropna()
        gap = (pos[v.index].diff() - 1).reindex(ret.index)
        for d in ret.index[ret.abs() > ceiling]:
            rows.append({"symbol": s, "date": d.date(), "ret": float(ret[d]), "gap_sessions": int(gap[d]),
                         "over_limit": bool(abs(ret[d]) > limit)})
    cols = ["symbol", "date", "ret", "gap_sessions", "over_limit"]
    return pd.DataFrame(rows, columns=cols).astype({"over_limit": bool})



def quality_checks(df: pd.DataFrame, jump: float = C.JUMP_FLAG) -> pd.DataFrame:
    """Tóm tắt theo mã: số ngày vượt trần 7%, số ngày > 7.5%, giá ≤ 0, ngày lặp."""
    jt = jump_table(df, limit=jump)
    ret = df.pct_change(fill_method=None).abs()
    rows = []
    for s in df.columns:
        j = jt[jt["symbol"] == s]
        rows.append({"symbol": s, "n_over_7pct": len(j), "n_jumps": int(j["over_limit"].sum()),
                     "max_abs_ret": float(ret[s].max()), "jump_dates": list(j.loc[j["over_limit"], "date"].astype(str)[:5]),
                     "n_nonpositive": int((df[s] <= 0).sum()), "dup_dates": int(df.index.duplicated().sum())})
    return pd.DataFrame(rows).set_index("symbol")



# ----------------------------------------------------------------- cache I/O
def save_close(df: pd.DataFrame, mode: str, name: str = "close") -> None:
    write_table(df.reset_index(), C.cache_dir(mode) / name)


def load_close(mode: str, name: str = "close") -> pd.DataFrame:
    return read_table(C.cache_dir(mode) / name).set_index("date").sort_index()


def n_in_sample(index: pd.DatetimeIndex) -> int:
    """Số hàng thuộc IS (≤ IS_END) trên lịch chung."""
    return int((index <= pd.Timestamp(C.IS_END)).sum())


def pair_frame(close: pd.DataFrame, sym_y: str, sym_x: str) -> pd.DataFrame:
    """Giữ nguyên lịch chung (NaN trước ngày niêm yết) để mọi nhánh cùng chỉ số hàng/khối."""
    return close[[sym_y, sym_x]].rename(columns={sym_y: "y", sym_x: "x"})


def first_valid_row(y: pd.Series, x: pd.Series) -> int:
    ok = (y.notna() & x.notna()).to_numpy()
    return int(np.argmax(ok)) if ok.any() else len(ok)
