"""Biểu đồ SVG nhỏ cho dashboard backtest: cột nhóm, histogram, đường. Không phụ thuộc thư viện, mỗi biểu đồ là một chuỗi <svg>.

Mọi hàm nhận số đã tính sẵn; giá trị None/NaN bị bỏ qua, không vẽ ra điểm giả. Màu lấy từ `render.C`.
"""
from __future__ import annotations

import html
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from dashboard.render import C  # noqa: E402
from src.recommend import vn  # noqa: E402

e = html.escape
FONT = 'font-family="inherit"'


def _ok(v) -> bool:
    return v is not None and isinstance(v, (int, float, np.floating)) and math.isfinite(v)


def nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    """Các mốc trục 'tròn' phủ [lo, hi]: chọn bước nhỏ nhất (1, 2, 2,5, 5 × 10^k) cho tối đa n+2 mốc, để không kéo trục ra quá xa."""
    if hi - lo < 1e-9:
        hi, lo = hi + 1, lo - 1
    mag0 = 10 ** math.floor(math.log10((hi - lo) / max(n, 1)))
    for k in (0, 1, 2, 3):
        for m in (1, 2, 2.5, 5):
            step = m * mag0 * 10 ** k
            t0, t1 = math.floor(lo / step), math.ceil(hi / step)
            if t1 - t0 <= n + 1:
                return [round(i * step, 10) for i in range(t0, t1 + 1)]
    return [lo, hi]


def tick_fmt(ticks: list[float]):
    """Số chữ số thập phân vừa đủ để mọi mốc phân biệt được (0,25 không bị làm tròn thành 0,2)."""
    d = 0
    while d < 4 and any(abs(round(t, d) - t) > 1e-9 for t in ticks):
        d += 1
    return lambda v: "0" if abs(v) < 1e-9 else vn(v, d, True)


class _Plot:
    def __init__(self, width: int, height: int, lo: float, hi: float, left=54, right=20, top=16, bottom=34, aria=""):
        self.w, self.h, self.l, self.r, self.t, self.b = width, height, left, right, top, bottom
        ticks = nice_ticks(lo, hi)
        self.lo, self.hi, self.ticks = ticks[0], ticks[-1], ticks
        self.parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="{e(aria)}">']

    def y(self, v: float) -> float:
        return self.t + (self.h - self.t - self.b) * (1 - (v - self.lo) / (self.hi - self.lo))

    def grid(self, fmt=None) -> None:
        fmt = fmt or tick_fmt(self.ticks)
        for v in self.ticks:
            zero = abs(v) < 1e-9
            self.parts.append(f'<line x1="{self.l}" x2="{self.w - self.r}" y1="{self.y(v):.1f}" y2="{self.y(v):.1f}" stroke="{C["muted"] if zero else C["border"]}" stroke-width="{1.4 if zero else 1}"/>')
            self.parts.append(f'<text x="{self.l - 8}" y="{self.y(v) + 5:.1f}" fill="{C["muted"]}" font-size="13" text-anchor="end" {FONT}>{fmt(v)}</text>')

    def add(self, s: str) -> None:
        self.parts.append(s)

    def done(self) -> str:
        return "".join(self.parts) + "</svg>"


def bars(groups: list[str], series: list[dict], *, band: tuple[float, float] | None = None, fmt=lambda v: vn(v, 2, True),
         width: int = 940, height: int = 260, aria: str = "", axis_fmt=None) -> str:
    """Cột nhóm. series: [{label, color, values (cùng độ dài groups, có thể None)}]. band: dải xám (lo, hi), ví dụ ±1 sai số chuẩn.
    Giá trị ghi ngay trên cột nên đọc được mà không cần tooltip."""
    vals = [v for s in series for v in s["values"] if _ok(v)] + ([band[0], band[1]] if band else [])
    lo, hi = (min(vals + [0]), max(vals + [0])) if vals else (-1, 1)
    pad = (hi - lo) * 0.12 or 0.5
    p = _Plot(width, height, lo - pad, hi + pad, aria=aria)
    p.grid(axis_fmt)
    if band:
        p.add(f'<rect x="{p.l}" y="{p.y(band[1]):.1f}" width="{width - p.l - p.r}" height="{p.y(band[0]) - p.y(band[1]):.1f}" fill="{C["muted"]}" opacity=".16"/>')
    gw = (width - p.l - p.r) / max(len(groups), 1)
    bw = gw * 0.72 / max(len(series), 1)
    for gi, g in enumerate(groups):
        x0 = p.l + gi * gw + gw * 0.14
        for si, s in enumerate(series):
            v = s["values"][gi]
            if not _ok(v):
                continue
            x = x0 + si * bw
            y1, y0 = p.y(max(v, 0)), p.y(min(v, 0))
            p.add(f'<rect x="{x:.1f}" y="{y1:.1f}" width="{bw - 2:.1f}" height="{max(y0 - y1, 1):.1f}" fill="{s["color"]}" rx="2"/>')
            ty = y1 - 6 if v >= 0 else y0 + 16
            p.add(f'<text x="{x + (bw - 2) / 2:.1f}" y="{ty:.1f}" fill="{C["text"]}" font-size="{13 if len(series) < 3 else 11.5}" font-weight="700" text-anchor="middle" {FONT}>{fmt(v)}</text>')
        p.add(f'<text x="{p.l + gi * gw + gw / 2:.1f}" y="{height - 10}" fill="{C["muted"]}" font-size="14" text-anchor="middle" {FONT}>{e(g)}</text>')
    return p.done()


def hist(values, marker: float, *, marker_label: str, bins: int = 24, width: int = 940, height: int = 230, aria: str = "") -> str:
    """Histogram của `values`; đường dọc tại `marker` (ví dụ Sharpe mẫu ngoài)."""
    v = np.asarray([x for x in values if _ok(x)], float)
    if not len(v):
        return ""
    lo, hi = float(min(v.min(), marker)), float(max(v.max(), marker))
    counts, edges = np.histogram(v, bins=bins, range=(lo - 1e-9, hi + 1e-9))
    L, R, T, B = 54, 20, 16, 38
    X = lambda x: L + (width - L - R) * (x - edges[0]) / (edges[-1] - edges[0])
    ymax = max(counts.max(), 1)
    Y = lambda c: T + (height - T - B) * (1 - c / ymax)
    s = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="{e(aria)}">']
    for c, a, b in zip(counts, edges[:-1], edges[1:]):
        if c:
            s.append(f'<rect x="{X(a) + 1:.1f}" y="{Y(c):.1f}" width="{max(X(b) - X(a) - 2, 1):.1f}" height="{Y(0) - Y(c):.1f}" fill="{C["muted"]}" opacity=".75" rx="2"/>')
    for t in nice_ticks(edges[0], edges[-1], 7):
        if edges[0] - 1e-9 <= t <= edges[-1] + 1e-9:
            s.append(f'<text x="{X(t):.1f}" y="{height - 12}" fill="{C["muted"]}" font-size="13" text-anchor="middle" {FONT}>{vn(t, 1) if abs(t) > 1e-9 else "0"}</text>')
            if abs(t) < 1e-9:
                s.append(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{T}" y2="{Y(0):.1f}" stroke="{C["border"]}" stroke-dasharray="3 3"/>')
    s.append(f'<line x1="{L}" x2="{width - R}" y1="{Y(0):.1f}" y2="{Y(0):.1f}" stroke="{C["muted"]}"/>')
    mx = X(marker)
    anchor, dx = ("end", -8) if mx > width * 0.7 else ("start", 8)
    s.append(f'<line x1="{mx:.1f}" x2="{mx:.1f}" y1="{T}" y2="{Y(0):.1f}" stroke="{C["blue"]}" stroke-width="3"/>')
    s.append(f'<text x="{mx + dx:.1f}" y="{T + 14}" fill="{C["blue"]}" font-size="14" font-weight="800" text-anchor="{anchor}" {FONT}>{e(marker_label)}</text>')
    return "".join(s) + "</svg>"


def lines(dates: list[str], series: list[dict], *, width: int = 940, height: int = 260, aria: str = "", fmt=lambda v: vn(v, 1, True) + "%",
          markers: list[tuple[str, str]] | None = None) -> str:
    """Đường theo thời gian. series: [{label, color, values, dash(optional)}]. Nhãn giá trị cuối ở mép phải.
    markers: [(ngày ISO, nhãn)] vẽ vạch đứng nét đứt (ví dụ ranh giới trong mẫu / ngoài mẫu / phiên mới); ngày không có trong `dates` thì bỏ qua."""
    vals = [v for s in series for v in s["values"] if _ok(v)]
    if not vals:
        return ""
    lo, hi = min(vals + [0]), max(vals + [0])
    pad = (hi - lo) * 0.1 or 0.5
    p = _Plot(width, height, lo - pad, hi + pad, right=74, aria=aria)
    p.grid()
    n = len(dates)
    X = lambda i: p.l + (width - p.l - p.r) * (i / max(n - 1, 1))
    for k, (md, lab) in enumerate(markers or []):
        if md in dates:
            mx = X(dates.index(md))
            p.add(f'<line x1="{mx:.1f}" x2="{mx:.1f}" y1="{p.t}" y2="{height - p.b}" stroke="{C["muted"]}" stroke-width="1.4" stroke-dasharray="5 4"/>'
                  f'<text x="{mx + 6:.1f}" y="{p.t + 13 + 15 * (k % 2)}" fill="{C["muted"]}" font-size="12.5" {FONT}>{e(lab)}</text>')
    ends = []
    for s in series:
        pts = [(X(i), p.y(v)) for i, v in enumerate(s["values"]) if _ok(v)]
        if len(pts) > 1:
            d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
            p.add(f'<path d="{d}" fill="none" stroke="{s["color"]}" stroke-width="2.6" stroke-linejoin="round"' + (f' stroke-dasharray="{s["dash"]}"' if s.get("dash") else "") + "/>")
            ends.append([pts[-1][0], pts[-1][1], s["color"], s["values"][max(i for i, v in enumerate(s["values"]) if _ok(v))]])
    ends.sort(key=lambda t: t[1])
    for i in range(1, len(ends)):
        ends[i][1] = max(ends[i][1], ends[i - 1][1] + 17)
    for x, y, col, v in ends:
        p.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{col}"/><text x="{x + 9:.1f}" y="{y + 5:.1f}" fill="{col}" font-size="14" font-weight="700" {FONT}>{fmt(v)}</text>')
    d0, d1 = dates[0], dates[-1]
    p.add(f'<text x="{p.l}" y="{height - 8}" fill="{C["muted"]}" font-size="13" {FONT}>{d0[8:10]}/{d0[5:7]}/{d0[:4]}</text>'
          f'<text x="{width - p.r}" y="{height - 8}" fill="{C["muted"]}" font-size="13" text-anchor="end" {FONT}>{d1[8:10]}/{d1[5:7]}/{d1[:4]}</text>')
    return p.done()
