"""Các 'nghiên cứu' (study): mỗi mode = một universe. Chạy lại cả 5 notebook với mode khác để tái hiện pipeline
trên nhóm cổ phiếu khác; notebook 06 gộp kết quả. Mã trong các universe KHÔNG được trùng nhau (bootstrap theo mã gộp).

`mode.txt` (hoặc biến môi trường PAIRS_MODE) chọn study. Danh sách mã dưới đây là gợi ý theo ngành —
sửa tự do trước khi chạy notebook 01 (mã ít thanh khoản dễ bị loại vì có NaN)."""
from __future__ import annotations

from . import config as C

UNIVERSES: dict[str, list[str]] = {
    "real": list(C.UNIVERSE),  # ngân hàng (nghiên cứu gốc)
    "real_sec": ["SSI", "VND", "HCM", "VCI", "SHS", "MBS", "FTS", "BSI", "CTS", "VIX"],               # chứng khoán
    "real_re": ["VHM", "VIC", "VRE", "NVL", "KDH", "DXG", "DIG", "PDR", "NLG", "KBC"],               # bất động sản
    "real_mat": ["HPG", "HSG", "NKG", "SMC", "TLH", "VGC", "CTD", "HHV", "VCG", "DPR"],              # thép / vật liệu / xây dựng
    "real_energy": ["GAS", "PLX", "PVD", "PVS", "BSR", "PVT", "POW", "PC1", "REE", "NT2"],           # dầu khí / điện
    "real_cons": ["VNM", "MSN", "SAB", "MWG", "PNJ", "DGW", "FRT", "KDC", "DBC", "QNS"],             # tiêu dùng / bán lẻ
}

# Dữ liệu MẪU cho các study (chỉ để thử pipeline): beta_step = độ trôi của β thật mỗi ngày (0 = β cố định).
SYNTHETIC: dict[str, dict | None] = {
    "synthetic": None,  # bộ mẫu gốc (ngân hàng), xem data.make_synthetic
    "synth_stable": {"symbols": ["SSI", "VND", "HCM", "VCI", "SHS", "MBS", "FTS", "BSI"], "beta_step": 0.0, "seed_shift": 1},
    "synth_drift": {"symbols": ["VHM", "VIC", "VRE", "NVL", "KDH", "DXG", "DIG", "PDR"], "beta_step": 0.006, "seed_shift": 2},
}


def is_real(mode: str) -> bool:
    return mode in UNIVERSES


def universe(mode: str) -> list[str]:
    if mode in UNIVERSES:
        return UNIVERSES[mode]
    if mode == "synthetic":
        return list(C.UNIVERSE)
    if mode in SYNTHETIC and SYNTHETIC[mode]:
        return list(SYNTHETIC[mode]["symbols"])
    raise KeyError(f"Mode lạ: {mode!r}. Có: {sorted(UNIVERSES) + sorted(SYNTHETIC)}")


def check_disjoint(modes: list[str]) -> None:
    seen: dict[str, str] = {}
    for m in modes:
        for s in universe(m):
            assert s not in seen, f"Mã {s} có ở cả {seen[s]} và {m}: các universe phải rời nhau"
            seen[s] = m
