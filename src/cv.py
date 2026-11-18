"""Khối thời gian dùng chung cho ML: lưới khối toàn cục, purged CV, quy tắc tập huấn luyện walk-forward."""
from __future__ import annotations

import math

import numpy as np

from . import config as C

PURGE_BLOCKS = math.ceil(C.PURGE / C.BLOCK)  # 2 khối = 40 phiên ≥ 25


def block_grid(n: int, block: int = C.BLOCK) -> list[tuple[int, int]]:
    """Lưới khối trên chỉ số hàng TOÀN CỤC của lịch chung: [(s, e)), khối cuối có thể ngắn."""
    return [(s, min(s + block, n)) for s in range(0, n, block)]


def train_blocks_for(b: int, purge_blocks: int = PURGE_BLOCKS) -> range:
    """Walk-forward: dự đoán khối b chỉ được huấn luyện trên khối ≤ b−1−purge_blocks.
    Nhãn khối b' dùng dữ liệu tới hết b' cộng FWD phiên; khoảng cách ≥ 40 phiên > 25."""
    return range(0, max(0, b - purge_blocks))


def purged_block_folds(block_ids, n_splits: int = 5, purge_blocks: int = PURGE_BLOCKS):
    """Purged K-fold theo khối liên tiếp: bỏ `purge_blocks` khối sát hai phía của fold kiểm tra."""
    ids = np.array(sorted(block_ids))
    for test in np.array_split(ids, n_splits):
        lo, hi = test.min(), test.max()
        train = ids[(ids < lo - purge_blocks) | (ids > hi + purge_blocks)]
        yield train, test
