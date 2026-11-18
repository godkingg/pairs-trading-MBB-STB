"""Bảng màu + style matplotlib dùng chung (bảng màu của project cũ)."""
import matplotlib.pyplot as plt

PALETTE = ["#2b3d6f", "#5b6fa2", "#8e99ad", "#fea7e9"]
BRANCH_COLORS = {"0a": "#8e99ad", "0b": "#5b6fa2", "1": "#2b3d6f", "2": "#fea7e9", "3": "#b0457f"}
BRANCH_NAMES = {"0a": "OLS tĩnh", "0b": "OLS trượt", "1": "Kalman", "2": "ML-K", "3": "ML-β"}


def setup() -> None:
    plt.rcParams.update({"figure.figsize": (9, 4), "figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.2,
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                         "axes.prop_cycle": plt.cycler(color=PALETTE)})
