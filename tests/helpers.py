import numpy as np
import pandas as pd

from src import data


def toy_close(n: int = 600, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2021-01-04", periods=n)
    stb = 20 * np.exp(np.cumsum(rng.normal(0, 0.012, n)))
    u = np.zeros(n)
    for t in range(1, n):
        u[t] = 0.9 * u[t - 1] + rng.normal(0, 0.4)
    ctg = 5 + 0.5 * stb + u
    return pd.DataFrame({"CTG": ctg, "STB": stb}, index=idx)


def synth_small():
    df = data.make_synthetic()
    close = data.drop_tickers_with_nan(df)[0]
    pairs = [("CTG", "STB"), ("MBB", "STB"), ("ACB", "VPB"), ("BID", "TCB"), ("TCB", "VIB"), ("CTG", "MBB")]
    return close, pairs, data.n_in_sample(close.index)
