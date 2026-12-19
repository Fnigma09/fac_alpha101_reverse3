"""test_ic_stats.py — IC t 值(NW)/衰减/分年（纯 assert，无 pytest）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from my_evaluate import calc_ic, ic_by_year, ic_decay, ic_tstat, make_daily_panel


def test_ic_tstat_significant_for_positive_mean():
    rng = np.random.default_rng(1)
    x = 0.1 + rng.normal(0, 0.01, 500)
    ic = pd.Series(x, index=[f"d{i}" for i in range(500)])
    assert ic_tstat(ic) > 10.0


def test_ic_tstat_matches_naive_on_white_noise():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 1000)
    ic = pd.Series(x, index=[f"d{i}" for i in range(1000)])
    naive = x.mean() / (x.std() / np.sqrt(len(x)))
    nw = ic_tstat(ic)
    # 白噪声无自相关时，NW 与朴素 t 值几乎一致
    assert abs(nw - naive) < 0.05


def test_ic_by_year_two_rows():
    ic = pd.Series(
        [0.01, 0.02, 0.03, 0.04],
        index=["20221201", "20221202", "20230101", "20230102"],
    )
    out = ic_by_year(ic)
    assert sorted(out["year"].tolist()) == [2022, 2023]
    assert list(out.columns) == ["year", "n_days", "ic_mean", "icir", "ic_t"]


def _make_panel(n_stocks=25, n_days=40):
    stocks = [f"{i:04d}.SZ" for i in range(n_stocks)]
    r = np.linspace(0.001, 0.025, n_stocks)  # 每只股票固定日收益
    dates = [f"d{t:02d}" for t in range(n_days)]
    prices_rows, factor_rows = [], []
    for i, s in enumerate(stocks):
        ri = r[i]
        for t in range(n_days):
            close = (1.0 + ri) ** t
            prices_rows.append(
                {
                    "trade_date": dates[t], "ts_code": s,
                    "open": close, "high": close, "low": close, "close": close,
                    "volume": 100.0, "amount": 1000.0, "adj_factor": 1.0,
                    "tradable": True,
                }
            )
            factor_rows.append({"date": dates[t], "ts_code": s, "factor": ri})
    return pd.DataFrame(factor_rows), pd.DataFrame(prices_rows)


def test_ic_decay_horizon1_matches_calc_ic():
    factors, prices = _make_panel()
    decay = ic_decay(factors, prices, horizons=[1, 5, 10, 20])
    assert decay["horizon"].tolist() == [1, 5, 10, 20]
    ref = calc_ic(*make_daily_panel(factors, prices, horizon=1))
    h1 = decay.loc[decay["horizon"] == 1, "ic_mean"].iloc[0]
    assert np.isclose(h1, ref["ic_mean"])
    # 因子就是未来收益本身 → 各持有期 IC 都接近 1
    assert np.allclose(decay["ic_mean"].to_numpy(), 1.0, atol=1e-6)


def test_forward_return_uses_calendar_not_tradable_gap():
    prices = pd.DataFrame(
        {
            "trade_date": ["d00", "d01", "d02", "d03", "d04"],
            "ts_code": ["S.SZ"] * 5,
            "open": [1, 2, 3, 4, 5], "high": [1, 2, 3, 4, 5],
            "low": [1, 2, 3, 4, 5], "close": [1, 2, 3, 4, 5],
            "volume": [100] * 5, "amount": [1000] * 5, "adj_factor": [1] * 5,
            "tradable": [True, True, False, True, True],
        }
    )
    factors = pd.DataFrame(
        {"date": ["d00", "d01", "d03", "d04"], "ts_code": ["S.SZ"] * 4, "factor": [0, 1, 2, 3]}
    )
    fac, rets = make_daily_panel(factors, prices, horizon=1)
    d01 = rets[rets["date"] == "d01"]
    assert len(d01) == 1
    # d01 的 1 日收益 = close[d02]/close[d01] - 1 = 3/2 - 1 = 0.5，
    # 而不是跳过不可交易的 d02 直接到 d03 的 4/2-1=1.0
    assert np.isclose(d01["fwd_ret"].iloc[0], 0.5)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("all ic_stats tests passed")
