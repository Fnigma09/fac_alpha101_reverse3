"""test_horizon.py — 非重叠持有期回测与 net_sharpe_by_horizon（纯 assert，无 pytest）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from my_evaluate import (
    horizon_backtest,
    layer_backtest,
    layer_daily,
    make_daily_panel,
    net_sharpe_by_horizon,
    sharpe_mdd,
)


def _make_panel(n_stocks=110, n_days=60, seed=0):
    """因子与收益可预测：每只股票一个固定因子 base，close 按 base 走趋势。"""
    rng = np.random.default_rng(seed)
    stocks = [f"{i:04d}.SZ" for i in range(n_stocks)]
    dates = [f"d{t:02d}" for t in range(n_days)]
    base = rng.normal(0, 1, n_stocks)
    prices_rows, fac_rows = [], []
    for i, s in enumerate(stocks):
        for t, d in enumerate(dates):
            fac = base[i] + 0.05 * rng.normal()
            close = 10.0 + 0.1 * base[i] * t + rng.normal()
            prices_rows.append(
                {
                    "trade_date": d, "ts_code": s,
                    "open": close, "high": close, "low": close, "close": close,
                    "volume": 100.0, "amount": 1000.0, "adj_factor": 1.0,
                    "tradable": True,
                }
            )
            fac_rows.append({"date": d, "ts_code": s, "factor": fac})
    return pd.DataFrame(fac_rows), pd.DataFrame(prices_rows)


def test_horizon_backtest_matches_daily_at_h1():
    factors, prices = _make_panel()
    rets = make_daily_panel(factors, prices, horizon=1)[1]
    daily_sharpe, _ = sharpe_mdd(layer_daily(factors, rets)["ls"])
    daily_bt = layer_backtest(factors, rets)
    hb = horizon_backtest(factors, prices, horizon=1, cost_bps=0.0)
    # h=1 时非重叠引擎应退化为日频引擎，逐项一致
    assert np.isclose(hb["sharpe_gross"], daily_sharpe)
    assert np.isclose(hb["gross_ann"], daily_bt["ls_ann"])


def test_net_sharpe_by_horizon_structure_and_nonoverlap():
    factors, prices = _make_panel()
    out = net_sharpe_by_horizon(factors, prices, horizons=[1, 5, 10, 20], cost_bps=10.0)
    assert out["horizon"].tolist() == [1, 5, 10, 20]
    for c in ["n_rebal", "gross_ann", "net_ann", "sharpe_gross", "sharpe_net", "turnover_2leg"]:
        assert c in out.columns
    # 非重叠：持有期 5 日的调仓次数应远少于 1 日
    n1 = out.loc[out["horizon"] == 1, "n_rebal"].iloc[0]
    n5 = out.loc[out["horizon"] == 5, "n_rebal"].iloc[0]
    assert n5 < n1 / 3


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("all horizon tests passed")
