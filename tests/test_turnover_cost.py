"""test_turnover_cost.py — 换手率与成本模型（纯 assert，无 pytest）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from my_evaluate import apply_cost, daily_turnover


def _make_factors_rets():
    stocks = [f"{i:02d}.SZ" for i in range(8)]
    rows = []
    for i, s in enumerate(stocks):
        # day2 把 rank 最低的 00 抬到最高，使 G1/G2 各换掉 1/4
        rows.append({"date": "20230103", "ts_code": s, "factor": float(i)})
        rows.append({"date": "20230104", "ts_code": s, "factor": 99.0 if i == 0 else float(i)})
    factors = pd.DataFrame(rows)
    rets = pd.DataFrame(
        {"date": factors["date"], "ts_code": factors["ts_code"], "fwd_ret": 0.01}
    )
    return factors, rets


def test_daily_turnover_replaces_one_of_four():
    factors, rets = _make_factors_rets()
    t = daily_turnover(factors, rets, n_groups=2)
    assert np.isnan(t["20230103"])           # 首日无前一日可对比
    assert np.isclose(t["20230104"], 0.5)    # 两腿各换 1/4，两腿合计 0.5


def test_apply_cost_subtracts_turnover_times_rate():
    panel = pd.DataFrame({"ls": [0.01, 0.01]}, index=["20230103", "20230104"])
    # 两腿合计换手 0.5：多头腿 0.25 + 空头腿 0.25，各扣一次往返成本
    turnover = pd.Series([np.nan, 0.5], index=["20230103", "20230104"])
    out = apply_cost(panel, turnover, cost_bps=10.0)
    assert np.isnan(out.loc["20230103", "ls_net"])
    assert np.isclose(out.loc["20230104", "ls_net"], 0.01 - 0.5 * 10.0 / 1e4)
    assert (out["ls_net"].fillna(-np.inf) <= out["ls"]).all()


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("all turnover_cost tests passed")
