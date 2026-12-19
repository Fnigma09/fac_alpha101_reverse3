"""test_hfq.py — hfq_prices 后复权正确性（纯 assert，无 pytest）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from my_data_prep import hfq_prices


def _make_df():
    # 2:1 拆股：day1 收盘 10，day2 除权后收盘 5，adj_factor 从 1 变 2
    return pd.DataFrame(
        {
            "ts_code": ["000001.SZ", "000001.SZ", "000002.SZ"],
            "trade_date": ["20230103", "20230104", "20230104"],
            "open": [10.0, 5.0, 20.0],
            "high": [11.0, 6.0, 21.0],
            "low": [9.0, 4.0, 19.0],
            "close": [10.0, 5.0, 20.0],
            "adj_factor": [1.0, 2.0, np.nan],
            "amount": [1000.0, 1000.0, 500.0],
            "volume": [100.0, 200.0, 50.0],
            "tradable": [True, True, True],
        }
    )


def test_hfq_multiplies_price_by_adj_factor():
    df = _make_df()
    out = hfq_prices(df)
    # 逐行 = 原价 × adj_factor
    assert np.isclose(out.loc[1, "close"], 5.0 * 2.0)
    assert np.isclose(out.loc[0, "open"], 10.0 * 1.0)


def test_hfq_removes_split_jump():
    df = _make_df().query("ts_code == '000001.SZ'").copy()
    raw_ret = df["close"].iloc[1] / df["close"].iloc[0] - 1.0
    assert np.isclose(raw_ret, -0.5)  # 原始价看起来腰斩（假跳空）
    out = hfq_prices(df)
    hfq_ret = out["close"].iloc[1] / out["close"].iloc[0] - 1.0
    assert np.isclose(hfq_ret, 0.0)  # 后复权后无跳空


def test_hfq_missing_adj_factor_is_nan():
    out = hfq_prices(_make_df())
    row = out[out["ts_code"] == "000002.SZ"].iloc[0]
    assert np.isnan(row["close"])
    assert np.isnan(row["open"])


def test_hfq_keeps_non_price_columns():
    out = hfq_prices(_make_df())
    assert "amount" in out.columns and "tradable" in out.columns
    assert out["amount"].notna().all()


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("all hfq tests passed")
