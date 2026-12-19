"""test_tradable.py — 可交易过滤五条规则（纯 assert，无 pytest）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from my_data_prep import compute_tradable, load_stock_meta


def _prices() -> pd.DataFrame:
    # A 正常；B 停牌(vol=0)；C 涨停(pct=10 且 close=high)；D 退市(close=0)；E ST；F 新股
    return pd.DataFrame(
        {
            "ts_code": ["A.SZ", "B.SZ", "C.SZ", "D.SZ", "E.SZ", "F.SZ"],
            "trade_date": ["20230601"] * 6,
            "open": [10.0] * 6,
            "high": [10.0] * 6,
            "low": [10.0] * 6,
            "close": [10.0, 10.0, 10.0, 0.0, 10.0, 10.0],
            "volume": [100.0, 0.0, 100.0, 100.0, 100.0, 100.0],
            "amount": [1000.0] * 6,
            "pct_chg": [0.0, 0.0, 10.0, 0.0, 0.0, 0.0],
        }
    )


def _meta() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ts_code": ["A.SZ", "B.SZ", "C.SZ", "D.SZ", "E.SZ", "F.SZ"],
            "industry": ["银行"] * 6,
            "list_date": ["20000101"] * 5 + ["20230501"],  # F 上市约 1 个月前
            "name": ["A", "B", "C", "D", "*ST E", "F"],
        }
    )


def test_compute_tradable_flags_all_five_rules():
    tradable = compute_tradable(_prices(), _meta())
    expected = [True, False, False, False, False, False]  # A tradable，其余五类排除
    assert tradable.tolist() == expected


def test_compute_tradable_allows_normal_row():
    p = _prices()
    p.loc[2, "pct_chg"] = 1.0  # C 不再是涨停
    p.loc[2, "high"] = 10.5     # close 不贴 high
    tradable = compute_tradable(p, _meta())
    assert bool(tradable.iloc[2]) is True


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("all tradable tests passed")
