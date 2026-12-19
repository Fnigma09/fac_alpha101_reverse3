"""test_composite.py — 因子相关矩阵与三种合成（纯 assert，无 pytest）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from my_combine import equal_weight_composite, factor_corr_matrix, rolling_ols_composite


def test_corr_matrix_symmetric_diag_and_perfect_corr():
    day_fac = pd.DataFrame(
        {
            "date": ["20230103"] * 5,
            "ts_code": [f"{i:02d}.SZ" for i in range(5)],
            "alpha6": [0.0, 1.0, 2.0, 3.0, 4.0],
            "alpha12": [0.0, 1.0, 2.0, 3.0, 4.0],  # 与 alpha6 完全同向
            "alpha23": [4.0, 3.0, 2.0, 1.0, 0.0],  # 与 alpha6 完全反向
        }
    )
    corr = factor_corr_matrix(day_fac)
    assert list(corr.index) == ["alpha6", "alpha12", "alpha23"]
    assert np.allclose(corr.to_numpy(), corr.to_numpy().T)  # 对称
    assert np.allclose(np.diag(corr), 1.0)
    assert np.isclose(corr.loc["alpha6", "alpha12"], 1.0)
    assert np.isclose(corr.loc["alpha6", "alpha23"], -1.0)


def test_equal_weight_composite_is_zscore_mean():
    day_fac = pd.DataFrame(
        {
            "date": ["20230103"] * 4,
            "ts_code": ["A", "B", "C", "D"],
            "alpha6": [1.0, 2.0, 3.0, 4.0],
            "alpha12": [4.0, 3.0, 2.0, 1.0],
            "alpha23": [1.0, 1.0, 2.0, 2.0],
        }
    )

    def z(s):
        return (s - s.mean()) / s.std()

    out = equal_weight_composite(day_fac)
    expected = (
        z(day_fac["alpha6"]) + z(day_fac["alpha12"]) + z(day_fac["alpha23"])
    ) / 3.0
    got = out.sort_values("ts_code")["composite"].to_numpy()
    assert np.allclose(got, expected.to_numpy())
    assert list(out.columns) == ["date", "ts_code", "composite"]


def _make_panel(n_dates=10, n_stocks=6, seed=0):
    rng = np.random.default_rng(seed)
    dates = [f"t{i:02d}" for i in range(n_dates)]
    stocks = [f"{j:02d}.SZ" for j in range(n_stocks)]
    rows = [
        {
            "date": d,
            "ts_code": s,
            "alpha6": rng.normal(),
            "alpha12": rng.normal(),
            "alpha23": rng.normal(),
        }
        for d in dates
        for s in stocks
    ]
    day_fac = pd.DataFrame(rows)
    rets = day_fac[["date", "ts_code"]].copy()
    rets["fwd_ret"] = 0.1 * day_fac["alpha6"] + 0.2 * day_fac["alpha12"] + rng.normal(
        0, 0.1, len(day_fac)
    )
    return day_fac, rets


def test_rolling_ols_no_lookahead():
    day_fac, rets = _make_panel()
    w = 3
    base = rolling_ols_composite(day_fac, rets, window=w)
    t_star, t_next = "t06", "t07"

    rets2 = rets.copy()
    rets2.loc[rets2["date"] == t_star, "fwd_ret"] += 1e6
    pert = rolling_ols_composite(day_fac, rets2, window=w)

    def by_date(df, d):
        return df[df["date"] == d].set_index("ts_code")["composite"].sort_index()

    # t_star 自身的收益不在其训练窗 [t_star-w, t_star-1] 内 → 分数不变
    assert np.allclose(by_date(base, t_star), by_date(pert, t_star))
    # t_next 的训练窗包含 t_star → 分数被扰动
    assert not np.allclose(by_date(base, t_next), by_date(pert, t_next))


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("all composite tests passed")
