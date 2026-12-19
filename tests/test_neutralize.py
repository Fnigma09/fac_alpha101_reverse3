"""test_neutralize.py — 市值+行业中性化（纯 assert，无 pytest）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from my_evaluate import industry_sensitivity
from my_preprocess import attach_meta, neutralize, process_factors


def _make_cs(n: int = 60, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    total_mv = np.logspace(8, 11, n)
    log_mv = np.log(total_mv)
    industry = np.array(["银行", "医药", "科技"] * (n // 3))
    factor = 3.0 * log_mv + rng.normal(0, 0.5, n)  # 与市值强相关，与行业无关
    return pd.DataFrame(
        {
            "date": "20230103",
            "ts_code": [f"{i:06d}.SZ" for i in range(n)],
            "alpha6": factor,
            "industry": industry,
            "log_mv": log_mv,
        }
    )


def test_neutralize_removes_mktcap_effect():
    df = _make_cs()
    resid = neutralize(df, "alpha6", use_mktcap=True, use_industry=True)
    # 残差与 log_mv 的截面相关应接近 0，均值约 0
    corr = resid.corr(df["log_mv"])
    assert abs(corr) < 0.05, f"corr(resid, log_mv) = {corr:.4f}"
    assert abs(resid.mean()) < 1e-6


def test_neutralize_missing_industry_or_mv_is_nan():
    df = _make_cs()
    df.loc[0, "industry"] = np.nan
    df.loc[1, "log_mv"] = np.nan
    resid = neutralize(df, "alpha6", use_mktcap=True, use_industry=True)
    assert np.isnan(resid.iloc[0])
    assert np.isnan(resid.iloc[1])


def test_neutralize_disabled_returns_input_unchanged():
    df = _make_cs()
    resid = neutralize(df, "alpha6", use_mktcap=False, use_industry=False)
    assert np.allclose(resid.to_numpy(), df["alpha6"].to_numpy())


def test_attach_meta_adds_log_mv_and_industry():
    meta = pd.DataFrame(
        {
            "trade_date": ["20230103"] * 2,
            "ts_code": ["000001.SZ", "000002.SZ"],
            "industry": ["银行", "医药"],
            "total_mv": [1e10, 1e11],
        }
    )
    factors = pd.DataFrame(
        {
            "date": ["20230103"] * 2,
            "ts_code": ["000001.SZ", "000002.SZ"],
            "alpha6": [0.1, -0.2],
        }
    )
    out = attach_meta(factors, meta)
    assert "industry" in out.columns and "log_mv" in out.columns
    assert np.isclose(out.loc[0, "log_mv"], np.log(1e10))


def test_process_factors_runs_end_to_end():
    # 一个交易日、两只股票；仅验证流水线不报错且列齐全
    meta = pd.DataFrame(
        {
            "trade_date": ["20230103", "20230103"],
            "ts_code": ["000001.SZ", "000002.SZ"],
            "industry": ["银行", "医药"],
            "total_mv": [1e10, 1e11],
        }
    )
    raw = pd.DataFrame(
        {
            "date": ["20230103", "20230103"],
            "ts_code": ["000001.SZ", "000002.SZ"],
            "alpha6": [0.5, -0.5],
            "alpha12": [1.0, -1.0],
            "alpha23": [2.0, -2.0],
        }
    )
    clean = process_factors(raw, meta)
    assert list(clean.columns) == ["date", "ts_code", "alpha6", "alpha12", "alpha23"]


def test_industry_neutralization_changes_factor():
    n = 60
    rng = np.random.default_rng(3)
    total_mv = np.logspace(8, 11, n)
    industry = np.array(["银行", "医药", "科技"] * (n // 3))
    ind_effect = {"银行": 0.0, "医药": 5.0, "科技": -5.0}
    log_mv = np.log(total_mv)
    base = 3.0 * log_mv + np.array([ind_effect[i] for i in industry]) + rng.normal(0, 0.5, n)
    raw = pd.DataFrame(
        {
            "date": "20230103",
            "ts_code": [f"{i:06d}.SZ" for i in range(n)],
            "alpha6": base,
            "alpha12": base,
            "alpha23": base,
        }
    )
    meta = pd.DataFrame(
        {
            "trade_date": ["20230103"] * n,
            "ts_code": [f"{i:06d}.SZ" for i in range(n)],
            "industry": industry,
            "total_mv": total_mv,
        }
    )
    with_ind = process_factors(raw, meta, neutralize_industry=True)["alpha6"].to_numpy()
    without_ind = process_factors(raw, meta, neutralize_industry=False)["alpha6"].to_numpy()
    assert not np.allclose(with_ind, without_ind)


def _sensitivity_prices(n_stocks=110, n_days=30):
    stocks = [f"{i:04d}.SZ" for i in range(n_stocks)]
    r = np.linspace(0.001, 0.025, n_stocks)
    dates = [f"d{t:02d}" for t in range(n_days)]
    rows = []
    for i, s in enumerate(stocks):
        for t in range(n_days):
            c = (1.0 + r[i]) ** t
            rows.append(
                {
                    "trade_date": dates[t], "ts_code": s,
                    "open": c, "high": c, "low": c, "close": c,
                    "volume": 100.0, "amount": 1000.0, "adj_factor": 1.0, "tradable": True,
                }
            )
    return pd.DataFrame(rows)


def _sensitivity_factors(n_stocks=110, n_days=30):
    stocks = [f"{i:04d}.SZ" for i in range(n_stocks)]
    r = np.linspace(0.001, 0.025, n_stocks)
    dates = [f"d{t:02d}" for t in range(n_days)]
    rows = [
        {"date": d, "ts_code": s, "alpha6": r[i], "alpha12": r[i], "alpha23": r[i]}
        for i, s in enumerate(stocks)
        for d in dates
    ]
    return pd.DataFrame(rows)


def test_industry_sensitivity_identical_zeros():
    prices = _sensitivity_prices()
    f = _sensitivity_factors()
    out = industry_sensitivity(f, f.copy(), prices)
    assert list(out["factor"]) == ["alpha6", "alpha12", "alpha23"]
    assert (out["ic_delta"] == 0.0).all()
    assert (out["ls_delta"] == 0.0).all()


def test_industry_sensitivity_detects_difference():
    prices = _sensitivity_prices()
    f = _sensitivity_factors()
    g = f.copy()
    g["alpha6"] = -g["alpha6"]  # 反向 → IC 从 +1 变 -1
    out = industry_sensitivity(f, g, prices)
    a6 = out.loc[out["factor"] == "alpha6"]
    # 有行业中性化 IC=+1，无行业（反向因子）IC=-1，delta = with - without = +2
    assert a6["ic_delta"].iloc[0] > 1.5


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("all neutralize tests passed")
