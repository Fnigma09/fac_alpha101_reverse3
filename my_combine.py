"""
my_combine.py — 用滚动 RankIC 加权合成一个 composite 因子，并和单因子对比。

输入
----
data/factors_clean.parquet
data/prices.parquet（用来做 1 日远期收益）

输出
----
打印一张表：alpha6、alpha12、alpha23、composite
列：RankIC 均值、多空年化、夏普、最大回撤
另存 plots/{因子}_ic.png、plots/{因子}_backtest.png（含 composite）

计算逻辑
----
1. 每个交易日截面 RankIC（Spearman）
2. 在调仓日 t，权重用 t 之前 252 个交易日的 IC 均值（不含当天）
3. w_i = IC均值_i / sum(|IC均值|)
4. composite = w6*alpha6 + w12*alpha12 + w23*alpha23
5. 对比表只使用 composite 有权重的那些交易日

关键假设
----
- 当天 IC 要用到次日收益，调仓当天还不知道，所以权重用 shift 后的历史
- |IC| 只出现在分母里；分子保留符号，负 IC 会把该因子反过来加
- 夏普 = 日收益均值 / 日收益标准差 * sqrt(252)，无风险利率按 0
- 最大回撤用多空日收益的累计净值
- 不扣手续费

已知局限
----
- 滚动 252 日会吃掉开头约一年，有效交易日变少
- 权重只看各自的 IC，不看因子之间是否重复（未做共线性 / 回归合成）
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import config
from my_evaluate import (
    FACTOR_COLS,
    PLOTS_DIR,
    cost_sensitivity,
    evaluate_factor,
    ic_by_date,
    make_daily_panel,
    net_sharpe_by_horizon,
    plot_ic,
    plot_layer_backtest,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = config.DATA_DIR
ROLL_DAYS = config.ROLL_DAYS


def rolling_ic_weights(ic_wide: pd.DataFrame, window: int = ROLL_DAYS) -> pd.DataFrame:
    """每个调仓日一行权重。

    为什么用 IC 加权而不是等权：预测力更强的因子权重大一些。
    为什么用滚动窗口而不是全样本：全样本会用到未来日子的 IC，容易把历史拟合得太好（过拟合）。
    为什么先 shift(1)：当天 RankIC 含有次日收益，调仓日当天还不能用。
    分母用 |IC| 之和：让权重大小加起来为 1；分子保留正负，负 IC 因子会被减掉而不是加反。
    """
    past_mean = ic_wide.shift(1).rolling(window, min_periods=window).mean()
    denom = past_mean.abs().sum(axis=1).replace(0, np.nan)
    return past_mean.div(denom, axis=0)


def build_composite(day_factors: pd.DataFrame, weights: pd.DataFrame) -> pd.DataFrame:
    """把三个因子按当日权重加成 composite。没有权重的交易日整行丢掉。"""
    w = weights.dropna(how="any")
    fac = day_factors[day_factors["date"].isin(w.index)].copy()
    for col in FACTOR_COLS:
        fac[col + "_w"] = fac["date"].map(w[col])
    # 三个因子都在时才合成，避免缺一个因子时权重含义变了
    fac = fac.dropna(subset=FACTOR_COLS + [c + "_w" for c in FACTOR_COLS])
    fac["composite"] = 0.0
    for col in FACTOR_COLS:
        fac["composite"] = fac["composite"] + fac[col] * fac[col + "_w"]
    return fac[["date", "ts_code", "composite"]]


def factor_corr_matrix(
    day_fac: pd.DataFrame, factor_cols: list[str] = config.FACTOR_COLS
) -> pd.DataFrame:
    """三因子截面 Spearman 相关矩阵，跨日取平均。"""
    corrs = []
    for _, g in day_fac.groupby("date", sort=True):
        g = g[factor_cols].dropna()
        if len(g) < 3:
            continue
        corrs.append(g.corr(method="spearman"))
    if not corrs:
        return pd.DataFrame(index=factor_cols, columns=factor_cols, dtype=float)
    avg = corrs[0].copy()
    for c in corrs[1:]:
        avg = avg + c
    return avg / len(corrs)


def equal_weight_composite(
    day_fac: pd.DataFrame, factor_cols: list[str] = config.FACTOR_COLS
) -> pd.DataFrame:
    """等权合成：每个因子先截面 z-score 再取均值。返回 [date, ts_code, composite]。"""
    df = day_fac[["date", "ts_code", *factor_cols]].copy()
    for c in factor_cols:
        mu = df.groupby("date")[c].transform("mean")
        sd = df.groupby("date")[c].transform("std").replace(0, np.nan)
        df[c] = (df[c] - mu) / sd
    df = df.dropna(subset=factor_cols)
    out = df[["date", "ts_code"]].copy()
    out["composite"] = df[factor_cols].mean(axis=1)
    return out


def rolling_ols_composite(
    day_fac: pd.DataFrame,
    returns_df: pd.DataFrame,
    factor_cols: list[str] = config.FACTOR_COLS,
    window: int = config.OLS_WINDOW,
) -> pd.DataFrame:
    """滚动 OLS 合成：每预测日 t 用 [t-window, t-1] 的因子对 fwd_ret 做 lstsq，
    得 beta，今日分数 = X_t @ beta，截面 z-score。返回 [date, ts_code, composite]。

    为什么训练窗不含 t：t 的 fwd_ret 要到 t+1 才知道，含进去就是前视。
    """
    merged = day_fac[["date", "ts_code", *factor_cols]].merge(
        returns_df[["date", "ts_code", "fwd_ret"]],
        on=["date", "ts_code"],
        how="inner",
    ).dropna(subset=[*factor_cols, "fwd_ret"])

    # 按 date 排序后，每个日期的行连续；用切片取训练窗，避免逐日 concat
    merged = merged.sort_values("date").reset_index(drop=True)
    date_arr = merged["date"].to_numpy()
    unique_dates, counts = np.unique(date_arr, return_counts=True)
    starts = np.cumsum(counts) - counts  # 每个日期在排序序列里的起始行号

    if window >= len(unique_dates):
        return pd.DataFrame(columns=["date", "ts_code", "composite"])

    X_all = merged[factor_cols].to_numpy(dtype=float)
    y_all = merged["fwd_ret"].to_numpy(dtype=float)
    codes_all = merged["ts_code"].to_numpy()

    records: list[dict] = []
    for i in range(window, len(unique_dates)):
        # 训练窗 = 行号 [starts[i-window], starts[i])，即 dates[i-window : i]
        lo, hi = starts[i - window], starts[i]
        X = X_all[lo:hi]
        y = y_all[lo:hi]
        if X.shape[0] < len(factor_cols) + 2:
            continue
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        p0, p1 = starts[i], starts[i] + counts[i]
        scores = X_all[p0:p1] @ beta
        for k in range(p0, p1):
            records.append(
                {"date": unique_dates[i], "ts_code": codes_all[k], "composite": float(scores[k - p0])}
            )

    if not records:
        return pd.DataFrame(columns=["date", "ts_code", "composite"])
    out = pd.DataFrame(records)
    mu = out.groupby("date")["composite"].transform("mean")
    sd = out.groupby("date")["composite"].transform("std").replace(0, np.nan)
    out["composite"] = (out["composite"] - mu) / sd
    return out


def main() -> None:
    factors = pd.read_parquet(DATA_DIR / "factors_clean.parquet")
    prices = pd.read_parquet(DATA_DIR / "prices.parquet")
    H = config.HOLDING_DAYS
    day_fac, returns_df = make_daily_panel(factors, prices, horizon=H)

    print("三因子截面 Spearman 相关矩阵（跨日平均）:")
    print(factor_corr_matrix(day_fac).to_string(float_format=lambda x: f"{x: .4f}"))

    # 三种合成（收益口径 = H 日）
    ic_cols = {}
    for col in FACTOR_COLS:
        ic_cols[col] = ic_by_date(day_fac[["date", "ts_code", col]], returns_df)
    ic_wide = pd.DataFrame(ic_cols).sort_index()

    composites = {
        "ic_weighted": build_composite(day_fac, rolling_ic_weights(ic_wide, ROLL_DAYS)),
        "equal_weight": equal_weight_composite(day_fac),
        "rolling_ols": rolling_ols_composite(day_fac, returns_df, window=config.OLS_WINDOW),
    }
    # 三种合成共有交易日上对比，保证公平
    keep_dates = set.intersection(*(set(c["date"].unique()) for c in composites.values()))
    composites = {k: v[v["date"].isin(keep_dates)] for k, v in composites.items()}
    day_fac = day_fac[day_fac["date"].isin(keep_dates)]

    rows = []
    for col in FACTOR_COLS:
        rows.append(evaluate_factor(col, day_fac[["date", "ts_code", col]], prices))
    for name, comp in composites.items():
        rows.append(evaluate_factor(name, comp, prices))
    table = pd.DataFrame(rows)

    print(f"\n持有周期 {H} 日（非重叠），对比交易日数: {table['n_days'].iloc[0] if len(table) else 0}")
    print(f"成本: 默认往返 {config.COST_ROUND_TRIP_BPS:.0f} bps，净 = 毛 - 换手 × bps")
    show = [
        "factor", "n_days", "rank_ic", "ls_ann", "ls_ann_net",
        "sharpe", "sharpe_net", "max_dd", "turnover_2leg",
    ]
    print(table[show].to_string(index=False, float_format=lambda x: f"{x: .4f}"))

    print("\n成本敏感性（ic_weighted，往返 bps → 净多空年化 / 夏普）:")
    sens = cost_sensitivity(composites["ic_weighted"], prices)
    print(sens.to_string(index=False, float_format=lambda x: f"{x: .4f}"))

    print(f"\n持有期选择（ic_weighted，往返 {config.COST_ROUND_TRIP_BPS:.0f} bps）— 净夏普随持有期:")
    print(
        net_sharpe_by_horizon(composites["ic_weighted"], prices)
        .to_string(index=False, float_format=lambda x: f"{x: .4f}")
    )

    print("\n画 IC / 回测曲线 →", PLOTS_DIR)
    for col in FACTOR_COLS:
        one = day_fac[["date", "ts_code", col]]
        plot_ic(ic_by_date(one, returns_df), factor_name=col)
        plot_layer_backtest(one, make_daily_panel(one, prices, horizon=1)[1], factor_name=col)
    ic_comp = composites["ic_weighted"]
    plot_ic(ic_by_date(ic_comp, returns_df), factor_name="composite")
    plot_layer_backtest(ic_comp, make_daily_panel(ic_comp, prices, horizon=1)[1], factor_name="composite")


if __name__ == "__main__":
    main()
