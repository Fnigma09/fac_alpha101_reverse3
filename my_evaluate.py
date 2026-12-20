"""
my_evaluate.py — 日频因子评估（最简）

输入
----
factors_df : 列含 date, ts_code，以及一个或多个因子列（如 alpha6）
returns_df : 列含 date, ts_code, fwd_ret
             fwd_ret 必须已经对齐到「信号日」：date 当天看到因子，
             fwd_ret 是持有 1 个交易日的收益（次日收盘 / 当日收盘 − 1）

输出
----
calc_ic        : dict，IC 均值、ICIR、IC 胜率
layer_backtest : dict，各组年化、多空年化
summary        : DataFrame，三个因子各一行
plot_ic        : 日度 IC 柱状图 + 累计 IC，默认写到 plots/{名}_ic.png
plot_layer_backtest : 日收益滚成累计净值图，默认写到 plots/

关键假设
----
- 每个交易日一个截面（与仓库阶段 2 一致）
- 年化按日收益复利：(连乘(1+r)) ** (252/日数) - 1
- 不扣手续费（日频满换手若硬扣 0.3%/日会虚高）

已知局限
----
- 不做涨跌停、停牌过滤；fwd_ret 用未复权收盘价。
- 全市场日频截面比月频慢；样本短时年化仍会晃。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

import config

ROOT = Path(__file__).resolve().parent
DATA_DIR = config.DATA_DIR
PLOTS_DIR = config.PLOTS_DIR
FACTOR_COLS = config.FACTOR_COLS
TRADING_DAYS = config.TRADING_DAYS


def _one_factor_col(factors_df: pd.DataFrame) -> str:
    cols = [c for c in factors_df.columns if c not in ("date", "ts_code")]
    if len(cols) != 1:
        raise ValueError(f"这里需要恰好一个因子列，实际是 {cols}")
    return cols[0]


def _merge(factors_df: pd.DataFrame, returns_df: pd.DataFrame, factor_col: str) -> pd.DataFrame:
    """按主键 date + ts_code 合并因子和未来收益。"""
    fac = factors_df[["date", "ts_code", factor_col]].copy()
    ret = returns_df[["date", "ts_code", "fwd_ret"]].copy()
    fac["date"] = fac["date"].astype(str)
    ret["date"] = ret["date"].astype(str)
    merged = fac.merge(ret, on=["date", "ts_code"], how="inner")
    return merged.dropna(subset=[factor_col, "fwd_ret"])


def ic_by_date(factors_df: pd.DataFrame, returns_df: pd.DataFrame) -> pd.Series:
    """每个调仓日一个 Spearman RankIC。日期索引。样本不足的日子为 NaN。"""
    factor_col = _one_factor_col(factors_df)
    merged = _merge(factors_df, returns_df, factor_col)

    def _spearman(g: pd.DataFrame) -> float:
        if len(g) < config.MIN_CROSS_SECTION:
            return np.nan
        if g[factor_col].nunique() < 2 or g["fwd_ret"].nunique() < 2:
            return np.nan
        return g[factor_col].corr(g["fwd_ret"], method="spearman")

    ic = merged.groupby("date", sort=True).apply(_spearman, include_groups=False)
    ic.name = factor_col
    return ic


def ic_tstat(ic: pd.Series, nw_lags: int | None = None) -> float:
    """IC 均值的 Newey-West t 值。

    t = mean / sqrt(Var_NW(mean))，Var_NW(mean) = (γ̂_0 + 2Σ_{j=1..L}(1−j/(L+1))γ̂_j) / T，
    其中 γ̂_j = Σ_t (x_t−μ)(x_{t+j}−μ) / T。默认滞后 L = int(4*(T/100)^(2/9))。
    用 NW 而不是朴素 t，是因为日度 IC 有自相关，朴素 t 会高估显著性。
    """
    ic = ic.dropna()
    T = len(ic)
    if T < 2:
        return np.nan
    x = ic.to_numpy(dtype=float)
    mu = x.mean()
    xc = x - mu
    if nw_lags is None:
        nw_lags = max(1, int(4 * (T / 100) ** (2 / 9)))
    L = min(int(nw_lags), T - 1)
    var = (xc @ xc) / T  # γ̂_0
    for j in range(1, L + 1):
        gamma_j = (xc[j:] @ xc[: T - j]) / T
        var += 2.0 * (1.0 - j / (L + 1)) * gamma_j
    var_mean = var / T
    if var_mean <= 0 or np.isnan(var_mean):
        return np.nan
    return float(mu / np.sqrt(var_mean))


def calc_ic(factors_df: pd.DataFrame, returns_df: pd.DataFrame) -> dict:
    """日频截面 RankIC。

    输入：factors_df 只有一个因子列；returns_df 含 fwd_ret。
    输出：ic_mean、icir（IC 均值 / IC 标准差）、ic_win_rate（IC>0 的交易日占比）、n_days。

    计算：每个 date 上，因子与 fwd_ret 做 Spearman 相关。
    用 Spearman 而不是 Pearson：先换成名次再算相关，个别极端分数不容易把当天相关拉歪。

    假设：一行日期代表一个交易日；样本少于 20 只股票的日子丢掉。
    """
    ic = ic_by_date(factors_df, returns_df).dropna()
    if ic.empty:
        return {"ic_mean": np.nan, "icir": np.nan, "ic_win_rate": np.nan, "n_days": 0}

    ic_mean = float(ic.mean())
    ic_std = float(ic.std())
    icir = ic_mean / ic_std if ic_std and not np.isnan(ic_std) else np.nan
    return {
        "ic_mean": ic_mean,
        "icir": float(icir),
        "ic_win_rate": float((ic > 0).mean()),
        "ic_t": float(ic_tstat(ic)),
        "n_days": int(len(ic)),
    }


def ic_by_year(ic: pd.Series) -> pd.DataFrame:
    """IC 序列按自然年分样本：每年一行 ic_mean/icir/ic_t/n_days。"""
    ic = ic.dropna()
    if ic.empty:
        return pd.DataFrame(columns=["year", "n_days", "ic_mean", "icir", "ic_t"])
    years = pd.to_datetime(ic.index.astype(str), format="%Y%m%d", errors="coerce").year
    rows = []
    for y, grp in ic.groupby(years):
        y = int(y)
        sd = grp.std()
        rows.append(
            {
                "year": y,
                "n_days": int(len(grp)),
                "ic_mean": float(grp.mean()),
                "icir": float(grp.mean() / sd) if sd and not np.isnan(sd) else np.nan,
                "ic_t": float(ic_tstat(grp)),
            }
        )
    return pd.DataFrame(rows)


def _annualize_daily(r: pd.Series) -> float:
    """把一串日收益复利成年化。日数太少时这个数会很晃，只作对照。"""
    r = r.dropna()
    n = len(r)
    if n == 0:
        return np.nan
    growth = float((1.0 + r).prod())
    if growth <= 0:
        return np.nan
    return growth ** (TRADING_DAYS / n) - 1.0


def layer_daily(
    factors_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    n_groups: int = config.N_GROUPS,
) -> pd.DataFrame:
    """每个调仓日一行：G1…G5、ls。索引是 date。

    分组规则与 layer_backtest 相同；留下日收益序列，方便画图和算夏普。
    """
    factor_col = _one_factor_col(factors_df)
    merged = _merge(factors_df, returns_df, factor_col)
    labels = [f"G{i}" for i in range(1, n_groups + 1)]
    rows = []

    for date, g in merged.groupby("date", sort=True):
        # 股票太少时五组会切得很碎，这一天不用
        if len(g) < n_groups * config.MIN_CROSS_SECTION:
            continue
        g = g.copy()
        # 先排名再 qcut：避免因子大量打平时切不开
        g["group"] = pd.qcut(
            g[factor_col].rank(method="first"),
            q=n_groups,
            labels=labels,
        )
        means = g.groupby("group", observed=True)["fwd_ret"].mean()
        if len(means) < n_groups:
            continue
        row = {lab: float(means[lab]) for lab in labels}
        row["date"] = date
        row["ls"] = row[labels[-1]] - row[labels[0]]
        rows.append(row)

    if not rows:
        return pd.DataFrame(columns=["date", *labels, "ls"]).set_index("date")
    return pd.DataFrame(rows).set_index("date")


def layer_backtest(
    factors_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    n_groups: int = config.N_GROUPS,
) -> dict:
    """按因子分 5 组，等权持有 1 天。

    分组：每个交易日，因子从小到大排序，切成 G1…G5（G1 最低，G5 最高）。
    持有期：使用 returns_df 里已经对齐好的 1 日 fwd_ret，本函数不再移位。
    组收益：组内股票 fwd_ret 的平均（等权）。
    多空：当天 G5 − G1；不扣手续费。
    返回：各组年化、多空年化 ls_ann、有效交易日数 n_days。
    """
    labels = [f"G{i}" for i in range(1, n_groups + 1)]
    panel = layer_daily(factors_df, returns_df, n_groups=n_groups)

    if panel.empty:
        out = {f"{lab}_ann": np.nan for lab in labels}
        out["ls_ann"] = np.nan
        out["n_days"] = 0
        return out

    out = {f"{lab}_ann": _annualize_daily(panel[lab]) for lab in labels}
    out["ls_ann"] = _annualize_daily(panel["ls"])
    out["n_days"] = int(len(panel))
    return out


def sharpe_mdd(daily_ret: pd.Series) -> tuple[float, float]:
    """多空日收益 → 夏普、最大回撤。夏普用日频年化（sqrt(252)），无风险利率 0。"""
    r = daily_ret.dropna()
    if len(r) < 2 or r.std() == 0 or np.isnan(r.std()):
        return np.nan, np.nan
    sharpe = float(r.mean() / r.std() * np.sqrt(TRADING_DAYS))
    nav = (1.0 + r).cumprod()
    mdd = float((nav / nav.cummax() - 1.0).min())
    return sharpe, mdd


def group_membership(
    factors_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    n_groups: int = config.N_GROUPS,
) -> dict:
    """每个交易日一行：{group_label: set(ts_code)}，用于算换手。"""
    factor_col = _one_factor_col(factors_df)
    merged = _merge(factors_df, returns_df, factor_col)
    labels = [f"G{i}" for i in range(1, n_groups + 1)]
    membership: dict = {}
    for date, g in merged.groupby("date", sort=True):
        if len(g) < n_groups:
            continue
        g = g.copy()
        g["group"] = pd.qcut(g[factor_col].rank(method="first"), q=n_groups, labels=labels)
        membership[date] = {lab: set(g.loc[g["group"] == lab, "ts_code"]) for lab in labels}
    return membership


def daily_turnover(
    factors_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    n_groups: int = config.N_GROUPS,
) -> pd.Series:
    """L-S 组合日换手率 τ_t = G1 换手 + G{n} 换手（两腿合计）。

    单腿换手 = 1 − |G_t ∩ G_{t−1}| / |G_t|（等权、忽略价格漂移的近似）。
    多空是「多头 $1 + 空头 $1」两条腿，成本要两条腿各扣一次，所以用合计而非平均。
    首个交易日无前一日 → NaN。
    """
    membership = group_membership(factors_df, returns_df, n_groups)
    dates = sorted(membership.keys())
    labels = [f"G{i}" for i in range(1, n_groups + 1)]
    legs = [labels[0], labels[-1]]
    out: dict = {}
    for i, d in enumerate(dates):
        if i == 0:
            out[d] = np.nan
            continue
        prev, cur = membership[dates[i - 1]], membership[d]
        fracs = []
        for lab in legs:
            c = cur[lab]
            fracs.append(1.0 - len(prev[lab] & c) / len(c) if c else np.nan)
        out[d] = float(np.nansum(fracs)) if not np.isnan(fracs).any() else np.nan
    return pd.Series(out, name="turnover")


def apply_cost(panel: pd.DataFrame, turnover: pd.Series, cost_bps: float) -> pd.DataFrame:
    """净多空日收益 ls_net = ls − τ × cost_bps/1e4。

    τ 是两腿合计换手（G1+G5，范围 [0,2]），cost_bps 是往返成本（买+卖）。
    """
    out = panel.copy()
    t = turnover.reindex(out.index)
    out["ls_net"] = out["ls"] - t * (cost_bps / 1e4)
    return out


def _annualize_hday(r: pd.Series, horizon: int) -> float:
    """把非重叠 h 日收益复利成年化。"""
    r = r.dropna()
    n = len(r)
    if n == 0:
        return np.nan
    growth = float((1.0 + r).prod())
    if growth <= 0:
        return np.nan
    return growth ** (config.TRADING_DAYS / (horizon * n)) - 1.0


def _sharpe_hday(r: pd.Series, horizon: int) -> float:
    """非重叠 h 日收益的年化夏普：mean/std × sqrt(252/h)。"""
    r = r.dropna()
    if len(r) < 2 or r.std() == 0 or np.isnan(r.std()):
        return np.nan
    return float(r.mean() / r.std() * np.sqrt(config.TRADING_DAYS / horizon))


def horizon_ls_panel(
    factors_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    horizon: int,
    n_groups: int = config.N_GROUPS,
) -> pd.DataFrame:
    """非重叠持有期：每 horizon 个交易日调仓一次、持有 horizon 天。

    返回 DataFrame（索引=调仓日），列 = ls_gross（h 日毛多空收益）、
    turnover_2leg（相对上次有效调仓的两腿换手）。
    为什么非重叠：重叠的 h 日收益不能当日记收益逐日复利，会把年化/夏普算错。
    """
    factor_col = _one_factor_col(factors_df)
    fac, rets = make_daily_panel(factors_df, prices_df, horizon=horizon)
    merged = fac.merge(rets, on=["date", "ts_code"], how="inner").dropna(
        subset=[factor_col, "fwd_ret"]
    )
    labels = [f"G{i}" for i in range(1, n_groups + 1)]
    dates = sorted(merged["date"].unique())
    rebal = dates[::horizon]  # 非重叠调仓日
    rows = []
    prev_groups = None
    for d in rebal:
        g = merged[merged["date"] == d]
        if len(g) < n_groups * config.MIN_CROSS_SECTION:
            prev_groups = None
            continue
        g = g.copy()
        g["group"] = pd.qcut(g[factor_col].rank(method="first"), q=n_groups, labels=labels)
        grp_mean = g.groupby("group", observed=True)["fwd_ret"].mean()
        if len(grp_mean) < n_groups:
            prev_groups = None
            continue
        ls_gross = float(grp_mean[labels[-1]] - grp_mean[labels[0]])
        groups = {lab: set(g.loc[g["group"] == lab, "ts_code"]) for lab in labels}
        if prev_groups is None:
            turnover = np.nan
        else:
            fracs = []
            for lab in [labels[0], labels[-1]]:
                cur = groups[lab]
                fracs.append(1.0 - len(prev_groups[lab] & cur) / len(cur) if cur else np.nan)
            turnover = float(np.nansum(fracs)) if not np.isnan(fracs).any() else np.nan
        rows.append({"date": d, "ls_gross": ls_gross, "turnover_2leg": turnover})
        prev_groups = groups
    return pd.DataFrame(rows).set_index("date")


def horizon_backtest(
    factors_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    horizon: int,
    cost_bps: float = config.COST_ROUND_TRIP_BPS,
    n_groups: int = config.N_GROUPS,
) -> dict:
    """非重叠 h 日回测：毛/净年化、毛/净夏普、最大回撤、平均两腿换手。"""
    panel = horizon_ls_panel(factors_df, prices_df, horizon, n_groups)
    if panel.empty:
        return {
            "n_rebal": 0,
            "gross_ann": np.nan,
            "net_ann": np.nan,
            "sharpe_gross": np.nan,
            "sharpe_net": np.nan,
            "max_dd": np.nan,
            "turnover_2leg": np.nan,
        }
    gross = panel["ls_gross"]
    net = gross - panel["turnover_2leg"] * (cost_bps / 1e4)
    nav = (1.0 + net.dropna()).cumprod()
    mdd = float((nav / nav.cummax() - 1.0).min()) if len(nav) else np.nan
    return {
        "n_rebal": int(panel["turnover_2leg"].notna().sum()),
        "gross_ann": _annualize_hday(gross, horizon),
        "net_ann": _annualize_hday(net, horizon),
        "sharpe_gross": _sharpe_hday(gross, horizon),
        "sharpe_net": _sharpe_hday(net, horizon),
        "max_dd": mdd,
        "turnover_2leg": float(panel["turnover_2leg"].mean()),
    }


def net_sharpe_by_horizon(
    factors_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    horizons: list[int] = config.HORIZONS,
    cost_bps: float = config.COST_ROUND_TRIP_BPS,
    n_groups: int = config.N_GROUPS,
) -> pd.DataFrame:
    """持有期网格 × 净成本：每个持有期一行毛/净年化、毛/净夏普、换手。

    用于选持有期：取净夏普最高的那个，而不是拍脑袋。
    """
    rows = []
    for h in horizons:
        bt = horizon_backtest(factors_df, prices_df, h, cost_bps, n_groups)
        rows.append({"horizon": h, **bt})
    return pd.DataFrame(rows)


def cost_sensitivity(
    factors_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    cost_grid: list[float] = config.COST_SENSITIVITY_GRID,
    horizon: int = config.HOLDING_DAYS,
    n_groups: int = config.N_GROUPS,
) -> pd.DataFrame:
    """不同往返成本下的净多空年化/夏普 + 平均换手（非重叠 h 日）。"""
    rows = []
    for bps in cost_grid:
        bt = horizon_backtest(factors_df, prices_df, horizon, bps, n_groups)
        rows.append(
            {
                "cost_bps": bps,
                "ls_ann_net": bt["net_ann"],
                "sharpe_net": bt["sharpe_net"],
                "turnover_2leg": bt["turnover_2leg"],
            }
        )
    return pd.DataFrame(rows)


def evaluate_factor(
    name: str,
    factors_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    horizon: int = config.HOLDING_DAYS,
    n_groups: int = config.N_GROUPS,
    cost_bps: float = config.COST_ROUND_TRIP_BPS,
) -> dict:
    """单因子/合成因子一套指标（h 日）：IC、gross vs net 多空年化与夏普、换手。"""
    fac, rets = make_daily_panel(factors_df, prices_df, horizon=horizon)
    ic = calc_ic(fac, rets)
    bt = horizon_backtest(factors_df, prices_df, horizon, cost_bps, n_groups)
    return {
        "factor": name,
        "n_days": ic["n_days"],
        "rank_ic": ic["ic_mean"],
        "ls_ann": bt["gross_ann"],
        "ls_ann_net": bt["net_ann"],
        "sharpe": bt["sharpe_gross"],
        "sharpe_net": bt["sharpe_net"],
        "max_dd": bt["max_dd"],
        "turnover_2leg": bt["turnover_2leg"],
    }


def plot_ic(
    ic_series: pd.Series,
    *,
    factor_name: str = "",
    plots_dir: Path | None = PLOTS_DIR,
    show: bool = False,
) -> plt.Figure | None:
    """画日度 IC 柱状图 + 累计 IC（对照仓库双子图布局）。

    输入：ic_by_date 返回的 Series（索引是调仓日）。
    输出：Figure；若 plots_dir 非空，另存为 {因子名}_ic.png。

    上图：每日一根柱，正蓝负红；橙线是全样本均值。
    下图：IC 累加，看长期是否往上爬。
    """
    ic_clean = ic_series.dropna()
    if ic_clean.empty:
        print(f"  [{factor_name or 'ic'}] 没有可用 IC，跳过画图。")
        return None

    name = factor_name or (ic_clean.name or "ic")
    cum_ic = ic_clean.cumsum()

    try:
        dates = pd.to_datetime(ic_clean.index.astype(str), format="%Y%m%d")
    except (TypeError, ValueError):
        dates = pd.to_datetime(ic_clean.index.astype(str), errors="coerce")

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    fig.suptitle(f"IC Analysis  —  {name}  (daily)", fontsize=13, fontweight="bold")

    ax_bar = axes[0]
    colors = ["#2196F3" if v >= 0 else "#F44336" for v in ic_clean.values]
    ax_bar.bar(dates, ic_clean.values, color=colors, width=1.5, alpha=0.8)
    ax_bar.axhline(0, color="black", linewidth=0.8, linestyle="--")
    mean_ic = float(ic_clean.mean())
    ax_bar.axhline(mean_ic, color="#FF9800", linewidth=1.2, label=f"Mean = {mean_ic:.4f}")
    ax_bar.set_ylabel("IC")
    ax_bar.legend(loc="upper right", fontsize=9)
    ax_bar.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax_bar.set_title("IC Time Series", fontsize=10)

    ax_cum = axes[1]
    ax_cum.plot(dates, cum_ic.values, color="#4CAF50", linewidth=1.5)
    ax_cum.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax_cum.fill_between(
        dates, 0, cum_ic.values, where=cum_ic.values >= 0, alpha=0.15, color="#4CAF50"
    )
    ax_cum.fill_between(
        dates, 0, cum_ic.values, where=cum_ic.values < 0, alpha=0.15, color="#F44336"
    )
    ax_cum.set_ylabel("Cumulative IC")
    ax_cum.set_title("Cumulative IC", fontsize=10)

    locator = mdates.AutoDateLocator(minticks=6, maxticks=12)
    formatter = mdates.DateFormatter("%Y-%m")
    ax_cum.xaxis.set_major_locator(locator)
    ax_cum.xaxis.set_major_formatter(formatter)
    fig.autofmt_xdate(rotation=30)
    fig.tight_layout()

    if plots_dir is not None:
        plots_dir = Path(plots_dir)
        plots_dir.mkdir(parents=True, exist_ok=True)
        save_path = plots_dir / f"{name}_ic.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  已保存: {save_path}")

    if show:
        plt.show()
    plt.close(fig)
    return fig


def plot_layer_backtest(
    factors_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    *,
    factor_name: str | None = None,
    n_groups: int = config.N_GROUPS,
    plots_dir: Path | None = PLOTS_DIR,
    show: bool = False,
) -> plt.Figure | None:
    """画分层 + 多空累计净值曲线（日频、不扣费）。

    输入：单因子 factors_df + 已对齐的 returns_df。
    输出：matplotlib Figure；若 plots_dir 非空，另存为 {因子名}_backtest.png。

    曲线：G1…G5 实线、L-S 黑虚线。净值从 1 起，每日乘上 (1+当日收益)。
    """
    factor_col = factor_name or _one_factor_col(factors_df)
    panel = layer_daily(factors_df, returns_df, n_groups=n_groups)
    if panel.empty:
        print(f"  [{factor_col}] 没有可用交易日，跳过画图。")
        return None

    labels = [f"G{i}" for i in range(1, n_groups + 1)]
    nav = (1.0 + panel[labels]).cumprod()
    nav_ls = (1.0 + panel["ls"]).cumprod()

    try:
        dates = pd.to_datetime(panel.index.astype(str), format="%Y%m%d")
    except (TypeError, ValueError):
        dates = pd.to_datetime(panel.index.astype(str), errors="coerce")

    fig, ax = plt.subplots(figsize=(13, 6))
    fig.suptitle(
        f"Layered Backtest  —  {factor_col}  "
        f"({n_groups} groups, daily 1d, L-S = G{n_groups} - G1)",
        fontsize=12,
        fontweight="bold",
    )

    # 不用 RdYlGn 中间浅黄：白底上看不清 G3
    group_colors = ["#b2182b", "#ef8a62", "#2c7bb6", "#66bd63", "#1a9850"]
    if n_groups != len(group_colors):
        cmap = plt.get_cmap("tab10", n_groups)
        group_colors = [cmap(i) for i in range(n_groups)]
    for i, col in enumerate(labels):
        ax.plot(dates, nav[col].values, color=group_colors[i], linewidth=1.6, label=col)

    ax.plot(dates, nav_ls.values, color="black", linewidth=2.0, linestyle="--", label="L-S")

    ax.axhline(1.0, color="grey", linewidth=0.8, linestyle=":")
    ax.set_ylabel("Cumulative NAV")
    ax.legend(loc="upper left", fontsize=9, ncol=n_groups + 1)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))

    locator = mdates.AutoDateLocator(minticks=6, maxticks=12)
    formatter = mdates.DateFormatter("%Y-%m")
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)
    fig.autofmt_xdate(rotation=30)
    fig.tight_layout()

    if plots_dir is not None:
        plots_dir = Path(plots_dir)
        plots_dir.mkdir(parents=True, exist_ok=True)
        save_path = plots_dir / f"{factor_col}_backtest.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  已保存: {save_path}")

    if show:
        plt.show()
    plt.close(fig)
    return fig


def summary(factors_df: pd.DataFrame, returns_df: pd.DataFrame) -> pd.DataFrame:
    """对 alpha6、alpha12、alpha23 各跑一遍 IC 和分层，合成一张表。

    输入：宽表因子 + 日频 fwd_ret。
    输出：一行一个因子。含 IC 三项、G1–G5 年化、多空年化。
    """
    rows = []
    for col in FACTOR_COLS:
        one = factors_df[["date", "ts_code", col]]
        ic = calc_ic(one, returns_df)
        bt = layer_backtest(one, returns_df, n_groups=config.N_GROUPS)
        row = {"factor": col, **ic, **bt}
        rows.append(row)
    return pd.DataFrame(rows)


def make_daily_panel(
    factors_df: pd.DataFrame, prices_df: pd.DataFrame, horizon: int = 1
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """从日频价格算 h 日远期收益，并与因子表按主键对齐。

    fwd_ret = close_{t+h} / close_t − 1（后复权价），记在信号日 t 这一行上。
    为什么：分层要「今天看到因子、拿到明天收益」，收益必须对齐到信号日。
    """
    from my_data_prep import hfq_prices

    px = prices_df.copy()
    if "trade_date" in px.columns and "date" not in px.columns:
        px = px.rename(columns={"trade_date": "date"})
    px["date"] = px["date"].astype(str)
    # 后复权：fwd_ret 用 hfq 收盘，消除分红送股假跳空
    px = hfq_prices(px)
    px = px.sort_values(["ts_code", "date"])

    # 先在完整序列上算未来第 h 日收盘：shift 必须按「真实交易日」走，
    # 不能先过滤可交易行，否则不可交易日会被跳过、持有期被拉长（前视/错配）。
    px["close_next"] = px.groupby("ts_code", sort=False)["close"].shift(-horizon)
    px["fwd_ret"] = px["close_next"] / px["close"] - 1

    # 只保留信号日 t 可交易的行（能否在 t 买入）；t+h 是否可交易不影响已实现的收益
    if "tradable" in px.columns:
        px = px[px["tradable"]]
    returns_df = px[["date", "ts_code", "fwd_ret"]]

    fac = factors_df.copy()
    fac["date"] = fac["date"].astype(str)
    # 只留两边都有的交易日，避免因子日期漂在收益表外面
    keep_dates = set(returns_df["date"]) & set(fac["date"])
    fac = fac[fac["date"].isin(keep_dates)]
    returns_df = returns_df[returns_df["date"].isin(keep_dates)]
    return fac, returns_df


def ic_decay(
    factors_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    horizons: list[int] = config.HORIZONS,
) -> pd.DataFrame:
    """不同持有期（1/5/10/20 日）的 IC 衰减：每持有期一行 ic_mean/icir/ic_t/n_days。"""
    rows = []
    for h in horizons:
        fac, rets = make_daily_panel(factors_df, prices_df, horizon=h)
        ic = calc_ic(fac, rets)
        rows.append({"horizon": h, **ic})
    return pd.DataFrame(rows)


def industry_sensitivity(
    clean_with: pd.DataFrame,
    clean_without: pd.DataFrame,
    prices_df: pd.DataFrame,
    horizon: int = config.HOLDING_DAYS,
) -> pd.DataFrame:
    """有/无行业中性化的对照：每个因子两套 ic_mean / ls_ann 及差值（h 日）。

    行业是 stock_basic 当前快照（非历史时点），此对照量化「行业快照」对结果的影响。
    """
    rows = []
    for col in FACTOR_COLS:
        fw, rw = make_daily_panel(clean_with[["date", "ts_code", col]], prices_df, horizon=horizon)
        fo, ro = make_daily_panel(clean_without[["date", "ts_code", col]], prices_df, horizon=horizon)
        ic_w = calc_ic(fw, rw)["ic_mean"]
        ic_o = calc_ic(fo, ro)["ic_mean"]
        ls_w = horizon_backtest(clean_with[["date", "ts_code", col]], prices_df, horizon)["gross_ann"]
        ls_o = horizon_backtest(clean_without[["date", "ts_code", col]], prices_df, horizon)["gross_ann"]
        rows.append(
            {
                "factor": col,
                "ic_mean_with": ic_w,
                "ic_mean_without": ic_o,
                "ic_delta": ic_w - ic_o,
                "ls_ann_with": ls_w,
                "ls_ann_without": ls_o,
                "ls_delta": ls_w - ls_o,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    factors = pd.read_parquet(DATA_DIR / "factors_clean.parquet")
    prices = pd.read_parquet(DATA_DIR / "prices.parquet")
    H = config.HOLDING_DAYS

    # 主口径：持有 H 日、每 H 个交易日调仓（非重叠），IC 为 H 日 RankIC
    print(f"持有周期 {H} 日（每 {H} 个交易日调仓一次，非重叠）— 单因子:")
    rows = []
    for col in FACTOR_COLS:
        one = factors[["date", "ts_code", col]]
        fac, rets = make_daily_panel(one, prices, horizon=H)
        ic = calc_ic(fac, rets)
        bt = horizon_backtest(one, prices, H, config.COST_ROUND_TRIP_BPS)
        rows.append(
            {
                "factor": col,
                "n_days": ic["n_days"],
                "rank_ic": ic["ic_mean"],
                "icir": ic["icir"],
                "ic_t": ic["ic_t"],
                "ls_ann": bt["gross_ann"],
                "ls_ann_net": bt["net_ann"],
                "sharpe": bt["sharpe_gross"],
                "sharpe_net": bt["sharpe_net"],
                "max_dd": bt["max_dd"],
                "turnover_2leg": bt["turnover_2leg"],
            }
        )
    table = pd.DataFrame(rows)
    show = [
        "factor", "n_days", "rank_ic", "icir", "ic_t",
        "ls_ann", "ls_ann_net", "sharpe", "sharpe_net", "max_dd", "turnover_2leg",
    ]
    print(table[show].to_string(index=False, float_format=lambda x: f"{x: .4f}"))

    # 持有期选择依据：net_sharpe 随持有期
    print(f"\n持有期选择（往返 {config.COST_ROUND_TRIP_BPS:.0f} bps）— 净夏普随持有期:")
    ns_rows = []
    for col in FACTOR_COLS:
        ns_rows.append(net_sharpe_by_horizon(factors[["date", "ts_code", col]], prices).assign(factor=col))
    ns = pd.concat(ns_rows, ignore_index=True)
    print(
        ns[["factor", "horizon", "n_rebal", "gross_ann", "net_ann", "sharpe_gross", "sharpe_net", "turnover_2leg"]]
        .to_string(index=False, float_format=lambda x: f"{x: .4f}")
    )

    print("\nIC 衰减（毛 IC，1/5/10/20 日）:")
    decay_rows = []
    for col in FACTOR_COLS:
        d = ic_decay(factors[["date", "ts_code", col]], prices, config.HORIZONS)
        decay_rows.append(d.assign(factor=col))
    decay = pd.concat(decay_rows, ignore_index=True)
    print(
        decay[["factor", "horizon", "n_days", "ic_mean", "icir", "ic_t"]]
        .to_string(index=False, float_format=lambda x: f"{x: .4f}")
    )

    print(f"\n分年子样本（{H} 日 IC 均值 / t 值）:")
    sub_rows = []
    for col in FACTOR_COLS:
        fac, rets = make_daily_panel(factors[["date", "ts_code", col]], prices, horizon=H)
        ic = ic_by_date(fac, rets)
        sub_rows.append(ic_by_year(ic).assign(factor=col))
    sub = pd.concat(sub_rows, ignore_index=True)
    print(
        sub[["factor", "year", "n_days", "ic_mean", "icir", "ic_t"]]
        .to_string(index=False, float_format=lambda x: f"{x: .4f}")
    )

    noind_path = DATA_DIR / "factors_clean_noind.parquet"
    if noind_path.exists():
        clean_noind = pd.read_parquet(noind_path)
        print(f"\n行业中性化敏感性（{H} 日，有 vs 无行业）:")
        sens = industry_sensitivity(factors, clean_noind, prices, horizon=H)
        print(sens.to_string(index=False, float_format=lambda x: f"{x: .4f}"))

    print("\n画图 →", PLOTS_DIR)
    for col in FACTOR_COLS:
        one = factors[["date", "ts_code", col]]
        fac_h, rets_h = make_daily_panel(one, prices, horizon=H)
        fac_1, rets_1 = make_daily_panel(one, prices, horizon=1)
        plot_ic(ic_by_date(fac_h, rets_h), factor_name=col)
        plot_layer_backtest(fac_1, rets_1, factor_name=col)

    print("\n核对提示：")
    print(f"- 主口径 = {H} 日持有、每 {H} 日调仓（非重叠）；IC 为 {H} 日 RankIC。")
    print("- 持有期选择看「净夏普随持有期」表：净夏普最高的一行即推荐持有期。")
    print("- 净值图为 1 日毛收益（参考）；扣费与持有期见上面的表。")


if __name__ == "__main__":
    main()
