"""
my_data_prep.py — 精简版数据准备（第一段重写）

把本地已下载的 Tushare 表格，整理成与 Parsnip77 下游脚本同结构的两张表：
prices.parquet、meta.parquet。

输入（默认指向 tushare_data/stock_data_v1_.../）
----
- daily.parquet       : 日线，至少含 ts_code, trade_date, open, high, low, close, vol
- adj_factor.parquet  : 复权因子（与日线按 ts_code+trade_date 对齐）
- daily_basic.parquet : 每日估值/换手/市值等
- stock_basic.parquet : 股票列表，用其中的 industry 当行业名

输出（默认写到 factor_lite/data/）
----
- prices.parquet : 平铺列，无行索引；钥匙列为 trade_date, ts_code
- meta.parquet   : 同上钥匙 + industry + 15 个基本面列

关键假设
----
- trade_date 最终统一成 8 位字符串，例如 "20180102"
- prices 里的价是未复权原始价；复权留给以后算因子时再用 adj_factor
- 行业来自 stock_basic 的「当前这份名单」，同一股票所有历史日期共用同一行业

已知局限
----
- 行业是下载当日的快照，不是历史上每一天真实所属行业（会有少量错位）
- tradable 五条规则：停牌(vol=0)/退市(close 空或 0)/涨跌停/ST/新股(<180 天)；
  ST 用 stock_basic.name 当前快照近似，非历史 ST 状态
- 未限制为沪深300成分；默认导出本地 daily 日期窗口内的全部 A 股日线
- amount（成交额，千元）写入 prices，供因子计算使用（分红送股稳健）
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import DATA_DIR as OUT_DIR
from config import END_DATE, IPO_MIN_DAYS, LIMIT_PCT, RAW_DIR, START_DATE, ST_NAME_RE

ROOT = Path(__file__).resolve().parent

# 仓库 meta 里那 15 个每日资料列（名字必须一致，方便以后对接清洗模块）
META_BASIC_COLS = [
    "turnover_rate",
    "turnover_rate_f",
    "volume_ratio",
    "pe",
    "pe_ttm",
    "pb",
    "ps",
    "ps_ttm",
    "dv_ratio",
    "dv_ttm",
    "total_share",
    "float_share",
    "free_share",
    "total_mv",
    "circ_mv",
]


def _as_yyyymmdd(series: pd.Series) -> pd.Series:
    """把日期列统一成 8 位字符串。

    为什么：仓库全程用 '20190102' 这种格式做合并键；
    若混进 datetime 或 '2019-01-02'，后面 join 会对不上。
    """
    s = series.astype(str).str.replace(r"\D", "", regex=True).str[:8]
    return s


def load_daily(path: Path) -> pd.DataFrame:
    """读取日线，并只留下 prices 需要的价量列（含成交额 amount）。"""
    df = pd.read_parquet(path)
    need = ["ts_code", "trade_date", "open", "high", "low", "close", "vol", "amount", "pct_chg"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"daily 缺少列: {missing}")

    out = df[need].copy()
    out["trade_date"] = _as_yyyymmdd(out["trade_date"])

    # 仓库 prices 列名是 volume，不是 Tushare 的 vol
    out = out.rename(columns={"vol": "volume"})
    return out


def load_adj_factor(path: Path) -> pd.DataFrame:
    """读取复权因子。对应仓库 prices 里的 adj_factor 列。"""
    df = pd.read_parquet(path)
    need = ["ts_code", "trade_date", "adj_factor"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"adj_factor 缺少列: {missing}")

    out = df[need].copy()
    out["trade_date"] = _as_yyyymmdd(out["trade_date"])
    return out


def load_daily_basic(path: Path) -> pd.DataFrame:
    """读取每日资料，作为 meta 的数值部分。"""
    df = pd.read_parquet(path)
    need = ["ts_code", "trade_date"] + META_BASIC_COLS
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"daily_basic 缺少列: {missing}")

    out = df[need].copy()
    out["trade_date"] = _as_yyyymmdd(out["trade_date"])
    return out


def load_stock_meta(path: Path) -> pd.DataFrame:
    """从 stock_basic 得到 股票静态信息：industry / list_date / name。

    对应仓库 meta 的 industry 列，外加 list_date（新股过滤）与 name（ST 识别）。
    局限：这是名单快照，不是历史时点行业，也不是历史 ST 状态。
    """
    df = pd.read_parquet(path, columns=["ts_code", "industry", "list_date", "name"])
    # 同一代码若有多行，保留最后一行
    return df.drop_duplicates(subset=["ts_code"], keep="last").reset_index(drop=True)


def compute_tradable(prices: pd.DataFrame, stock_meta: pd.DataFrame) -> pd.Series:
    """五条可交易规则，True = 可交易（对齐上游 _compute_tradable）。

    1. 停牌   —— volume == 0
    2. 退市   —— close NaN 或 0
    3. 涨跌停 —— pct_chg.abs() > LIMIT_PCT 且收盘贴住当日 high 或 low
    4. ST     —— 名称以 ST/*ST 开头（当前快照名）
    5. 新股   —— 上市不足 IPO_MIN_DAYS 个日历日
    """
    close = prices["close"]
    high = prices["high"]
    low = prices["low"]

    suspended = prices["volume"] == 0
    delisted = close.isna() | (close == 0)

    large_move = prices["pct_chg"].abs() > LIMIT_PCT
    at_high = (high - close).abs() <= high.abs() * 1e-4
    at_low = (close - low).abs() <= low.abs() * 1e-4
    limit_hit = large_move & (at_high | at_low)

    meta = stock_meta.set_index("ts_code")
    name = prices["ts_code"].map(meta["name"])
    is_st = name.astype(str).str.match(ST_NAME_RE, na=False)

    list_date = prices["ts_code"].map(meta["list_date"])
    td = pd.to_datetime(prices["trade_date"].astype(str), format="%Y%m%d", errors="coerce")
    ld = pd.to_datetime(list_date.astype(str), format="%Y%m%d", errors="coerce")
    age_days = (td - ld).dt.days
    is_new = (age_days < IPO_MIN_DAYS).fillna(False)

    not_tradable = suspended | delisted | limit_hit | is_st | is_new
    return ~not_tradable


def filter_date_range(df: pd.DataFrame, start: str | None, end: str | None) -> pd.DataFrame:
    """按字符串日期过滤。为什么用字符串比较：格式已统一为 YYYYMMDD，字典序=时间序。"""
    out = df
    if start is not None:
        out = out[out["trade_date"] >= start]
    if end is not None:
        out = out[out["trade_date"] <= end]
    return out


def build_prices(daily: pd.DataFrame, adj: pd.DataFrame, stock_meta: pd.DataFrame) -> pd.DataFrame:
    """拼出与 Parsnip77 同结构的 prices 表。"""
    # 左连接：以有行情的行为准；缺复权因子时 adj_factor 为空，后面算因子时再处理
    prices = daily.merge(adj, on=["ts_code", "trade_date"], how="left")

    # 可交易标记：停牌/退市/涨跌停/ST/新股 五条规则
    prices["tradable"] = compute_tradable(prices, stock_meta)

    # 列顺序与仓库导出保持一致，方便肉眼对照
    cols = [
        "trade_date",
        "ts_code",
        "open",
        "high",
        "low",
        "close",
        "volume",  # 对应仓库 prices.volume（由 Tushare vol 改名）
        "amount",  # 成交额（千元）；因子量改用它，分红送股稳健
        "adj_factor",  # 对应仓库 prices.adj_factor
        "tradable",  # 对应仓库 prices.tradable
    ]
    return prices[cols]


def hfq_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """后复权价格：open/high/low/close 乘以 adj_factor，返回副本。

    为什么：分红送股会在原始价上留假跳空，因子和收益都用后复权价才能消除。
    adj_factor 缺失的行，四个价列置 NaN（下游会自然丢弃）。
    非价列（amount/volume/tradable）原样保留。
    """
    out = prices.copy()
    for col in ["open", "high", "low", "close"]:
        out[col] = out[col] * out["adj_factor"]
    return out


def build_meta(basic: pd.DataFrame, stock_meta: pd.DataFrame) -> pd.DataFrame:
    """拼出与 Parsnip77 同结构的 meta 表。"""
    meta = basic.copy()
    industry = stock_meta.set_index("ts_code")["industry"]
    # 把静态行业贴到每一天每一只股票上 → 仓库 meta.industry
    meta["industry"] = meta["ts_code"].map(industry)
    # 没有行业名时标成「其他」，避免后面做行业处理时全是空
    meta["industry"] = meta["industry"].fillna("其他")

    cols = ["trade_date", "ts_code", "industry"] + META_BASIC_COLS
    return meta[cols]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("读取本地 Tushare 文件...")
    daily = load_daily(RAW_DIR / "daily.parquet")
    adj = load_adj_factor(RAW_DIR / "adj_factor.parquet")
    basic = load_daily_basic(RAW_DIR / "daily_basic.parquet")
    stock_meta = load_stock_meta(RAW_DIR / "stock_basic.parquet")

    print("按日期窗口过滤...")
    daily = filter_date_range(daily, START_DATE, END_DATE)
    adj = filter_date_range(adj, START_DATE, END_DATE)
    basic = filter_date_range(basic, START_DATE, END_DATE)

    print("组装 prices / meta...")
    prices = build_prices(daily, adj, stock_meta)
    meta = build_meta(basic, stock_meta)

    prices_path = OUT_DIR / "prices.parquet"
    meta_path = OUT_DIR / "meta.parquet"
    # index=False：与仓库一致，钥匙留在列里，不写行索引
    prices.to_parquet(prices_path, index=False)
    meta.to_parquet(meta_path, index=False)

    # ----- 跑完立刻打印核对信息（你应重点看这几行）-----
    print("\n===== 验证信息 =====")
    print(f"prices -> {prices_path}")
    print(f"  shape     : {prices.shape}")
    print(f"  columns   : {prices.columns.tolist()}")
    print(f"  date range: {prices['trade_date'].min()} -> {prices['trade_date'].max()}")
    print(f"  tradable% : {prices['tradable'].mean() * 100:.2f}%")
    print(f"  adj 缺失% : {prices['adj_factor'].isna().mean() * 100:.2f}%")

    print(f"\nmeta   -> {meta_path}")
    print(f"  shape     : {meta.shape}")
    print(f"  columns   : {meta.columns.tolist()}")
    print(f"  date range: {meta['trade_date'].min()} -> {meta['trade_date'].max()}")
    print(f"  industry 样例: {meta['industry'].dropna().unique()[:8].tolist()}")
    print(f"  industry 空值%: {meta['industry'].isna().mean() * 100:.2f}%")
    print("====================\n")


if __name__ == "__main__":
    main()
