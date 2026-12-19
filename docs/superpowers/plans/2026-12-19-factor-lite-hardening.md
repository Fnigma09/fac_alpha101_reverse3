# factor_lite 加固（8 项）Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把 factor_lite 的日频因子流水线从「能跑出漂亮数」升级为「面试可辩护」——复权、可交易过滤、市值中性化、扣费、合成对比、IC 显著性/衰减/子样本、行业前视敏感性、参数集中与研究报告化，全部落地并复跑一致。

**Architecture:** 沿用现有 5 文件扁平结构（data_prep → factors → preprocess → evaluate → combine），新增 `config.py` 集中参数。复权统一为后复权 `P_hfq = P_raw × adj_factor`，在 `my_data_prep.hfq_prices()` 一处实现，因子与收益两端共用；成交量在因子中改用 `amount`（成交额，千元，分红送股稳健）。评估端消费 `tradable`、按组换手扣费、给 IC 的 NW t 值与衰减/子样本，合成端给相关矩阵与三种合成对比。

**Tech Stack:** Python 3.9 (`/d/anaconda3/envs/mzmQ/python.exe`)，pandas 2.2.3、numpy 1.26.4、scipy 1.15.3、matplotlib、pyarrow。无 pytest（测试用纯 `assert` 脚本，`python tests/test_x.py` 跑）。

**Spec:** 用户本条消息中的 8 条提示词（按依赖顺序），无独立 spec 文件。

## Global Constraints

- 解释器：`/d/anaconda3/envs/mzmQ/python.exe`；测试不依赖 pytest。
- 复权：后复权 `hfq_price = raw_price × adj_factor`（对应 `Parsnip77/src/alphas.py` 的 `adj_type='backward'`）。`adj_factor` 缺失 → 该行 hfq 价为 NaN。
- `amount` 单位千元；三因子只用到它的符号/相关性，尺度不变，无需换算。
- tradable 规则（对齐 `Parsnip77/data_preparation_main.py::_compute_tradable`）：① 停牌 `volume==0`；② 退市 `close` NaN 或 0；③ 涨跌停 `pct_chg.abs() > 9.5`（百分比单位）且收盘贴住当日 high 或 low；④ ST `name` 匹配 `^\*?ST`（当前快照名，无历史 stock_st 表，见 README 局限）；⑤ 新股 `(trade_date − list_date) < 180` 个日历日。
- 中性化：`log_mv = log(total_mv.clip(lower=1e-10))` + 行业哑变量（drop_first），截距 + lstsq，残差；缺行业或 log_mv 的行 → NaN（不填 0）。
- 成本：默认往返 `COST_ROUND_TRIP_BPS = 10.0`（0.1%）；净多空日收益 `r_net = r_gross − τ_t × bps / 1e4`；τ_t = 0.5×(G5 换手 + G1 换手)，单腿换手 = 1 − |G_t ∩ G_{t−1}| / |G_t|；敏感性网格 `[0, 5, 10, 20]` bps。
- IC：每日截面 Spearman，截面 < 20 只丢弃；NW t 值滞后 `int(4*(T/100)**(2/9))`（至少 1）；持有期衰减 `[1, 5, 10, 20]`。
- 合成：滚动 IC 加权窗口 `ROLL_DAYS=252`（`shift(1)` 防前视）；等权 = 三因子简单平均（均已 z-score）；滚动 OLS 窗口 `252`、`orthogonalize=False`。
- 分层：`n_groups=5`，等权，多空 = G5 − G1。

## Review Focus

1. `adj_factor` 缺失/断档时 hfq 收益与因子必须为 NaN 被丢弃，而非静默当 0（分红送股假跳空是本次要消灭的）。→ Task 1 `test_hfq`。
2. 中性化缺 `industry` 或 `log_mv` 的行必须留在 NaN，不得进入回归或填 0。→ Task 2 `test_neutralize`。
3. 滚动 IC 权重与滚动 OLS 系数只能用 `t−1` 及更早数据，不得用到当天 IC/收益（前视）。→ Task 5 `test_composite`。
4. 换手/成本：首个交易日的 τ 无前一日可对比，必须为 NaN 或 0；净收益不得大于毛收益。→ Task 4 `test_turnover_cost`。
5. 非可交易（涨跌停/ST/新股/停牌）必须真的从评估样本里消失，且各持有期的 fwd 收益要用 `close_{t+h}`。→ Task 3 `test_tradable` + Task 6 `test_ic_stats`。

---

## File Structure

| 文件 | 职责 | 变更 |
|------|------|------|
| `config.py` | 全部参数唯一出处 | 新建（Task 1 建、Task 8 收口） |
| `my_data_prep.py` | 读 Tushare → prices/meta；hfq 助手；tradable 规则 | 改 |
| `my_factors.py` | 三因子（输入改 hfq 价 + amount） | 改 |
| `my_preprocess.py` | 生成 raw、清洗（去极值→z→市值+行业中性化）；行业敏感性双输出 | 改 |
| `my_evaluate.py` | fwd 收益(hfq)、IC/分层/回测；tradable 消费；换手+成本；IC t值/衰减/子样本；行业敏感性对比 | 改 |
| `my_combine.py` | 相关矩阵 + 三种合成对比 + gross/net | 改 |
| `README.md` | 研究报告化 | 重写（Task 8） |
| `docs/CODE_MAP.md` | 调用树同步 | 改（Task 8） |
| `tests/test_hfq.py` 等 | 纯 assert 单测 | 新建 |

数据流不变：`my_data_prep` → `my_preprocess`(内部 `my_factors`) → `my_evaluate` / `my_combine`。

---

### Task 1: config.py + 后复权/成交额（复权修复）

**Files:**
- Create: `config.py`, `tests/test_hfq.py`
- Modify: `my_data_prep.py`, `my_factors.py`, `my_evaluate.py`, `my_preprocess.py`

**Interfaces:**
- Produces:
  - `config.py` 常量：`PYTHON`(说明用)、`RAW_DIR`、`DATA_DIR`、`PLOTS_DIR`、`START_DATE="20190101"`、`END_DATE="20231231"`、`FACTOR_COLS=["alpha6","alpha12","alpha23"]`、`TRADING_DAYS=252`、`MAD_LIMITS=3.0`、`MAD_SCALE=1.4826`、`NEUTRALIZE_MKT_CAP=True`、`NEUTRALIZE_INDUSTRY=True`、`IPO_MIN_DAYS=180`、`LIMIT_PCT=9.5`、`ST_NAME_RE=r"^\*?ST"`、`COST_ROUND_TRIP_BPS=10.0`、`COST_SENSITIVITY_GRID=[0,5,10,20]`、`N_GROUPS=5`、`HORIZONS=[1,5,10,20]`、`MIN_CROSS_SECTION=20`、`ROLL_DAYS=252`、`OLS_WINDOW=252`。
  - `my_data_prep.hfq_prices(prices: pd.DataFrame) -> pd.DataFrame`：返回副本，`open/high/low/close = × adj_factor`；`adj_factor` NaN 的行对应价列置 NaN；保留 `amount/volume/tradable`。
  - `my_factors.calc_alpha6/12/23(df)`：列要求改为 hfq 价 + `amount`。
- Consumes: 现有 `load_daily`（加 `amount` 列）、`build_prices`（加 `amount` 列）。

- [ ] **Step 1: 写失败测试** `tests/test_hfq.py`：合成一个含除权日的 df（`adj_factor` 在除权日从 1.0 → 2.0），断言 `hfq_prices` 后 `close_hfq = close × adj_factor`、`close_hfq/close_hfq.shift(-1) - 1` 与原始 `close` 的收益在除权日不同（假跳空被消除）；`adj_factor=NaN` 的行 hfq 价为 NaN。
- [ ] **Step 2: 跑测试确认失败** `python tests/test_hfq.py` → `hfq_prices` 未定义。
- [ ] **Step 3: 实现** `config.py`（全量参数）；`my_data_prep`：`load_daily` 增加 `amount` 到 need 列表，`build_prices` 输出加 `amount` 列，新增 `hfq_prices`；`my_factors`：`_require_sorted_columns` 与三函数改用 `open/high/low/close/amount`（`alpha6`=`-corr(open,amount,10)`，`alpha12`=`sign(delta(amount,1))*(-delta(close,1))`，`alpha23` 用 `high`）；`my_preprocess.build_factors_raw_from_prices` 先 `hfq_prices` 再算因子、不再把 `volume→vol`；`my_evaluate.make_daily_panel` 先 `hfq_prices` 再算 `fwd_ret`。
- [ ] **Step 4: 跑测试确认通过** `python tests/test_hfq.py` → 全 PASS；再 `python my_preprocess.py` 冒烟确认 raw 可生成。
- [ ] **Step 5: 提交**（提交需用户确认，见文末）`git add config.py my_data_prep.py my_factors.py my_preprocess.py my_evaluate.py tests/test_hfq.py && git commit -m "hqf 复权 + amount + config.py 参数集中"`。

---

### Task 2: 市值中性化（log 市值 + 行业哑变量）

**Files:**
- Create: `tests/test_neutralize.py`
- Modify: `my_preprocess.py`

**Interfaces:**
- Consumes: `config.NEUTRALIZE_MKT_CAP`, `config.NEUTRALIZE_INDUSTRY`。
- Produces:
  - `my_preprocess.attach_meta(factors, meta) -> pd.DataFrame`（替代 `attach_industry`）：贴 `industry` + `log_mv`（`log(total_mv.clip(1e-10))`）。
  - `my_preprocess.neutralize(df, factor_col, *, industry_col="industry", log_mv_col="log_mv", date_col="date", use_industry=True, use_mktcap=True) -> pd.Series`：设计矩阵 = 截距 + (`log_mv` 若 use_mktcap) + (行业哑变量若 use_industry)。
  - `my_preprocess.process_factors(raw, meta, *, neutralize_mktcap=True, neutralize_industry=True) -> pd.DataFrame`。

- [ ] **Step 1: 写失败测试** `tests/test_neutralize.py`：构造某日因子与 `total_mv` 强相关（如 factor=log_mv）、行业无关的合成截面，断言 `use_mktcap=True` 后残差与 log_mv 的截面相关≈0 且残差均值≈0；断言缺行业或缺 log_mv 的行残差为 NaN；断言 `use_mktcap=False, use_industry=False` 时残差≈原值。
- [ ] **Step 2: 跑测试确认失败** `python tests/test_neutralize.py` → `attach_meta`/新签名不存在。
- [ ] **Step 3: 实现** 按 Interfaces 改 `attach_meta`、`neutralize`（把 log_mv 并入设计矩阵，`drop_first` 行业哑变量 + 截距 + log_mv 一起 lstsq）、`process_factors` 传参；`_verify` 同步改用 `attach_meta`。
- [ ] **Step 4: 跑测试确认通过** `python tests/test_neutralize.py` → 全 PASS。
- [ ] **Step 5: 提交** `git add my_preprocess.py tests/test_neutralize.py && git commit -m "中性化加 log 总市值 + 行业哑变量，对齐 FactorCleaner"`。

---

### Task 3: 可交易过滤（停牌/涨跌停/ST/新股）+ 评估消费

**Files:**
- Create: `tests/test_tradable.py`
- Modify: `my_data_prep.py`, `my_evaluate.py`

**Interfaces:**
- Consumes: `config.IPO_MIN_DAYS`, `config.LIMIT_PCT`, `config.ST_NAME_RE`。
- Produces:
  - `my_data_prep.load_stock_meta(path) -> pd.DataFrame`（列 `ts_code/industry/list_date/name`；替代 `load_industry_map`，后者可保留薄包装或删除）。
  - `my_data_prep.compute_tradable(prices: pd.DataFrame, stock_meta: pd.DataFrame) -> pd.Series[bool]`（按 Global Constraints 五条规则，True=tradable）。
  - `my_evaluate.make_daily_panel(factors_df, prices_df)`：先 `px = px[px["tradable"]]` 再算 fwd_ret，使收益表只含可交易行。

- [ ] **Step 1: 写失败测试** `tests/test_tradable.py`：构造含「vol=0」「close=0」「pct_chg=10 且 close=high」「name=*STxx」「list_date 距今 <180 天」的行各一条，断言 `compute_tradable` 对它们返回 False；正常行返回 True。
- [ ] **Step 2: 跑测试确认失败** `python tests/test_tradable.py` → 函数未定义。
- [ ] **Step 3: 实现** `my_data_prep`：`load_daily` 加 `pct_chg`；`load_stock_meta` 读 `stock_basic` 的 `ts_code/industry/list_date/name`；`compute_tradable` 按五条规则实现（涨跌停用 `pct_chg.abs()>LIMIT_PCT` 且贴 high/low；ST 用 `name.str.match(ST_NAME_RE)`；新股用 `list_date` 差 <180 天）；`build_prices` 改用 `compute_tradable`。`my_evaluate.make_daily_panel` 消费 `tradable`。`my_preprocess` 生成 raw 仍用全量（tradable 在评估端过滤）。
- [ ] **Step 4: 跑测试确认通过** `python tests/test_tradable.py` → 全 PASS。
- [ ] **Step 5: 提交** `git add my_data_prep.py my_evaluate.py tests/test_tradable.py && git commit -m "tradable 升级为停牌/涨跌停/ST/新股过滤，评估真正消费"`。

---

### Task 4: 换手 + 手续费（gross vs net + 敏感性）

**Files:**
- Create: `tests/test_turnover_cost.py`
- Modify: `my_evaluate.py`, `my_combine.py`

**Interfaces:**
- Consumes: `config.COST_ROUND_TRIP_BPS`, `config.COST_SENSITIVITY_GRID`, `config.N_GROUPS`。
- Produces:
  - `my_evaluate.group_membership(factors_df, returns_df, n_groups=5) -> dict[str, set]`：返回 `{date: {g: set(ts_code)}}` 或等价结构。
  - `my_evaluate.daily_turnover(factors_df, returns_df, n_groups=5) -> pd.Series`：索引 date，值 τ_t（首个交易日 NaN）。
  - `my_evaluate.apply_cost(panel: pd.DataFrame, turnover: pd.Series, cost_bps: float) -> pd.DataFrame`：加 `ls_net` 列。
  - `my_evaluate.cost_sensitivity(factors_df, returns_df, cost_grid=config.COST_SENSITIVITY_GRID) -> pd.DataFrame`：行 = bps，列 = `ls_ann_net / sharpe_net / mean_turnover`。
  - `my_evaluate.evaluate_factor(name, factors_df, returns_df) -> dict`（从 `my_combine.evaluate_one` 提升至此，或保留在 combine 并扩展）：加 `ls_ann_gross/ls_ann_net/sharpe_gross/sharpe_net/mean_turnover`。

- [ ] **Step 1: 写失败测试** `tests/test_turnover_cost.py`：构造相邻两日分组各 4 只、次日换掉 1 只，断言单腿换手=0.25、τ=0.25；`apply_cost` 后 `ls_net = ls − 0.25*10/1e4`；首日 τ 为 NaN 且该日 `ls_net` 为 NaN；net 恒 ≤ gross。
- [ ] **Step 2: 跑测试确认失败** `python tests/test_turnover_cost.py` → 函数未定义。
- [ ] **Step 3: 实现** 在 `my_evaluate` 实现 `group_membership/daily_turnover/apply_cost/cost_sensitivity`；`layer_backtest` 增加 gross/net 输出；`my_combine` 打印 gross vs net + 成本敏感性表。
- [ ] **Step 4: 跑测试确认通过** `python tests/test_turnover_cost.py` → 全 PASS。
- [ ] **Step 5: 提交** `git add my_evaluate.py my_combine.py tests/test_turnover_cost.py && git commit -m "日换手 + 0.1% 往返成本，gross vs net + 敏感性表"`。

---

### Task 5: 因子相关性 + 三种合成对比

**Files:**
- Create: `tests/test_composite.py`
- Modify: `my_combine.py`

**Interfaces:**
- Consumes: `config.FACTOR_COLS`, `config.ROLL_DAYS`, `config.OLS_WINDOW`；`my_evaluate` 的 IC/分层/evaluate_factor。
- Produces:
  - `my_combine.factor_corr_matrix(day_fac, factor_cols) -> pd.DataFrame`：每日截面 Spearman 相关矩阵，跨日平均（3×3）。
  - `my_combine.equal_weight_composite(day_fac) -> pd.DataFrame`：`composite = 三因子均值`，返回 `[date, ts_code, composite]`。
  - `my_combine.rolling_ols_composite(day_fac, returns_df, window=config.OLS_WINDOW) -> pd.DataFrame`：每预测日 t 用 `[t-window, t-1]` 的 `[三因子]` 对 `fwd_ret` 做 lstsq，得 beta，今日分数 = X_t @ beta，截面 z-score；返回 `[date, ts_code, composite]`。

- [ ] **Step 1: 写失败测试** `tests/test_composite.py`：① 相关矩阵对称、对角=1；两因子构造为线性相关时 |ρ|≈1。② `equal_weight_composite` 对某日返回 `composite = mean`。③ `rolling_ols_composite` 用合成数据验证「只用 t-1 及更早」：把某日收益改成极端值，断言该日前一天的系数不受影响（前视检查）；首 window 日内无输出。
- [ ] **Step 2: 跑测试确认失败** `python tests/test_composite.py` → 函数未定义。
- [ ] **Step 3: 实现** `my_combine` 加上述三函数；`main` 先打印相关矩阵，再对 `rolling_ic_weights`（已有）、等权、滚动 OLS 三个 composite 各跑 `evaluate_factor`，打印三行对比表。
- [ ] **Step 4: 跑测试确认通过** `python tests/test_composite.py` → 全 PASS。
- [ ] **Step 5: 提交** `git add my_combine.py tests/test_composite.py && git commit -m "三因子相关矩阵 + IC加权/等权/滚动OLS 三种合成对比"`。

---

### Task 6: IC 显著性 / 衰减 / 子样本

**Files:**
- Create: `tests/test_ic_stats.py`
- Modify: `my_evaluate.py`

**Interfaces:**
- Consumes: `config.HORIZONS`, `config.MIN_CROSS_SECTION`。
- Produces:
  - `my_evaluate.ic_tstat(ic: pd.Series, nw_lags: int | None = None) -> float`：NW t 值（公式见 Global Constraints）。
  - `my_evaluate.make_daily_panel(factors_df, prices_df, horizon=1)`：加 `horizon` 参数，`fwd_ret = close_{t+h}/close_t − 1`（hfq）。
  - `my_evaluate.ic_decay(factors_df, prices_df, horizons=config.HORIZONS) -> pd.DataFrame`：行 = horizon，列 = `ic_mean / icir / n_days`。
  - `my_evaluate.ic_by_year(ic: pd.Series) -> pd.DataFrame`：行 = 年份，列 = `n_days / ic_mean / icir / ic_t`。
  - `calc_ic` 输出加 `ic_t`。

- [ ] **Step 1: 写失败测试** `tests/test_ic_stats.py`：① 对常正 IC 序列 `ic_tstat` 应大且正、对白噪声 IC 应接近 0（|t|<2）；② `ic_decay` 对 horizon=1 与 `calc_ic` 的 ic_mean 一致；③ `ic_by_year` 对跨两年序列返回两行且年份正确。
- [ ] **Step 2: 跑测试确认失败** `python tests/test_ic_stats.py` → 函数未定义。
- [ ] **Step 3: 实现** `my_evaluate` 实现 `ic_tstat`（手写 NW：`var = (γ0 + 2Σ_{j=1..L}(1−j/(L+1))γ_j)/T`，`t = mean/sqrt(var)`）、`make_daily_panel(horizon)`、`ic_decay`、`ic_by_year`；`calc_ic` 加 `ic_t`；`summary`/`main` 打印 t 值、衰减表、分年表。
- [ ] **Step 4: 跑测试确认通过** `python tests/test_ic_stats.py` → 全 PASS。
- [ ] **Step 5: 提交** `git add my_evaluate.py tests/test_ic_stats.py && git commit -m "IC NW t值 + 1/5/10/20 日衰减 + 分年子样本"`。

---

### Task 7: 行业前视敏感性（有/无行业中性化对照）

**Files:**
- Modify: `my_preprocess.py`, `my_evaluate.py`

**Interfaces:**
- Consumes: `config.NEUTRALIZE_INDUSTRY`。
- Produces:
  - `my_preprocess.main`：写 `factors_clean.parquet`（市值+行业）与 `factors_clean_noind.parquet`（仅市值、`use_industry=False`）。
  - `my_evaluate.industry_sensitivity(clean_with, clean_without, prices) -> pd.DataFrame`：对每因子输出两套 `ic_mean/icir/ls_ann` 及差值 Δ，打印对照表。

- [ ] **Step 1: 写失败测试** 无独立单测（集成式）；用 `process_factors(..., neutralize_industry=False)` 的产物与 True 版做差，断言同一股票两版因子值不同（行业确有偏置）。→ 放到 `tests/test_neutralize.py` 追加一条断言。
- [ ] **Step 2: 跑测试确认失败** `python tests/test_neutralize.py` → 新断言失败。
- [ ] **Step 3: 实现** `my_preprocess.main` 双输出；`my_evaluate.industry_sensitivity` 对照函数并在 `main` 调用。
- [ ] **Step 4: 跑测试确认通过** `python tests/test_neutralize.py` → 全 PASS。
- [ ] **Step 5: 提交** `git add my_preprocess.py my_evaluate.py tests/test_neutralize.py && git commit -m "行业中性化有/无对照，量化行业快照敏感性"`。

---

### Task 8: 参数收口 + README 报告化 + CODE_MAP + 终跑

**Files:**
- Modify: `config.py`, `README.md`, `docs/CODE_MAP.md`

**Interfaces:** 无新函数；保证业务文件零硬编码参数（除 `main` 里读 config）。

- [ ] **Step 1: 参数 sweep** `grep -nE "START_DATE|END_DATE|252|5|0\.1|9\.5|180|1\.4826|3\.0" my_*.py`，确认数值均来自 `config`，残留的常量改为引用 config。
- [ ] **Step 2: 重写 `README.md`** 研究报告结构：摘要（一段结论 + 关键数字表）→ 数据与样本（hfq、tradable、行业快照局限）→ 方法（因子定义、清洗/中性化、成本模型、合成）→ 结果（IC 与 t 值、衰减、相关矩阵、三合成对比、gross vs net + 成本敏感性、行业敏感性、分年稳健性）→ 归因与局限（诚实交代 ST 快照、行业快照、日频满换手成本敏感）→ 复跑说明（解释器路径、四步命令）。
- [ ] **Step 3: 更新 `docs/CODE_MAP.md`** 调用树与新增函数/文件（config、tests、双输出）。
- [ ] **Step 4: 终跑（从零复跑，保证数字一致）** 用 `/d/anaconda3/envs/mzmQ/python.exe`：删除 `data/factors_raw.parquet`、`data/factors_clean.parquet`、`data/factors_clean_noind.parquet`（保留 `prices/meta` 或整体重跑 `my_data_prep.py`）→ `python my_data_prep.py` → `python my_preprocess.py` → `python my_evaluate.py` → `python my_combine.py`；把输出数字回填 README，确保 README 表与脚本输出一致。
- [ ] **Step 5: 全量测试** `python tests/test_hfq.py && python tests/test_neutralize.py && python tests/test_tradable.py && python tests/test_turnover_cost.py && python tests/test_composite.py && python tests/test_ic_stats.py` 全 PASS。
- [ ] **Step 6: 提交** `git add -A && git commit -m "参数收口 + README 研究报告化 + CODE_MAP 同步 + 终跑数字一致"`。

---

## Execution Handoff 说明

- 提交步骤（每任务 Step 5）默认**不自动执行**——本仓库是 git 仓库但用户未要求提交；执行时先征询是否要我提交，否则仅保留工作区改动。
- ST 过滤因本地无 `stock_st`/`namechange` 历史表，采用 `stock_basic.name` 当前快照 `^\*?ST` 近似，已在 README「局限」与 plan 中明示；如你有 Tushare 权限可后续换成 `stock_st` API。
