# 代码地图（调用关系）

看代码时先看这一页，再进具体函数。  
**调用树**：从上往下表示「谁调用谁」。上面是入口，下面是被叫去干活的函数。

名词：

- **入口**：你在终端直接运行的那个文件，一般是 `main()`。
- **调用**：A 函数里写了 `B(...)`，就是 A 调用 B。
- **config.py**：全部参数的唯一出处；业务代码不硬编码数值。

四个脚本**没有互相自动串起来**。你要按顺序自己跑：先数据，再预处理（预处理内部会去调因子函数），再评估，最后合成。

---

## 现在有哪些文件

| 文件 | 你什么时候跑 | 读入 | 写出 |
|------|----------------|------|------|
| `config.py` | 不跑 | — | —（只被 import） |
| `my_data_prep.py` | 第一步 | `tushare_data/...` 的 daily、adj_factor、daily_basic、stock_basic | `data/prices.parquet`（含 amount/tradable）、`data/meta.parquet` |
| `my_factors.py` | 一般不单独跑 | 一只股票的后复权日线（列含 `amount`） | 三个因子的 Series |
| `my_preprocess.py` | 第二步 | `prices`（无 raw 时）、`meta` | `data/factors_raw.parquet`、`factors_clean.parquet`、`factors_clean_noind.parquet` |
| `my_evaluate.py` | 第三步 | `factors_clean`、`factors_clean_noind`、`prices` | 打印各表；`plots/*_ic.png`、`*_backtest.png` |
| `my_combine.py` | 第四步 | `factors_clean`、`prices` | 相关矩阵 + 三合成对比 + 成本敏感性；`plots/composite_*.png` |
| `tests/*.py` | 随时 | — | 纯 assert 测试，`python tests/test_x.py` |

`my_preprocess.py` 会 `import` `my_factors.py` 的三个计算函数；`my_evaluate.py` 与 `my_preprocess.py` 会 `import` `my_data_prep.hfq_prices`。

---

## 1. `my_data_prep.py`

```text
main()
├── load_daily()            读日线（vol→volume，含 amount、pct_chg）
├── load_adj_factor()       读复权因子
├── load_daily_basic()      读每日资料（换手、市值等 15 列）
├── load_stock_meta()       股票静态信息：industry / list_date / name
├── filter_date_range()     按 START_DATE / END_DATE 裁切
├── build_prices()
│   └── compute_tradable()  五条规则：停牌/退市/涨跌停/ST/新股
├── build_meta()            贴 industry + 15 列
└── hfq_prices()            后复权：open/high/low/close × adj_factor（供下游调用）
```

建议阅读顺序：`main` → `build_prices` → `compute_tradable` → `hfq_prices`。

---

## 2. `my_factors.py`

没有 `main`。三个函数彼此不调用，输入是一只股票、已按日期排序的表，价格列须已后复权、量用 `amount`。

```text
calc_alpha6(df)   → -corr(open, amount, 10)
calc_alpha12(df)  → sign(Δamount,1) × (-Δclose,1)
calc_alpha23(df)  → high > mean(high,20) ? -Δ(high,2) : 0
```

---

## 3. `my_preprocess.py`

```text
main()
├── （若没有 factors_raw）build_factors_raw_from_prices()
│   ├── hfq_prices()         后复权
│   └── 每只股票调 calc_alpha6 / calc_alpha12 / calc_alpha23
├── process_factors(raw, meta, neutralize_mktcap, neutralize_industry)
│   ├── attach_meta()        贴 industry + log_mv
│   └── 对 alpha6、alpha12、alpha23 各做一遍：
│       ├── winsorize_mad_cs()      截面 MAD 去极值
│       ├── standardize_zscore_cs() 截面 z-score
│       └── neutralize()            截面 OLS：截距 + log_mv + 行业哑变量，取残差
├── 写 factors_clean.parquet（市值+行业中性化）
├── 写 factors_clean_noind.parquet（仅市值中性化，关闭行业）
└── _verify()               打印核对数字
```

建议阅读顺序：`main` → `process_factors` → `neutralize`。

---

## 4. `my_evaluate.py`

不改因子，只评估。**日频、持有 1 天、后复权、消费可交易、给 gross vs net**。

```text
main()
├── make_daily_panel(factors, prices, horizon=1)   hfq + tradable 过滤 → fwd_ret
├── summary()               alpha6/12/23 各跑一遍 IC + 分层
│   ├── calc_ic()           Spearman → ic_mean/icir/ic_t/ic_win_rate/n_days
│   │   └── ic_tstat()      Newey-West t 值
│   └── layer_backtest()    每日 5 组等权，年化
├── evaluate_factor()       IC + 分层 + gross vs net + 换手（供 main 和 my_combine 用）
│   ├── layer_daily()       分组的日收益面板
│   ├── daily_turnover()    L-S 日换手
│   │   └── group_membership()  每日 {组: 股票集合}
│   ├── apply_cost()        ls_net = ls − τ × bps
│   └── sharpe_mdd()        夏普 + 最大回撤
├── ic_decay()              1/5/10/20 日持有期 IC 衰减
├── ic_by_year()            分年 IC 均值/ICIR/t 值
├── industry_sensitivity()  有/无行业中性化对照
├── plot_ic()               日度 IC 柱 + 累计 IC
└── plot_layer_backtest()   G1…G5 + L-S 净值
```

读入：`factors_clean.parquet`、`factors_clean_noind.parquet`、`prices.parquet`。  
写出：打印表；图写到 `plots/`。

---

## 5. `my_combine.py`

在日频因子上合成，再调用 `my_evaluate.py` 的同一套评估。

```text
main()
├── factor_corr_matrix()      三因子截面 Spearman 相关矩阵（跨日平均）
├── ic_by_date()              三个因子各一条日度 RankIC
├── rolling_ic_weights()      过去 252 日 IC 均值 / |IC| 之和（shift(1)）
├── build_composite()         IC 加权 → composite
├── equal_weight_composite()  各因子截面 z-score 后取均值
├── rolling_ols_composite()   过去 252 日因子对 fwd_ret 滚动 OLS（切片，防前视）
├── evaluate_factor()         单因子 + 三种合成各一次（gross vs net）
├── cost_sensitivity()        不同往返 bps 的净多空年化/夏普
├── plot_ic()                 单因子 + composite 各一张 IC 图
└── plot_layer_backtest()     单因子 + composite 各一张净值图
```

读入：`factors_clean.parquet`、`prices.parquet`。  
写出：相关矩阵 + 对比表 + 成本敏感性；图写到 `plots/`（含 `composite_ic.png`、`composite_backtest.png`）。

---

## 数据怎么流

```text
Tushare 原始 parquet
        │
        ▼
my_data_prep.py  （hfq_prices / compute_tradable）
        │
        ├── prices.parquet（含 amount、tradable）──┐
        └── meta.parquet（industry + total_mv）────┤
                                                   ▼
                                      my_preprocess.py
                                       （内部用 my_factors.py）
                                                   │
                                    ├── factors_raw.parquet
                                    ├── factors_clean.parquet（市值+行业中性化）
                                    └── factors_clean_noind.parquet（仅市值）
                                                   │
                                                   ▼
                                      my_evaluate.py  （再读 prices，hfq+tradable → fwd_ret）
                                       打印 IC/t值/衰减/分年/gross vs net/行业敏感性
                                       → plots/*_ic.png、*_backtest.png
                                                   │
                                                   ▼
                                      my_combine.py
                                       相关矩阵 + IC加权/等权/滚动OLS 三种合成
                                       打印对比表 + 成本敏感性 → plots/（含 composite）
```

主键（能标出「哪一天、哪只股票」的列）：

- prices / meta：`trade_date` + `ts_code`
- factors_raw / factors_clean / factors_clean_noind：`date` + `ts_code`（同一含义，列名不同）

---

## 以后加了新脚本

在本文件追加一节：入口、调用树、读入写出。不要只改代码不改这一页。
