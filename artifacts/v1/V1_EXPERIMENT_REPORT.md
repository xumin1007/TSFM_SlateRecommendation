# V1 数值实验报告：RL4RS-Slate 主实验重做版

> 运行日期：2026-07-26
>
> 协议：`docs/plans/2026-07-26-rl4rs-v1-redesign.md`
>
> 代码分支：`codex/v1-numerical-experiments`

## 1. 结论摘要

本次从空的 `artifacts/v1` 结果目录重新运行。CGPZ 已完全移出 V1
主实验；主证据改为 RL4RS-Slate，OBD 保留为单动作 OPE 校验，结构
模拟器用 RL4RS pre-test 时间统计重新校准。

主要发现：

1. **预测可行。** 在曝光条件购买率预测上，按 validation 选择的
   RandomForest-AR 最优，测试 exposure-weighted MAE 为 **0.03057**；
   zero-shot Chronos-2-small 为 **0.03414**，优于 Ridge-AR 和三个
   非季节历史基线，但略逊于 Seasonal-Naive-7（0.03256）。
2. **真实日志上的策略比较不可识别。** logger-null 精确得到权重 1、
   ESS=106,430；除此之外，所有 Uniform/Forecast/Interaction target
   在三个预注册温度下均未达到 `ESS/N ≥ 1%`。最高 ESS/N 只有
   **0.8916%**。因此真实 RL4RS 的 IPS/SNIPS/DR 数值不得用于策略排序。
3. **官方 propensity 仍有证据边界。** 本实验没有训练神经 propensity
   模型，而是用原始日志状态前向通过官方 `logged_policy.h5`，精确复现
   官方三段输出归一化。但这仍是 checkpoint 重构概率，不是已知随机化
   分配概率；checkpoint 有 382 个输出，公开商品表只有 283 个商品。
4. **结构模拟支持“交互强度足够大时建模交互有价值”。** 在
   \(\gamma_0=0,0.25\) 时 learned interaction policy 平均逊于 Top-K；
   在 \(\gamma_0=0.5,1\) 时平均优势转正。该结论只属于模拟器内部。
5. **OBD 复现了有限覆盖。** men campaign 的 IPS/SNIPS/DR 通过覆盖
   门槛；all 和 women 均未通过。300 个重复估计单元无运行失败。

## 2. 设计变更与数据职责

| 证据源 | 当前职责 | 证据边界 |
|---|---|---|
| RL4RS Slate-SL | 响应预测、策略学习、真实日志 slate OPE | 观测性、曝光条件响应 |
| RL4RS Slate-RL | 数据与行为结果审计 | 不参与主模型选择 |
| 官方 logged-policy checkpoint | 重构九步行为概率 | 模型概率，不是已知随机化概率 |
| 结构模拟器 | 策略价值真值与 OPE 校验 | simulator-internal |
| OBD | 单动作 IPS/SNIPS/DR 校验 | 不验证 joint-slate OPE |

“商品响应强度/购买率”在这里是

\[
\Pr(Y_{i,t}=1\mid i\text{ 被历史策略曝光},\mathcal H_{<t}),
\]

不是无曝光条件下的自然销量。RL4RS 的结果不能直接解释为库存需求预测。

## 3. 数据与 propensity 审计

### 3.1 RL4RS 日志

| 数据 | 页面数 | 商品数 | 单商品反馈率 | 平均页面 GMV | 重复 slate | 多 special |
|---|---:|---:|---:|---:|---:|---:|
| Slate-SL | 937,949 | 283 | 0.54335 | 83.211 | 0.0096% | 1.2547% |
| Slate-RL | 781,367 | 283 | 0.67671 | 101.986 | 0.0347% | 0.8840% |

Slate-SL 聚合为 131 个自然日，含 8,441,541 次商品曝光和 4,586,736
次正反馈。131 天中有 37 天全站无曝光；它们保留日历位置，但不作为
零需求标签进入损失或间歇率统计。

### 3.2 官方 propensity 重构

- checkpoint SHA-256：
  `e44641c354d0ddee6b265d5458f49b9298407ce1347779c1e4664d1f7ed62077`
- 937,949 × 9 个逐步概率全部重构；
- step probability：最小 `3.10e-05`，中位数 `0.01945`，最大
  `0.09644`；
- joint log probability：最小 `-52.376`，中位数 `-35.792`，
  最大 `-25.417`；
- 未训练替代 propensity 网络，未给零支持补小常数。

官方 `behavior_model.py` 对输出切片 `1:40`、`40:148`、`148:end`
分别归一化；不追溯施加当前 duplicate/special mask。历史日志确有少量
不满足当前 mask 的已发生动作，强行施加会错误地把它们变成零概率。

## 4. RL4RS 曝光条件响应预测

时间切分为 78 个 train 日、26 个 validation 日、27 个 test 日。模型
只用 validation 选择；Chronos 固定使用
`autogluon/chronos-2-small@ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a`，
零样本滚动一步预测，validation 选择 0.4 quantile。

| 模型 | 模式 | Validation WMAE | Test WMAE | Test RMSE | Brier | Count-WMAPE | Period Spearman |
|---|---|---:|---:|---:|---:|---:|---:|
| RandomForest-AR | trained | **0.03969** | **0.03057** | 0.04491 | 0.00202 | **0.05785** | 0.82818 |
| Seasonal-Naive-7 | baseline | 0.05498 | 0.03256 | 0.05054 | 0.00255 | 0.06161 | 0.74760 |
| Chronos-2-small | zero-shot | 0.04529 | 0.03414 | 0.04921 | 0.00242 | 0.06460 | 0.82762 |
| Ridge-AR | trained | 0.04979 | 0.03736 | 0.05312 | 0.00282 | 0.07069 | 0.80747 |
| EWMA-0.30 | baseline | 0.06821 | 0.07140 | 0.09864 | 0.00973 | 0.13510 | 0.83101 |
| Historical-Mean | baseline | 0.08570 | 0.07917 | 0.10575 | 0.01118 | 0.14980 | 0.82394 |
| Last | baseline | 0.07582 | 0.08250 | 0.10236 | 0.01048 | 0.15610 | 0.78537 |

这里的 WMAE 是按曝光数加权的购买率 MAE，不是零售销量 WMAPE。

## 5. RL4RS slate 推荐与 OPE

### 5.1 策略

- `Uniform-PL`：满足三层与当前商品约束的均匀 Plackett–Luce；
- `Forecast-PL`：使用 validation 胜出的 RandomForest-AR 分数；
- `Interaction-PL`：只在 test 前日志拟合 item-embedding pair residual，
  拟合的 logit interaction strength 为 **1.09046**；
- 温度固定为 0.5、1、2；
- `Forecast-TopK` 与 `Interaction-TopK` 只输出确定性推荐，不强做 IPS。

测试窗口有 106,430 个页面、20 个实际有日志的日历日。共输出 40 个
确定性九商品推荐 slate；与历史页面逐位完全匹配的数量为 0，因此没有
replay 因果证据。

### 5.2 Overlap 与识别结论

| Policy | Temperature | ESS | ESS/N | 最大权重 | 识别状态 |
|---|---:|---:|---:|---:|---|
| Logger-null | — | 106,430.0 | 100.000% | 1.0 | identified |
| Uniform-PL | 任意 | 947.1 | 0.8899% | 11,069.6 | not identified |
| Forecast-PL | 0.5 | 77.9 | 0.0732% | 33,606.2 | not identified |
| Forecast-PL | 1.0 | 494.7 | 0.4648% | 18,584.4 | not identified |
| Forecast-PL | 2.0 | 945.0 | 0.8880% | 8,200.1 | not identified |
| Interaction-PL | 0.5 | 70.8 | 0.0665% | 26,828.4 | not identified |
| Interaction-PL | 1.0 | 484.4 | 0.4552% | 17,070.1 | not identified |
| Interaction-PL | 2.0 | 948.9 | **0.8916%** | 7,795.1 | not identified |

主门槛同时要求 ESS≥400 且 ESS/N≥1%。除 logger-null 外全部失败。
例如 Forecast-PL、温度 1 的未裁剪估计为 IPS 1061.87、SNIPS 99.66、
DR 171.75，而历史 logger GMV 是 83.63；这种巨大分歧正是极端权重和
模型依赖的表现，不能解释为真实 uplift。

cap=10/100 的敏感性结果单独保存。裁剪后 ESS 会提高，但点估计仍对
cap 和估计器敏感，且裁剪改变 estimand；因此它们没有替代主结果。

## 6. RL4RS 校准的结构模拟

### 6.1 五类机制

五类机制全部保留并通过校准门槛：

| 机制 | RL4RS pre-test 校准量 |
|---|---:|
| Item AR(1) | \(\rho_d=0.26939\) |
| 周季节 | period=7，幅度 Q25/Q75=0.10680/0.26605 |
| 类别共同冲击 | \(\rho_{cat}=0.37760\)，innovation SD=0.16399 |
| 间歇需求 | exposed item-period inactive rate=0.08565 |
| Promotion-like 尾部冲击 | probability=0.10000，log uplift=0.47490 |

最后一项只是 RL4RS 正残差尾部代理。RL4RS 没有经确认的促销字段。

第一次映射后，需求侧六个 gate 全通过，但响应 sigmoid saturation 为
5.34%，超过冻结的 5% 上限。没有放宽阈值；把 response temperature
从 1.0 显式修订为 1.1 后，saturation 降至 2.17%，所有 response gate
通过。这一修订及失败历史保留在审计中。

### 6.2 策略价值

模拟预测噪声用 RL4RS test count-WMAPE 校准：
RandomForest 0.05785、Chronos 0.06460。对两个误差控制，结论一致。

以 RandomForest 误差控制汇总所有 \(M\)、epsilon 单元：

| \(\gamma_0\) | Top-K | Learned interaction | Learned − Top-K | Interaction oracle |
|---:|---:|---:|---:|---:|
| 0.00 | 0.32070 | 0.28251 | -0.03820 | 0.33395 |
| 0.25 | 0.34060 | 0.29664 | -0.04395 | 0.41108 |
| 0.50 | 0.36848 | 0.44565 | +0.07717 | 0.56460 |
| 1.00 | 0.45445 | 0.71640 | +0.26195 | 1.08888 |

因此 learned interaction 并非“总是更好”：弱/无交互时拟合成本使其
逊于 Top-K，交互足够强时才产生正价值。oracle 上界始终高于 learned。

### 6.3 结构 OPE

结构 OPE 使用两个 overlap 单元、每个 30 次重复、每次 3,000 条评估
日志，并以独立 20,000-context rollout 作为真值。540 个
cell-repetition-estimator 估计全部完成，无运行失败。

| Cell | Target | IPS coverage | SNIPS coverage | DR coverage | Mean ESS |
|---|---|---:|---:|---:|---:|
| main | Logger-null | 0.767 | 0.767 | 0.767 | 3000.0 |
| main | Stochastic-TopK | 0.733 | 0.767 | 0.733 | 1660.5 |
| main | Stochastic-Interaction | 0.767 | 0.767 | 0.733 | 1460.8 |
| overlap-pressure | Logger-null | 0.800 | 0.800 | 0.833 | 3000.0 |
| overlap-pressure | Stochastic-TopK | 0.767 | 0.767 | 0.767 | 1488.7 |
| overlap-pressure | Stochastic-Interaction | 0.733 | 0.767 | 0.733 | 1298.9 |

所有 18 个汇总行的 95% coverage gate 都失败。logger-null 的权重检查
仍精确成立：逐行权重 1、ESS=3000、最大权重 1、target/logger KL=0；
它的 coverage 未达标来自独立有限样本 evaluation log 与 rollout
reference 的区间比较。这个结果表明，propensity null 正确并不足以保证
当前 Wald 区间在有限重复下达到名义覆盖率。

## 7. OBD 标量 OPE 校验

每个 campaign 进行 100 次、每次 50,000 行评估：

| Campaign | Estimator | Reference | Estimate | RMSE | Coverage | Gate |
|---|---|---:|---:|---:|---:|---|
| all | IPS | 0.003469 | 0.003341 | 0.001024 | 0.79 | fail |
| all | SNIPS | 0.003469 | 0.003259 | 0.001055 | 0.79 | fail |
| all | DR | 0.003469 | 0.003158 | 0.001488 | 0.87 | fail |
| men | IPS | 0.005124 | 0.005460 | 0.001273 | 0.96 | pass |
| men | SNIPS | 0.005124 | 0.005197 | 0.001500 | 0.92 | pass |
| men | DR | 0.005124 | 0.005199 | 0.001847 | 0.95 | pass |
| women | IPS | 0.004815 | 0.004679 | 0.001047 | 0.85 | fail |
| women | SNIPS | 0.004815 | 0.004578 | 0.000977 | 0.85 | fail |
| women | DR | 0.004815 | 0.004648 | 0.001008 | 0.88 | fail |

OBD 结果说明实现能在真实单动作日志上运行并复现 campaign 异质性，但
不能消除 RL4RS joint propensity 和 overlap 的问题。

## 8. 可复现性与产物

主表：

1. `tables/table1_rl4rs_data_audit.csv`
2. `tables/table2_rl4rs_prediction.csv`
3. `tables/table3_rl4rs_slate_ope.csv`
4. `tables/table4_structural_policy_value.csv`
5. `tables/table5_structural_ope.csv`
6. `tables/table6_obd_calibration.csv`

主要诊断：

- `diagnostics/rl4rs_capped_ope_sensitivity.csv`
- `diagnostics/rl4rs_deterministic_recommendations.csv`
- `diagnostics/structural_prediction_ladder.csv`
- `diagnostics/structural_interaction_surrogates.csv`

审计 JSON 保存原始文件哈希、checkpoint 哈希、冻结模型 revision、软件
版本、切分、运行参数和失败门槛。原始 RL4RS/OBD 数据与模型缓存不提交
Git。

公开来源：

- [RL4RS 官方仓库](https://github.com/fuxiAIlab/RL4RS)
- [RL4RS 论文](https://arxiv.org/abs/2110.11073)
- [RL4RS Zenodo 数据记录](https://zenodo.org/records/6622390)
- [Open Bandit Dataset](https://github.com/st-tech/zr-obp/tree/master/obd)

## 9. 最终证据边界

本实验支持两个层次不同的结论：

- **真实 RL4RS：** 可以预测历史曝光后的商品响应，也可以生成新的
  constrained slate；完整端点策略的 overlap 不足。非常小的局部
  mixture 可以恢复重叠并产生筛选信号，但 checkpoint propensity 的
  权重一阶矩误差仍阻止因果 uplift 声明。
- **结构模拟：** 在已知真值、RL4RS 时间统计校准的环境中，交互策略只在
  交互强度足够大时超过 Top-K。额外的局部策略实验显示 beta≥5 时
  OPE bias 接近零、ESS/N≥96.5%，覆盖率区间包含名义 95%。这些都是
  模拟器内部证据，不是现实部署承诺。

因此，使用 RL4RS-Slate 替代 CGPZ 是合适的，因为它把预测、曝光日志、
slate 和 OPE 放进同一数据体系；但公开数据仍不足以让任意新 slate
策略获得可信的因果价值估计。最终研究问题应限定为 logging policy
邻域内的安全改进，并以 paired Hájek/SNIPS、propensity 一阶矩、
overlap、策略距离和置信下界共同判断。

局部实验的完整方法与数值见
`artifacts/v1/LOCAL_POLICY_EXPERIMENT_REPORT.md`。
