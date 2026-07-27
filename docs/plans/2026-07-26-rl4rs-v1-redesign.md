# V1 重做协议：RL4RS-Slate 主实验

> 冻结日期：2026-07-26  
> 目的：在查看新结果前冻结数据职责、切分、propensity 重构和失败门槛。

## 1. 证据源

- **RL4RS-Slate**：预测、策略学习、真实日志 slate OPE 的主数据；
- **RL4RS 官方 logged policy checkpoint**：重构逐步行为概率，不训练替代
  propensity 网络；
- **OBD**：只校验标量 IPS/SNIPS/DR 实现；
- **结构模拟器**：提供可控真值，需求动态改用 RL4RS 时间统计校准；
- **CGPZ**：移出 V1 主实验和主表。

RL4RS 中预测的对象不是无曝光条件下的自然需求，而是历史策略曝光后的
响应：

\[
p_{i,t}^{\mathrm{resp}}
=
\Pr(\mathrm{purchase}_{i,t}=1
\mid i\text{ 在 }t\text{ 被展示},\mathcal H_{<t}).
\]

因此报告统一称为“曝光条件购买率/响应强度预测”。

## 2. E0：数据和 propensity 审计

1. 只使用官方 `rl4rs_dataset_a_sl.csv`、`rl4rs_dataset_a_rl.csv` 与
   `item_info.csv`；
2. 审计 9 项有序 slate、三层位置约束、重复商品、特殊商品约束、
   timestamp、behavior-policy ID、反馈和价格；
3. 从官方 `logged_policy.h5` 输出每层 action score；
4. 主分析逐字复现官方 `behavior_model.py` 的三层归一化
   （输出切片 1:40、40:148、148:end），并计算：

\[
\log\mu(S\mid x)
=
\sum_{j=1}^{9}
\log\mu_{\mathrm{official\ slice}(j)}(a_j\mid x).
\]

不得用经验小常数替代零支持，不训练新的神经 propensity 模型。官方
checkpoint 对同一状态一次输出 382 维分数，再按三层切片分别归一化；
公开 `behavior_model.py` 不把前序动作传回网络。当前环境的
duplicate/special mask 只作兼容性审计，不追溯强加给历史日志。

必须运行 \(\pi=\mu\) null：逐行权重严格为 1、ESS 严格等于样本数。

## 3. E1：RL4RS 响应预测

- 以 Slate-SL 的 timestamp 聚合 item exposure、purchase 和 GMV；
- 时间桶由完整时间跨度自动确定，目标约 168 个连续 period；候选桶必须
  是自然日的整数因子或整数倍（1/2/3/4/6/8/12/24 小时及整日倍数），
  以保留可解释的日/周季节性，并在审计中记录；
- 60% train、20% validation、20% test，严格按时间切分；
- 预测目标为 exposure-conditioned purchase rate；同时报告 purchase-count
  response intensity 作为诊断；
- Beta(0.5, 0.5) 只用于率估计的有限样本平滑，不改变原始 feedback；
- 对比 Historical Mean、Last、Seasonal Naive、EWMA、Ridge-AR、
  Random Forest 和公开 zero-shot TSFM；
- 模型选择只使用 validation，test 只评一次；
- 主指标：exposure-weighted MAE、RMSE、Brier score；辅助指标：
  item 排序 Spearman 和 count-WMAPE。

## 4. E2：预测辅助的 slate policy

每页固定选 9 件：三个 location layer 各选 3 件，遵守无重复和特殊商品
mask。

- Uniform-PL；
- Logging-\(\mu\)（null）；
- Forecast-PL：使用 E1 的严格历史预测分数；
- Interaction-PL：在 Forecast-PL 基础上，只用 Slate-SL train 部分学习
  item-embedding pair residual；
- Deterministic Top-K / Interaction Top-K 仅输出推荐和 replay 诊断，
  不在无支持时强行做 IPS。

随机 target policy 冻结温度 \(T\in\{0.5,1,2\}\)，全部报告，不能在看到
OPE 后挑温度。

## 5. E3：RL4RS slate OPE

- 主 reward：官方 item price × binary purchase feedback 的页面 GMV；
- 报 IPS、SNIPS、past-trained DR；
- joint propensity 在 log space 计算；
- 同时报逐步概率、joint probability、weight 分位数、最大权重、ESS、
  ESS/N、支持失败率；
- 当 `ESS < 400` 或 `ESS/N < 1%` 时，该 target 标为
  `not_identified_by_log`，数值只作诊断，不形成策略优劣结论；
- 原始 IPS 与预注册 weight cap \(\{10,100\}\) 的敏感性分开报告，
  capped 结果不得替代主结果；
- 不把官方 checkpoint 重构概率称为真实随机化概率；它仍继承 checkpoint
  与已公开状态充分性的假设。

## 6. E4：OBD

沿用现有三个 campaign、100 次重复和同一套 IPS/SNIPS/DR 实现。
OBD 只校验 scalar OPE 算术，不证明 RL4RS joint-slate OPE 无偏。

## 7. 结构模拟器重新校准

由 RL4RS 响应 panel 估计：

- item-level AR(1)；
- 日内/周内季节周期与幅度；
- embedding-cluster category common shock；
- 零购买/间歇比例；
- item response intensity 的长尾；
- 正残差尾部的发生率和尺度，作为“promotion-like synthetic shock”。

RL4RS 没有经过确认的真实促销字段，因此最后一项只能是尾部冲击代理，
报告不得称为真实促销效应。模拟器继续显式保留 AR、季节、促销式外生
冲击、类别冲击和间歇需求五种机制。

## 8. 主表

1. RL4RS 数据与 propensity 审计；
2. RL4RS 响应预测；
3. RL4RS slate OPE 与 overlap；
4. 结构模拟器策略价值和 OPE；
5. OBD 标量校验。

任何失败门槛和负结果原样进入报告。

## 9. 预结果修订记录

- 2026-07-26：首次只做数据审计时，任意整小时规则给出 19 小时桶。
  该桶与自然日错位，会机械破坏日/周季节统计；在运行任何预测或 OPE
  之前改为上面的自然日对齐候选桶。此修订没有查看模型结果。
- 2026-07-26：checkpoint 首批前向审计发现 1.25% 左右的历史页面包含
  多个当前 `special_item`，另有少量重复商品；若套用当前环境 mask，
  已发生动作会得到零概率。官方 `behavior_model.py` 也不套用这些 mask，
  而是只按三层输出切片归一化。因此主分析改为精确复现官方代码，当前
  mask 仅作 incompatibility diagnostic。此修订发生在任何 OPE 结果前。
- 2026-07-26：自然日 panel 审计发现 131 天中 37 天全站曝光为零，并
  集中在每周固定两天。这些天没有响应标签，不能作为零需求。校准中的
  intermittent rate 改为仅在 exposure>0 的 item-period 上统计；无曝光
  日保留日历位置、以当时历史率状态填充特征，但不进入监督损失。此修订
  发生在任何预测结果前。
- 2026-07-26：将上述 RL4RS 时间参数第一次代入结构模拟器后，六项
  temporal-demand gate 全部通过，但 sigmoid saturation=5.34%，超过
  冻结的 5% 上限。阈值不放宽；默认 response temperature 从 1.0 改为
  1.1 后重跑。结构 response model 保持通用机制，不拟合 RL4RS 的
  54.3% logged feedback rate。
