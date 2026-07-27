# 附录 B：V1 真实数据、Reward 与证据边界审计

> **历史版本说明（2026-07-26）：** 当前 V1 已改为 RL4RS-Slate 主实验
> 加 OBD 标量校验，CGPZ 完全移出主实验。现行协议见
> [`../plans/2026-07-26-rl4rs-v1-redesign.md`](../plans/2026-07-26-rl4rs-v1-redesign.md)；
> 下文保留为旧版本审计记录。

> 日期：2026-07-26
>
> 状态：V1 只执行 CGPZ 与 OBD；其他公开数据集保留为后续候选

## B.1 结论先行

V1 不同时铺开多个弱匹配数据集。真实数据只承担两个互补角色：

| 数据源 | V1 角色 | 能回答什么 | 不能回答什么 |
|---|---|---|---|
| CGPZ | 真实零售需求预测 | TSFM 与传统模型的 out-of-sample 预测能力 | 真实 slate policy value、OPE |
| OBD | 真实随机化日志校准 | IPS、SNIPS、DR 能否恢复 on-policy value | 零售需求、slate interaction、完整页面价值 |

策略价值、regret 和交互真值来自透明结构模拟器。把 CGPZ 预测接入模拟器所得结果必须称为 semi-synthetic policy value。

V1 暂不执行：

- KuaiRand；
- RetailRocket；
- Taobao UserBehavior；
- Alimama；
- Amazon reviews/ratings；
- 多零售数据集并行。

这不是认定这些数据“无用”，而是避免把观测标签、随机化 item value、OPE calibration 和完整 slate value 混为同一种证据。

## B.2 CGPZ：需求预测主数据

### B.2.1 数据内容

论文将 Cohen et al. 教材配套数据按作者姓名首字母称为 CGPZ。它包含一家科技产品电商 44 个 SKU、100 周的周销量，时间为 2016 年 10 月至 2018 年 9 月。

每个 SKU-week 至少包含：

- weekly sales；
- listed price；
- 是否在首页展示的二元变量；
- functionality、color、vendor 等静态属性。

CGPZ 是小规模、右偏且商品间异质性较强的零售时间序列数据。它适合可复现的预测比较，但不足以代表大规模商城中的全部商品、用户与页面行为。

### B.2.2 时间切分

V1 沿用论文主设置：

\[
\text{前 70 周训练}
\quad\rightarrow\quad
\text{后 30 周测试}.
\]

validation 必须从前 70 周内部构造。测试期不得用于：

- 超参数选择；
- checkpoint 选择；
- quantile \(q^\ast\) 选择；
- covariate 选择；
- policy 或 OPE estimator 选择。

论文还报告过 65/35 和 75/25 切分。V1 可把它们作为预测敏感性分析，但不能用多个切分挑选最有利结果。

### B.2.3 预测目标与协变量

预测目标是 observed weekly sales。它是需求预测标签，但可能同时受到价格、首页曝光、促销、库存或其他未观测因素影响，因此不等于完全识别的潜在需求。

价格与首页展示可以作为 future-known covariates，前提是实验明确假设这些值在预测时已经由业务计划确定。

若实际部署时未来价格或首页展示未知，应另外报告 history-only 赛道，不能把未来信息默认视为可得。

### B.2.4 预测指标

主要指标：

\[
R^2
=
1-
\frac{\sum(y-\widehat y)^2}
{\sum(y-\bar y)^2},
\]

\[
\operatorname{WMAPE}
=
\frac{\sum|y-\widehat y|}
{\sum|y|}.
\]

\(R^2\) 用于与教材及参考论文直接比较；WMAPE 用于衡量相对销量规模的预测误差。

同时报告 MAE、逐 SKU 指标和销量层级分组，防止少数高销量 SKU 完全支配总体结果。

### B.2.5 算法比较

CGPZ 至少比较：

- Last Value / Seasonal Naive / Moving Average；
- 论文或教材中的代表性线性与树模型；
- Prophet 或其他结构化统计基线；
- 至少一个公开 TSFM 的 zero-shot；
- 资源允许时的 fine-tuned TSFM。

模型必须共享时间切分、horizon 和评估代码。zero-shot、fine-tuned 与 from-scratch 必须分别报告。

**统计功效边界（复核补充，2026-07-26）。** CGPZ 仅 44 SKU × 30 测试周（≈1320 SKU-week）、右偏、易被少数高销量 SKU 支配。除逐 SKU/销量分层外，必须报告跨 SKU 的**配对/自助（bootstrap）置信区间**；TSFM 与传统模型之差的误差棒会较宽。因此 CGPZ 只能**例示（illustrate）**“预训练迁移是否有用”，**不能单独定论（settle）**；所有 headline 措辞须相应克制。

### B.2.6 与 Slate 决策的桥接

CGPZ 没有：

- 用户到达请求；
- 每次请求的完整候选集；
- logged ordered slate；
- logging propensity；
- slate-level reward。

因此不能在 CGPZ 上直接运行 IPS、SNIPS、DR，也不能把预测模型的 WMAPE 转换为真实推荐 uplift。

V1 只进行半合成桥接：

1. 在 CGPZ 上产生严格 out-of-sample 的 \(\widehat d_{i,t}\)；
2. 把 \(\widehat d\) 送入共享的 Top-K 或 interaction-aware reranker；
3. 在模拟器中补充用户、位置、交互与随机 outcome；
4. 用 rollout 比较策略价值。

每个测试周可把 44 个 SKU 全部作为固定候选集，或预先抽取共享的 \(M\le44\) 子集。不得复制 SKU 来构造 \(M=50\)。

这一结果回答“预测误差如何传入一个声明清楚的 slate 决策环境”，而不是“CGPZ 商店若部署该策略会获得多少真实 uplift”。

**桥的效度前提（复核补充，2026-07-26）。** 该结论的可信度取决于模拟器需求→reward 耦合的合理性。必须扫描耦合强度 \(\alpha\) 与响应温度，报告“预测→决策”关系的稳定性；仅在窄参数区间成立的 uplift 视为 simulator artifact（对应主文 §5.3）。

## B.3 OBD：OPE 外部校准数据

### B.3.1 V1 角色

OBD 提供真实 bandit interaction、logged action、reward 与已知 propensity，并包含可用于 on-policy 对照的日志。

V1 用同一套实现计算：

- IPS；
- SNIPS；
- cross-fitted DR；
- ESS 与权重诊断；
- 95% CI 与 empirical coverage。

目标是检查估计器代码和有限样本行为，不是训练零售需求模型。

coverage 需要重复抽样或重复实验。OBD 的 on-policy reference 本身也有抽样误差，置信区间比较必须同时记录 reference uncertainty，不能把一个有限样本均值当作无误差常数。

### B.3.2 证据边界

OBD 校准的是一步 contextual bandit setting。它不提供 V1 模拟器中的完整商品替代/互补真值，也不直接验证 \(P(M,K)\) 的 ordered slate OPE。

因此，OBD 成功只能支持：

> OPE 实现在一个真实、具有已知随机化机制的外部数据上能够恢复相应的 on-policy value。

它不能支持：

> 该 OPE estimator 已证明能无偏估计任意零售页面、任意候选生成过程或任意 slate interaction。

**主次要讲清（复核补充，2026-07-26）。** OBD 是单步 bandit，校验的是 IPS/SNIPS/DR 的**标量算术**；\(P(M,K)\) 整页 ordered slate-OPE 的正确性**主要**由模拟器 \(\pi=\mu\) null test（E0）保证。OBD 通过只能说明“估计器算术在一个真实随机化数据上正确”，不能说明“slate-OPE 已无偏”。

### B.3.3 与模拟器协议保持一致

OBD 与模拟器共用：

- propensity 的 log-space 数值处理；
- IPS/SNIPS/DR 实现；
- cross-fitting 规则；
- bootstrap 或其他 CI 程序；
- ESS、最大权重和权重分位数报告。

OBD 特有的数据解析与 policy mapping 应单独封装，不能为了适配 OBD 改写 estimator 的数学定义。

## B.4 Reward 命名审计

### B.4.1 观测标签不是自动的策略 reward

销量、购买事件、点击和评分都可以是监督学习标签，但只有在定义了 action、policy、候选集和干预时，才可用于目标策略价值。

因此：

- CGPZ weekly sales 是预测标签；
- OBD reward 是其 bandit setting 下的策略 reward；
- RetailRocket/Taobao 的购买事件是观测行为标签；
- KuaiRand 的随机槽位点击可形成 item-level randomized value；
- 模拟器 reward 是内部定义的 policy outcome。

这些对象不能直接互换。

### B.4.2 业务量级

理想的业务指标阶梯为：

\[
\text{净利润}
\succ
\text{扣退货净收入}
\succ
\text{GMV}
\succ
\text{购买件数/事件}
\succ
\text{点击}.
\]

数据能支持哪一级，就准确报告哪一级。不能因为购买事件比点击更接近业务目标，就把它称为净利润。

模拟器若使用：

\[
\sum_j p_{i_j,t}\,\mathrm{buy}_j,
\]

其名称是 GMV。没有成本、退货和退款数据时，不能称为利润或净收入。

## B.5 暂缓数据集审计

### B.5.1 KuaiRand

KuaiRand 的随机曝光部分可提供 random-slot item value 外部锚点。

它默认不是完整页面 slate value。只有额外假设无跨商品干扰、位置混合稳定和可加性时，才可把 item-level value 解释为页面加性分量。

V1 推迟 KuaiRand，是为了先完成固定-\(M\) 模拟器与 OBD OPE 主线，而不是否定其价值。

### B.5.2 RetailRocket

RetailRocket 包含 view、add-to-cart、transaction 等行为事件，但不提供每次决策的完整候选集和 logging propensity。

item properties 使用哈希式属性；除 `categoryid`、`available` 等已知字段外，无法可靠把某个属性识别为可复现价格。

它可用于行为事实拟合、购买事件预测或召回诊断，不能直接支持无偏 slate OPE。

### B.5.3 Taobao UserBehavior

Taobao UserBehavior 包含 pv、fav、cart、buy 等用户—商品事件，但没有完整候选集、整页 propensity 和可靠价格。

它适合序列行为、购买事件预测或召回研究，不足以识别一个未部署 slate policy 的价值。

### B.5.4 Alimama

Alimama 是观测性 impression/click/conversion 日志，不应误写成“没有曝光日志”。

其主要缺口是决策时完整候选集、已知 logging propensity 与随机化机制。因此可用于 supervised CTR/CVR 或 price-weighted-click 诊断，但不作为 V1 的无偏 OPE 或完整 slate value 数据。

### B.5.5 Amazon reviews/ratings

评分和评论反映自选择后的反馈，不是完整曝光日志。没有看到什么、为何展示以及未反馈商品的信息，无法直接构造目标 slate policy value。

它可用于商品表示、文本特征或偏好预训练，不能单独作为 OPE 真值。

## B.6 为什么 V1 不做多数据集并行

多数据集只有在它们测量同一 estimand、执行同一协议时，才构成真正的“外部复现”。

当前候选数据分别支持预测、观测行为、随机槽位或 bandit 校准。把它们放进一张策略价值表，会产生不可比较的数字。

V1 采用最小证据闭环：

\[
\text{CGPZ prediction}
\rightarrow
\text{fixed-}M\text{ semi-synthetic decision}
\rightarrow
\text{simulator rollout/OPE}
\rightarrow
\text{OBD OPE calibration}.
\]

这比并行运行许多数据集更少，但每个数据源的职责更清楚。

## B.7 后续重新启用数据集的条件

新增真实数据前，必须先回答：

1. 它提供的是 prediction label、policy reward 还是 calibration target？
2. action 和候选集合如何定义？
3. logging policy 与 propensity 是否已知或可识别？
4. target policy 的支持条件是否成立？
5. 是否存在跨商品干扰和位置选择？
6. 输出能否与现有主表使用同一 estimand？

若第 2–4 项不能回答，该数据只能进入监督学习、fact-fit 或 semi-synthetic 模块，不能进入无偏 OPE headline。

## B.8 V1 数据交付物

CGPZ：

- 原始字段与缺失值审计；
- 70/30 时间切分；
- future-known 与 history-only 两条赛道；
- 预测主表及逐 SKU 诊断；
- 可供 reranker 使用的 out-of-sample forecast 文件。

OBD：

- policy/action/reward/propensity mapping；
- on-policy reference；
- IPS/SNIPS/DR 结果；
- ESS、权重分布与 CI coverage；
- 与模拟器 estimator API 的一致性测试。

任何下载版本、清洗规则和过滤条件都必须带数据版本、哈希或可复现脚本记录。
