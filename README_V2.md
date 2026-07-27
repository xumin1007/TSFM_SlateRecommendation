# README — V2 数值实验

> 状态：2026-07-27 实验协议草案。V2 尚未执行。
>
> V1 的代码、结果和报告保持冻结，见
> [`README_V1.md`](README_V1.md)。V2 的新结果统一写入
> `artifacts/v2/`，不得覆盖 V1。

## 0. 最短答案

真实 RL4RS 不能提供真实世界的白盒环境。日志只记录历史策略展示的
slate 及其反馈，真实用户响应机制不可见。

可以从 RL4RS 拟合一个可控制的学习型环境。在该环境内可以获得
Monte Carlo 真值，但这只是 emulator-internal truth，不是 RL4RS
真实世界的因果真值。

无法进行随机 A/B 并不使研究失效。V2 将研究目标限定为：

> 在真实日志仍有局部支持、并且多个**架构不同的**学习型环境给出一致
> 结果时，能否判断**用 TSFM 需求预测构造的 slate 策略**优于**只用训练集
> 训练的传统方法构造的策略**？

即：研究目的是**算法对比**（TSFM vs 传统），而三层证据与诊断门槛是使这一
对比可信所需的测量条件，不是研究目的本身。对比通过 §6.1 的三臂设计与
§1.1 的臂间配对量实现。

最终结论使用“conditionally offline-supported candidate”，不使用
“causal uplift”“已证明上线增益”或“可安全部署”。

## 1. 研究问题

V2 研究固定候选集合中的 9 商品有序 slate 推荐。

主要 estimand 是相对历史策略 \(\mu\) 的增量页面 GMV：

\[
\Delta(\pi,\mu)=V(\pi)-V(\mu).
\]

V2 回答四个相互依赖的问题，其中第 1 个是**研究目的**，第 2–4 个是使
第 1 个可信所需的测量条件：

1. **算法对比（主目的）**：在完全相同的候选集、reranker、\(\alpha\) 和
   评价请求下，用 TSFM 需求预测构造的策略，是否优于只用训练集训练的
   传统推荐/预测方法构造的策略？
2. 真实 RL4RS：这些候选策略是否仍被真实日志局部支持？
3. 学习型环境：它们在数据拟合环境中是否稳定优于 logger、且臂间排序稳定？
4. OBD 与 SL→RL：实现的 IPS、SNIPS、DR 和控制变量估计是否计算正确？

V2 不声称仅凭公开 RL4RS 恢复真实的未观测反事实。

### 1.1 两个层次的 estimand

**臂内**（相对 logger）：\(\Delta(\pi_{\alpha,m},\mu)\)，定义同上。

**臂间**（相对另一算法，**主目的对应的量**）：

\[
\Delta_{m\to m'}
=\Delta(\pi_{\alpha,m'},\mu)-\Delta(\pi_{\alpha,m},\mu)
=\alpha\big[V(\nu_{m'})-V(\nu_m)\big].
\]

臂间比较必须**共享 context、候选集、随机数和 \(\alpha\)**，按 paired
difference 计算。配对后臂间比较的方差远小于两个"各自 vs 0"检验，这是
在日聚类样本量有限（见 §7.4）下唯一有实际功效的比较方式。

主结论表必须同时给出臂内与臂间两栏；**只有臂间栏能回答第 1 个问题**。

## 2. 三层证据架构

| 层 | 主要职责 | 可形成的证据 | 不能证明什么 |
|---|---|---|---|
| 真实 RL4RS | 局部 overlap、权重和增量价值审计 | 候选是否仍受日志条件性支持 | 已识别的真实因果 uplift |
| 学习型环境 | 拟合响应模型和直接 rollout | 模型条件下的策略价值、排序和稳健性 | 模拟结果必然迁移到真实用户 |
| **SL→RL 自然策略变更** | **已知答案的 slate 级 OPE 验证** | **OPE 能否恢复一次真实发生过的 9-slate 策略变更的价值差** | **随机化；两段数据时间不同，仍有时间混淆** |
| OBD | 已知 propensity 的标量实验 | OPE 代码、区间和覆盖率是否正确 | 9 商品 slate 干扰是否已解决 |

结构白盒模拟器不再作为 V2 的主要现实证据。

如需调试 joint-slate 算法，可以保留人工 DGP 作为附录单元测试。
它必须标为 synthetic white-box test，不能与 RL4RS 结果合并。

## 3. 白盒、灰盒与真实世界

V2 区分三种环境：

1. 真实 RL4RS 世界：黑盒。响应机制和所有未展示 slate 的结果未知。
2. RL4RS 学习型环境：灰盒。模型代码可见，但参数由历史日志估计。
3. 人工结构模拟器：白盒。方程和真值已知，但它不是现实世界。

“模型代码可见”不等于“真实 DGP 已知”。

学习型环境可以对任意策略直接 rollout，因此在环境内部不需要
SNIPS。它估计的是

\[
V_M(\pi)=
\mathbb E_{X,A,Y\sim M,\pi}[Y],
\]

其中 \(M\) 是拟合环境。只有当 \(M\) 具有干预预测有效性时，
\(V_M(\pi)\) 才可能接近真实 \(V(\pi)\)。

## 4. 没有随机 A/B 时的研究策略

没有随机 A/B 时，V2 使用证据三角验证，而不是寻找一个替代性
“真实真值”。

### 4.1 真实日志锚点

候选策略必须是 logger 的局部扰动，并通过 overlap、权重一阶矩、
极端权重和距离诊断。

日志结果只用于判断“是否仍有支持”，不单独用于宣布提升。

### 4.2 跨策略分布的事实预测

学习型环境在 Slate-SL 的早期数据上训练，在未来 Slate-SL 上校准，
再在未参与训练的 Slate-RL 已展示 slate 上测试。

该测试检验模型能否跨越历史策略变化预测已观察结果。

Slate-SL 到 Slate-RL 不是随机实验，因此这仍是 transport test，
不是真实处理效应 ground truth。

**SL→RL 作为已知答案的 slate 级 OPE 验证（升格为主要证据）。** RL4RS
自带两个 behavior policy 的日志，这是一次**真实发生过的 9-slate 策略
变更，且两侧都有 on-policy 数据**。因此可以构造 V2 唯一的"有已知答案"
的 slate 级检验：

\[
\underbrace{\widehat V_{\mathrm{OPE}}^{\,\mathrm{SL\ logs}}(\pi_{\mathrm{RL}})}
_{\text{用 SL 日志离线估 RL}}
\quad\text{vs}\quad
\underbrace{\widehat V_{\mathrm{on\text{-}policy}}^{\,\mathrm{RL\ logs}}(\pi_{\mathrm{RL}})}
_{\text{RL 日志上的实测}}
\]

并反向再做一次。报告两者之差、方向是否一致、区间是否重叠，以及所有
overlap 诊断。

这比 §9 的 OBD 强一个层次：OBD 是**单动作标量**，而此处是**真实
9-slate 联合动作**。因此证据分级中，slate 级 OPE 可信度**主要由本检验
承担**，OBD 只承担估计器算术。

**边界**：SL 与 RL 两段日志采集时间不同，存在时间混淆与人群漂移，
因此这是 **quasi-experiment**，不是随机化验证。必须同时报告：两段的
时间重叠比例、人群特征分布距离，以及"若差异全部由时间漂移解释"的
最坏情形敏感性。不得称为 A/B 替代。

### 4.3 多环境一致性及其证据强度上限

候选策略不得只在生成它的模型中评价。

策略生成模型与评价环境在架构、随机种子和训练职责上分离。主结论
报告环境集合上的最差值、模型间离散度和悲观置信下界。

**"独立环境"只在架构意义上独立，不在统计意义上独立。** 三个环境
拟合于**同一份日志**，因此共享同一套未观测混淆、同样的曝光选择性和
同样的策略覆盖缺口。它们的一致**不构成互相独立的证据**：

- 一致 ⇒ 结论对**模型架构与容量**不敏感（这是它能证明的）；
- 一致 **⇏** 结论已被识别，也 ⇏ 偏差被抵消（共同偏差会一致地存在）。

因此：

1. 全文用 **cross-architecture stability** 或 **多环境一致性**，不用
   "独立环境验证"或"多重独立证据"；
2. 三环境一致**不可**作为提升证据等级的独立条件，只作为**必要**条件
   （见 §10 条件 5）；
3. 真正跨分布的证据只有 §4.2 的 SL→RL transport 与 quasi-experiment
   检验，两者必须单独报告，不与多环境一致性混计。

### 4.4 负对照和证伪

必须运行 logger-null、奖励置换、时间错位和不可实现 slate 检查。

任一负对照产生稳定“正增益”，都视为流程失败，而不是新发现。

## 5. 数据与时间切分

V2 使用 RL4RS-Slate 的原始九字段日志：

- `timestamp`、`session_id`、`sequence_id`；
- `exposed_items`、`user_feedback`；
- `user_seqfeature`、`user_protrait`；
- `item_feature`、`behavior_policy_id`。

V1 只解析了实验所需字段。V2 必须增加对三个特征字段的版本化解析、
维度审计、缺失审计和数据哈希。

RL4RS 不提供稳定用户 ID。V2 可以从每次请求的 profile 和历史特征
学习 latent context segments，但不能称为长期 buyer personas。

所有切分按时间完成。随机行切分被禁止。

建议固定四段：

1. environment-train：拟合响应环境；
2. environment-validation：选模型和校准；
3. policy-development：训练预测器并生成候选策略；
4. frozen-test：只运行一次最终评价。

Slate-RL 作为额外 policy-shift transport test，不进入模型选择。

## 6. 候选策略邻域

完整目标策略在 V1 中发生严重 overlap 失败，因此 V2 只研究局部策略。

主策略族是 whole-slate mixture：

\[
\pi_{\alpha,m}(S\mid x)
=(1-\alpha)\mu(S\mid x)+\alpha\nu_m(S\mid x).
\]

step mixture 只作敏感性分析，因为逐位置替换改变了策略语义，也更依赖
条件概率分解。

### 6.1 目标策略 \(\nu_m\)：三臂算法对比（研究目的所在）

\(\nu\) 不是单一策略，而是**按算法索引的一族**。每个方法 \(m\) 产生
自己的 \(\nu_m=\mathrm{Rerank}(\hat s_m)\)，其中 \(\hat s_m\) 是该方法
给出的商品打分。**reranker、候选集、位置数、\(\alpha\)、评价请求和
随机数在各臂间完全相同；唯一变化的是打分来源。**

| 臂 | \(\hat s_m\) 来源 | 角色 |
|---|---|---|
| **A. base** | 只用训练集训练的推荐模型（RL4RS 官方 DIEN 类监督 ranker），不含任何时序需求预测 | "传统训练集推荐算法"基准 |
| **B. base + 传统预测** | 同 A 的底座，附加 Seasonal-Naive-7 / EWMA / RF-AR 的 item 级预测作特征 | 隔离"加入时序预测"的贡献 |
| **C. base + TSFM 预测** | 同 A 的底座，附加 TSFM（Chronos-2）预测作特征；zero-shot 与 fine-tuned **分列** | 隔离"预测来自 TSFM"的贡献 |

这一 A→B→C 阶梯直接对应参考论文的单协变量消融：**B−A 回答"时序预测
有用吗"，C−B 回答"TSFM 比传统预测更好吗"**。两者都通过 §1.1 的臂间
配对量计算。

**公平性铁律（否则比较无信息）。** 若 TSFM 只使用 item 级聚合时间序列、
而 base 使用用户个性化特征，则 TSFM 必然落后，且该结论**不能说明 TSFM
不行**，只说明"无个性化的方法打不过有个性化的方法"。因此：

1. TSFM **必须**作为**同一个个性化底座上的附加特征**参与，不得单独
   充当推荐器；
2. B 与 C 的附加特征进入方式（拼接位置、归一化、维度）必须逐字相同；
3. 预测目标沿用 V1 定义（曝光条件响应强度，非自然需求），且 A/B/C 共享
   同一时间切分与信息截止；
4. **iso-adaptation-budget**（自 V1 承继，V2 曾遗漏）：按模型族冻结训练
   时间、超参试验数、early stopping；外部预训练算力与本实验新增算力
   **分列披露**，不得把 zero-shot、fine-tuning 与 from-scratch 混为同一
   种成本。

预测层本身的精度（WMAPE、\(R^2\)、MAE、逐商品与销量分层）必须单独
报告，且**不得替代**臂间策略价值结论——V1 已观察到 TSFM 预测精度略逊于
Seasonal-Naive-7，预测排名与决策排名可以不一致，这种不一致本身是结果。

候选 \(\alpha\) 网格在查看 frozen-test 前确定。沿用 V1 时至少包括：

\[
\alpha\in
\{0,.001,.002,.005,.01,.02,.05,.10\}.
\]

\(\alpha=0\) 必须精确恢复 logger-null。

### 6.2 \(\alpha\) 是部署参数，不是统计参数

对 mixture 策略，Delta-IPS 对 \(\alpha\) **精确线性**：令
\(r_t=\nu_m(S_t\mid x_t)/\mu(S_t\mid x_t)\)，则
\(w_{\alpha,t}=1+\alpha(r_t-1)\)，于是

\[
\widehat\Delta_{\mathrm{IPS}}(\alpha)
=\frac1n\sum_t\big(w_{\alpha,t}-1\big)Y_t
=\alpha\cdot\underbrace{\frac1n\sum_t\big(r_t-1\big)Y_t}_{\text{与 }\alpha\text{ 无关}}.
\]

估计量与其标准误同比例缩放，因此 **t 统计量与 \(\alpha\) 无关**。由此有
三个直接后果，必须写入协议：

1. \(\alpha\) 网格上的各点**不是相互独立的假设检验**，而是同一个检验的
   重标度。§7.4 的多重校正 \(m\) **只计入相互独立的比较**（不同算法臂、
   不同 target 家族），**不得把 \(\alpha\) 的取值个数计入 \(m\)**，否则
   是过度校正、白损功效。
2. \(\alpha\) 的作用是**控制部署风险与数值稳定性**（限制最坏权重、限制
   一次灰度的暴露量），不是提高可估性。因此 \(\alpha\) 网格的报告目的是
   检验**线性性是否在数值上成立**（SNIPS/DR 只近似线性）以及极端权重
   随 \(\alpha\) 的行为，不是寻找"最显著的 \(\alpha\)"。
3. 选择"更小的 \(\alpha\) 让诊断更好看"是无效操作，见 §7.3。

## 7. 真实 RL4RS 局部支持实验

### 7.1 Propensity

继续使用 RL4RS 官方日志和 checkpoint 重构 propensity，不训练替代
logging-policy 神经网络。

这些概率是模型重构概率，不是已知随机化分配概率。

### 7.2 估计器面板

V2 不预设 SNIPS 普遍优于其他估计器。统一报告：

- paired Delta-IPS；
- paired Hájek/Delta-SNIPS；
- cross-fitted paired Delta-DR；
- cross-fitted paired Delta-\(\beta^\star\)-IPS。

V2 的预设主估计器是 cross-fitted paired
Delta-\(\beta^\star\)-IPS。Delta-IPS 和 Delta-SNIPS 是权重敏感性
对照，Delta-DR 是结果模型敏感性对照。

\(\beta^\star\) 或 DR nuisance 参数只能在其他时间折估计。

这一选择必须在查看 frozen-test 前锁定。主结论还要求四个估计器方向
一致，不得在看过结果后选择最有利的估计器。

### 7.3 Overlap 和兼容性指标

每个候选至少报告：

- \(\bar w\) 和 \(|\bar w-1|\)；
- ESS、ESS/N、非零权重比例；
- maximum、q99 和 q999 权重；
- whole-slate KL、JS、TV；不可枚举时报告明确标注的 proxy；
- \(B_w=|\bar w-1|\bar Y\)；
- IPS、SNIPS、DR、\(\beta^\star\)-IPS 的两两差异。

沿用的工程筛选门槛为：

- ESS/N \(\geq0.20\)；
- \(|\bar w-1|\leq0.05\)；
- maximum weight \(\leq100\)；
- q999 weight \(\leq10\)；
- JS \(\leq0.02\)；
- TV \(\leq0.10\)。

这些门槛只用于筛选，不是因果识别定理。

**门槛必须在 \(r=\nu_m/\mu\) 上评，不得在 mixture 权重上评。** 这是
V1→V2 迁移中最容易失效的一处。因为 \(w_\alpha=1+\alpha(r-1)\)，当
\(\alpha\to0\)：

\[
|\bar w_\alpha-1|=\alpha|\bar r-1|\to0,\qquad
\max_t w_{\alpha,t}\to1,\qquad
\mathrm{ESS}/N\to1,
\]

KL/JS/TV 同样 \(\to0\)。**上面六个门槛会全部自动通过，无论 \(\nu_m\)
多差、overlap 多糟**。V1 中这些门槛能真实失败（如 Forecast-PL
ESS/N=0.07%），是因为评的是完整策略；直接套到 mixture 上会退化为走过场，
并使 §10 的等级 A 可以靠调小 \(\alpha\) 刷过。

因此协议规定：

1. **筛选门槛一律在 \(\alpha=1\) 的权重分布（即 \(r=\nu_m/\mu\)）上计算
   并判定**，报告时标注为 `overlap@target`；
2. mixture 权重 \(w_\alpha\) 的诊断照常报告，但只作为**数值稳定性与
   部署风险**指标，标注为 `stability@alpha`，**不得用于判定支持性**；
3. 若某臂在 `overlap@target` 上失败，则该臂即使在小 \(\alpha\) 下
   `stability@alpha` 全绿，仍记为 `not_log_supported`；
4. 两套诊断必须在同一张表内并列，避免读者误读。

### 7.4 不确定性与功效

以 active day 为聚类单位，报告 Student-\(t\) 聚类区间。

同时运行至少 2,000 次 day-cluster bootstrap。若同时评价 \(m\) 个
候选，主判断使用 \(1-0.05/m\) 的 Bonferroni 单侧下置信界。

**\(m\) 的计数规则。** \(m\) 只计入**相互独立的比较**：不同算法臂
（A/B/C 及 zero-shot / fine-tuned 分列）、不同 target 家族。**不计入
\(\alpha\) 网格的取值个数**（§6.2 已证其为同一检验的重标度），也不计入
同一比较下的多个估计器（它们是敏感性对照，不是独立假设）。计数规则必须
在查看 frozen-test 前写死并记录。

**先做功效分析，再跑 frozen-test（新增前置步骤）。** 聚类单位是自然日，
而 Slate-SL 仅约 131 个日历期、frozen-test 占 20% ⇒ **约 26 个日聚类**
（V1 实际用的是 \(t_{19}\)）。在这个量级上，多重校正后的单侧下界很容易
跨零。因此在 E2 之前必须交付一份功效报告，内容包括：

1. 由 environment-train / validation 折（**不得用 frozen-test**）估计
   \(\mathrm{sd}\) 的日聚类结构，给出**最小可检出效应量（MDE）**；
2. 分别给出臂内（vs logger）与**臂间配对**（§1.1）的 MDE——预期臂间
   配对 MDE 显著更小，这是主目的应走臂间栏的定量理由；
3. 若 MDE 大于文献/业务上合理的 ΔGMV 量级，则**如实声明本设计对该效应
   量不具备检出能力**，结论只能报方向与区间，不得把"下界跨零"解释为
   "无效"（缺乏功效 ≠ 证据为负）；
4. 报告为提高功效可用且**已预注册**的手段：日内分层、控制变量
   \(\beta^\star\)、共享随机数配对；不得在看过结果后追加。

## 8. RL4RS 学习型环境

V2 不建设完整浏览器或 VLM 商店环境。当前研究的 action 是 9 商品
slate，而不是网页主题、导航或 checkout UI。

ShopGym 只提供可重置环境的设计原则。SimPersona 启发 context
segments。SimGym 启发干预预测和方向一致性指标。

### 8.1 环境集合

至少使用三个**架构相互独立**（非统计独立，见 §4.3）的环境：

1. `M_official`：RL4RS 官方 DIEN/SlateRecEnv 复现环境；
2. `M_simple`：可校准的简化联合响应基线；
3. `M_joint`：显式输入完整 slate、位置、用户上下文和时间状态的联合模型。

`M_simple` 防止复杂模型的结果无法被证伪。

`M_joint` 必须能够表示位置效应和 slate 内替代/互补，不得把九个位置
完全当作独立二分类任务。

### 8.2 时间机制

学习环境显式输入时间状态，并审计：

- 短期 AR 持续性；
- 周季节性；
- promotion-like 正残差尾部；
- 类别共同冲击；
- 间歇响应和零购买期。

RL4RS 没有经确认的促销字段。`promotion-like` 仍只是统计代理。

### 8.3 Context segments

使用 `user_seqfeature` 和 `user_protrait` 学习 16–32 个 context
segments。段数只通过 validation NLL、校准误差和最小样本支持选择。

报告 segment 分布的 JS、最小支持量和跨时间稳定性。

不得直接复制 SimPersona 的 256 个 persona token，因为 RL4RS 没有
同等的长期买家轨迹和网页动作监督。

### 8.4 环境拟合指标

每个环境至少报告：

- position-level log loss、Brier 和 ECE；
- 页面级 GMV MAE、RMSE 和分布距离；
- 各 item、category、position、segment 的响应率误差；
- slate 内反馈相关结构误差；
- Slate-SL future test 与 Slate-RL transport test 的性能下降。

只报告 AUC 不足以验证环境。

### 8.5 策略 rollout

环境内使用直接 paired rollout，不使用 SNIPS。

logger 和候选策略共享 context、随机种子和可共享的随机数，以降低
\(\Delta\)GMV 的 Monte Carlo 方差。

每个策略报告：

- 平均 Delta-GMV 和 95% 区间；
- 最差环境 Delta-GMV；
- 环境间标准差和符号一致率；
- CVaR 或下分位收益；
- policy ranking、Kendall tau 和 selected-policy regret；
- context segment、类别和时间机制分层结果。

被策略用于优化的环境不能成为唯一评价环境。

**臂间配对 rollout（主目的对应的报告）。** 除上述臂内量外，必须在
**同一环境、同一 context、同一随机数**下报告臂间配对差：

- \(\Delta_{\mathrm{B}\to\mathrm{C}}\)（TSFM 预测 vs 传统预测）及区间；
- \(\Delta_{\mathrm{A}\to\mathrm{B}}\)（加入时序预测的贡献）及区间；
- 上述两量在最差环境下的值、跨环境符号一致率；
- 各臂的**预测精度排名与策略价值排名的翻转情况**（Kendall tau 与
  pairwise reversal），用于检验"预测更准是否等于决策更好"。

## 9. OBD 实现校验

OBD 保留为独立的已知 propensity 标量检查。

继续运行 all、men、women 三个 campaign 和 100 次重复，报告：

- IPS、SNIPS、DR 和 \(\beta^\star\)-IPS；
- bias、RMSE、coverage、区间宽度和 ESS；
- 失败 campaign，不得只报告通过项。

OBD 不验证 RL4RS propensity，也不验证 joint-slate 干扰。

**与 SL→RL 的分工。** slate 级 OPE 的可信度**主要由 §4.2 的 SL→RL
已知答案检验承担**（真实 9-slate 联合动作、两侧均有 on-policy 数据）；
OBD 只承担**估计器算术与区间覆盖**（单动作标量）。报告时必须按此主次
陈述，不得让 OBD 通过被读成"slate OPE 已验证"。

## 10. 无 A/B 条件下的最终决策规则

V2 使用三级结论，不输出二元“成功/失败”：

### A. `not_log_supported`

真实日志 overlap 或 propensity 兼容性门槛失败。判定**一律使用
§7.3 的 `overlap@target`（在 \(r=\nu_m/\mu\) 上计算）**；
`stability@alpha` 全绿**不能**使该策略脱离本等级。

该策略不得参与 RL4RS 价值排序，即使模拟器结果为正。

### B. `log_supported_but_model_fragile`

真实日志局部门槛通过，但估计器方向不一致，或学习环境间符号、
排序或悲观下界不稳定。

该策略只作为机制分析结果。

### C. `conditionally_offline_supported`

必须同时满足：

1. 真实日志诊断门槛通过（**按 `overlap@target` 判定**，§7.3）；
2. 预设估计器方向一致；
3. 多重校正后的主区间下界大于零（\(m\) 按 §7.4 计数规则，**不含
   \(\alpha\) 网格**）；
4. \(B_w\) 小于主估计器经多重校正后的下置信界；
5. 所有学习环境的方向一致（**cross-architecture stability，必要条件；
   按 §4.3 不作为独立证据加分**）；
6. 最差环境的单侧 95% 悲观下置信界大于零；
7. logger-null 和负对照通过；
8. OBD 实现校验没有未解释失败；
9. **SL→RL 已知答案检验（§4.2）没有未解释失败**，且其 quasi-experiment
   敏感性已报告；
10. **功效报告（§7.4）已在查看 frozen-test 前交付**，且本效应量处于可
    检出范围内。

即使达到 C，也只能称为优先候选，不能称为真实因果提升。

### 算法对比结论（针对 §1 第 1 个问题）

臂间结论单独分级，**不因某一臂达到 C 而自动成立**：

- `arm_comparison_inconclusive`：臂间配对区间跨零，或功效不足；
- `arm_comparison_directional`：方向一致但多重校正后下界跨零；
- `arm_comparison_supported`：臂间配对下界大于零、跨环境方向一致、
  且两臂均不属于 `not_log_supported`。

只有 `arm_comparison_supported` 才可写"在本协议范围内，TSFM 特征带来
一致正向增益"。任何情况下都不得省略"在拟合环境内 + 日志局部支持下"
这一限定。

## 11. V2 实验编号

编号按依赖顺序重排（括号内为本次修订前的旧编号，便于对照既有脚本命名）：

- E0：RL4RS 九字段解析、数据与时间支持审计；
- E1：官方 propensity 重构和 logger-null；
- **E2（新增）：三臂预测层** —— A/B/C 的 scorer 训练与预测精度主表
  （WMAPE、\(R^2\)、MAE、逐商品与销量分层；zero-shot 与 fine-tuned 分列；
  iso-adaptation-budget 披露）；
- **E3（新增）：功效分析** —— 在 environment/validation 折上估计日聚类
  方差，给出臂内与臂间配对的 MDE；**必须在任何 frozen-test 评价之前完成**；
- E4（原 E2）：三臂局部候选策略、`overlap@target` 与 `stability@alpha`
  双诊断、真实日志估计器面板；
- E5（原 E3）：context segments 与人群分布稳定性；
- E6（原 E4）：三个学习环境的拟合、校准和 transport test；
- **E7（新增）：SL→RL 已知答案 slate 级 OPE 检验** —— 双向估计、
  区间重叠、quasi-experiment 时间混淆敏感性；
- E8（原 E5）：多环境 paired policy rollout，**含臂间配对差**；
- E9（原 E6）：环境间策略排序、悲观值和敏感性；
- E10（原 E7）：OBD estimator calibration；
- E11（原 E8）：负对照、消融、最终证据分级**与臂间对比分级**。

## 12. 实现状态与命令

以下 V1 组件可以复用：

```bash
python scripts/run_rl4rs_prepare.py
python scripts/run_rl4rs_propensity.py
python scripts/run_rl4rs_local_policy.py
python scripts/run_obd_calibration.py
```

V2 仍需实现以下职责，名称是预定接口：

```bash
python scripts/run_v2_rl4rs_features.py
python scripts/run_v2_forecast_arms.py        # E2 三臂 scorer 与预测主表
python scripts/run_v2_power_analysis.py       # E3 MDE，须早于 frozen-test
python scripts/run_v2_local_ope.py            # E4 含 overlap@target 双诊断
python scripts/run_v2_environment_fit.py
python scripts/run_v2_environment_transport.py
python scripts/run_v2_sl_to_rl_check.py       # E7 已知答案 slate OPE
python scripts/run_v2_environment_rollout.py  # E8 含臂间配对差
python scripts/run_v2_arm_comparison.py       # 臂间分级
python scripts/run_v2_negative_controls.py
python scripts/validate_v2_artifacts.py
```

`run_rl4rs_forecasting.py`、`rl4rs_forecasting.py` 与 V1 的 Chronos/
经典基线代码可直接复用为 E2 的 B、C 臂打分来源。

在这些脚本、测试和产物存在之前，不得把 V2 标为已完成。

## 13. 预定产物

所有 V2 产物写入 `artifacts/v2/`：

- `V2_EXPERIMENT_REPORT.md`；
- RL4RS 特征、propensity 和时间切分审计；
- **三臂预测精度主表（A/B/C，zero-shot 与 fine-tuned 分列）**；
- **功效分析报告（臂内与臂间 MDE，须带生成时间戳早于 frozen-test）**；
- 真实日志局部支持主表（**`overlap@target` 与 `stability@alpha` 并列**）；
- 环境拟合与 policy-shift transport 表；
- **SL→RL 已知答案检验表（双向、区间重叠、时间混淆敏感性）**；
- 多环境 rollout 与策略排序表（**含臂间配对差栏**）；
- **臂间对比分级表与预测排名/决策排名翻转表**；
- OBD estimator calibration 表；
- 负对照与证据分级表；
- 软件版本、随机种子、数据和 checkpoint 哈希；
- **算力披露表（各臂训练时间、超参试验数、外部预训练算力分列）**。

重复级输出必须保留，不能只保存聚合表。

## 14. 论文允许与禁止的表述

允许：

> The candidate is conditionally supported by local logged-data
> diagnostics and shows consistent gains across independently fitted
> RL4RS-calibrated environments.

允许：

> The reported rollout values are internal to the learned environments
> and are not estimates of identified real-world causal uplift.

禁止：

> The policy is proven to increase real-world GMV.

禁止：

> The learned environment replaces randomized experimentation.

允许（算法对比，仅在 `arm_comparison_supported` 时）：

> Within the fixed-candidate reranking protocol, adding TSFM demand
> forecasts to the same personalized base scorer yields a consistently
> positive paired Delta-GMV relative to classical forecast features across
> all fitted RL4RS-calibrated environments, under local logged-data support.

允许（预测与决策不一致时，这是结果而非失败）：

> The TSFM arm does not improve forecast accuracy over a seasonal-naive
> baseline, yet its induced policy ranking differs; forecast-metric ranking
> and policy-value ranking are reported separately.

禁止：

> TSFM is a better recommender.

禁止：

> Agreement across the three fitted environments constitutes independent
> external validation.

## 15. 完成标准

V2 只有在以下条件全部满足后才完成：

1. 新字段解析、时间切分和数据哈希测试通过；
2. 四类估计器具有独立单元测试；
3. 三个环境均通过 held-out factual calibration；
4. Slate-RL transport 结果完整报告，包括失败；
5. rollout 使用独立评价环境和配对随机数；
6. 所有负对照通过；
7. OBD 的覆盖率和失败模式完整保留；
8. 主表可从重复级数据完全重建；
9. 自动验证脚本通过；
10. 报告严格遵守无随机 A/B 的结论边界；
11. **三臂（A/B/C）均已实现且共享 reranker、候选集、\(\alpha\) 与评价
    请求，附加特征进入方式逐字相同，iso-adaptation-budget 已披露**；
12. **臂间配对差已报告，且预测排名与决策排名的翻转情况已报告**；
13. **功效报告存在且时间戳早于任何 frozen-test 评价**；
14. **筛选门槛按 `overlap@target` 判定，`stability@alpha` 单独列出且未
    被用于支持性判定**；
15. **多重校正的 \(m\) 计数规则已记录，且不含 \(\alpha\) 网格**；
16. **SL→RL 已知答案检验完成，含双向估计与时间混淆敏感性**；
17. **全文未使用"独立环境验证"一类表述（改为 cross-architecture
    stability）**。

## 16. 修订记录

**2026-07-27 复核修订**（五项，均为执行前必须落地）：

1. **补回算法对比（研究目的）**：V2 初稿中 TSFM/预测出现 0 次、\(\nu\)
   未定义、E 编号无预测实验 —— 协议只剩"怎么量"而没有"量什么"。现新增
   §6.1 三臂（A base / B base+传统预测 / C base+TSFM 预测）、§1.1 臂间
   配对 estimand、§8.5 臂间报告、E2 预测层实验、§10 臂间分级，并写入
   公平性铁律（TSFM 必须作为同一个性化底座上的附加特征）与
   iso-adaptation-budget（自 V1 承继）。
2. **修补筛选门槛失效**：§7.3 六个门槛在 mixture 权重上会随
   \(\alpha\to0\) 自动通过，使 §10 等级 A 可被 \(\alpha\) 刷过。现规定
   门槛一律在 \(r=\nu_m/\mu\)（`overlap@target`）上判定，mixture 诊断
   降为 `stability@alpha` 仅作部署风险指标。
3. **修正 \(\alpha\) 的统计地位**：Delta-IPS 对 \(\alpha\) 精确线性 ⇒
   t 统计量与 \(\alpha\) 无关。故 \(\alpha\) 网格不计入多重校正 \(m\)
   （原按 8 点校正为过度校正），并新增 E3 功效分析前置步骤（frozen-test
   仅约 26 个日聚类，须先给出 MDE，缺乏功效不得解释为证据为负）。
4. **限定多环境一致性的证据强度**：三环境拟合于同一份日志、共享未观测
   混淆，其一致只证明 cross-architecture stability，不构成独立证据。
   §4.3/§8.1 改名并降级为必要条件，§14 增加对应禁止表述。
5. **升格 SL→RL 为主要 slate 级 OPE 验证**：RL4RS 自带两个 behavior
   policy 且两侧均有 on-policy 数据，构成唯一"已知答案"的真实 9-slate
   检验，强于单动作标量的 OBD。新增 §4.2 双向检验、E7、§9 主次分工，
   并明确其为 quasi-experiment（时间混淆敏感性必须报告）。

## 17. 方法来源

- [RL4RS 官方环境与数据](https://github.com/fuxiAIlab/RL4RS)
- [Local Policy Improvement](https://arxiv.org/abs/2212.11431)
- [SimGym](https://arxiv.org/abs/2605.19219)
- [SimPersona](https://arxiv.org/abs/2605.14205)
- [ShopGym](https://arxiv.org/abs/2605.16116)
- [Additive Control Variates for OPE](https://arxiv.org/abs/2602.14914)
