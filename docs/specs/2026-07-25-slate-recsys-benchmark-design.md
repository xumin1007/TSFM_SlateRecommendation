# 固定候选集内的 Slate Reranking 基准：V1 研究设计

> **历史版本说明（2026-07-26）：** 本文件中的 CGPZ 主实验已被
> [`../plans/2026-07-26-rl4rs-v1-redesign.md`](../plans/2026-07-26-rl4rs-v1-redesign.md)
> 取代。当前 V1 以 RL4RS-Slate 为主数据、OBD 为标量 OPE 校验，
> CGPZ 不进入主实验。本文件保留用于追踪原始设计决策。

> 日期：2026-07-26
>
> 状态：V1 研究范围已收紧；数值超参数仍需在实现计划中最终冻结
>
> 相关文档：[附录 A：模拟器与 OPE 规范](2026-07-25-appendix-A-simulator-spec.md)；[附录 B：真实数据与 reward 审计](2026-07-25-appendix-B-retail-reward-audit.md)

## 0. V1 的研究问题

第一版只研究：

\[
\boxed{\text{固定候选集 }R_t(M)\text{ 内的 ordered slate reranking}}
\]

对每个到达请求 \(t\)，候选集合 \(R_t(M)\) 已经给定。算法从中选择并排序 \(K\) 件商品：

\[
S_t=(i_{t,1},\ldots,i_{t,K}),\qquad
i_{t,j}\in R_t(M),\qquad i_{t,j}\neq i_{t,k}.
\]

V1 集中回答两个问题：

1. 更好的需求预测和显式商品交互建模，能否提高最终 slate recommendation 的策略价值？
2. 只观察历史 logging policy 产生的日志时，IPS、SNIPS、DR 能否可靠测出这种提升？

这项工作借鉴 *A Bitter Lesson for Retail Demand Forecasting* 的核心实验思想：把不同复杂度、不同训练方式的预测方法放在统一协议下比较，并把预测误差与实际决策结果分开报告。

本研究进一步增加“决策层”：预测分数不是终点，而是 slate policy 的输入。因此，预测更准不自动等于推荐价值更高，必须同时评估 prediction、policy value 与 OPE reliability。

### 0.1 V1 保留的内容

| 模块 | V1 内容 |
|---|---|
| 决策问题 | 固定 \(R_t(M)\) 内选择并排序 \(K\) 件商品 |
| 模拟环境 | 一个透明的结构化模拟器 |
| 真实 OPE 锚点 | Open Bandit Dataset（OBD） |
| 真实需求预测锚点 | CGPZ（44 个 SKU、100 周的公开零售数据） |
| 预测方法 | 传统基线与 TSFM 的统一比较 |
| slate policies | Uniform、logging policy、Top-K、交互感知策略 |
| OPE estimators | IPS、SNIPS、DR |
| 主要输出 | 预测指标、策略价值、regret、OPE 误差与置信区间 |

### 0.2 V1 暂时推迟的内容

- 完整的 \(N\to L\to M\to K\) 召回—粗排—重排链路；
- KuaiRand random-slot item-value 实验；
- RetailRocket、Taobao、Alimama 等多数据集并行实验；
- 三个复杂环境族的全部实现与跨环境胜负统计；
- MIPS、PI、MR、回归式 OPE 等扩展估计器；
- Phase-2 的库存、反馈循环和长期用户价值。

这些内容仍是后续研究路线，但不参与 V1 的主结论。历史标签 `arch-frozen-v7` 保存的是较完整的长期架构；本文件从 2026-07-26 起取代它，作为 V1 的实施范围。

## 1. Setting、可观测信息与 estimand

### 1.1 单次请求

一次请求包含用户、时间、固定候选集合及可供策略使用的特征：

\[
x_t=\left(u_t,t,R_t(M),\widehat{\mathbf d}_t,
\text{item/user/context features}\right).
\]

其中，\(\widehat{\mathbf d}_t\) 是需求模型对候选商品的预测。不同预测模型必须在同一请求、同一候选集和同一信息截止时间上比较。

在模拟器中还存在不可被策略直接读取的真状态：

\[
z_t=\left(\mathbf d_t,\mathbf m_{u_t},
\text{true interactions},\text{outcome noise}\right).
\]

区分 \(x_t\) 与 \(z_t\) 是为了防止信息泄漏。策略只能使用上线时可观测的 \(x_t\)，模拟器和评估程序才可以使用 \(z_t\) 计算真实期望 reward。

### 1.2 策略与动作空间

策略 \(\pi(S\mid x)\) 对所有合法有序 slate 给出概率。固定候选集内的动作数为：

\[
|\mathcal S(R_t)|=P(M,K)=\frac{M!}{(M-K)!}.
\]

任何参与 IPS、SNIPS 或 DR 的 target policy 都必须能计算：

\[
\pi(S_t\mid x_t).
\]

logging policy 必须记录整页 slate propensity：

\[
\mu(S_t\mid x_t)>0
\quad\text{whenever}\quad
\pi(S_t\mid x_t)>0.
\]

V1 不估计候选集合 \(R_t(M)\) 如何产生，也不对 \(R_t(M)\) 之外的商品价值作推断。

### 1.3 策略价值

主要 estimand 是固定候选集分布下的一步期望价值：

\[
V(\pi)
=
\mathbb E_{x_t}
\left[
\sum_{S\in\mathcal S(R_t)}
\pi(S\mid x_t)\,q(S,x_t)
\right],
\]

其中

\[
q(S,x)=\mathbb E[Y\mid S,x]
\]

是给定请求和 slate 的条件期望 reward。

模拟器主实验用独立 on-policy rollout 得到 \(V_{\mathrm{rollout}}(\pi)\)。这是真值参考，不依赖 IPS 权重。

小动作空间可穷举得到精确 \(\mathrm{oracle}_M\) 与 true regret：

\[
\operatorname{regret}_M(\pi)
=
V(\mathrm{oracle}_M)-V(\pi).
\]

大动作空间只能得到 best-known policy 时，应报告 approximate regret 或 gap-to-best-known，不得称为 ground-truth regret。

### 1.4 预测效应与交互效应

在同一训练环境、同一评估请求与同一候选集内，定义方法 \(m\) 相对 Top-K 的策略优势：

\[
A_{m,e,\gamma}
=
V_e\!\left(\pi_m^{\operatorname{Train}_m(D_{e,\gamma})}\right)
-
V_e(\pi_{\mathrm{TopK}}).
\]

交互带来的优势变化定义为：

\[
I_{m,e,\gamma}
=
A_{m,e,\gamma}-A_{m,e,0}.
\]

它回答“当真实世界出现商品替代或互补时，交互感知方法相对 Top-K 的优势是否改变”。它不是跨数据源相减，也不预设随 \(\gamma\) 单调增加。

## 2. 三个证据来源及其边界

### 2.1 透明结构模拟器

模拟器同时提供：

- 完整请求状态；
- 已知的 logging propensity；
- slate 的随机 reward；
- 可精确计算的条件期望 reward；
- target policy 的独立 rollout value；
- 可控制的需求误差、位置偏差与商品交互强度。

它是回答策略价值、regret 和 OPE bias/RMSE/coverage 的主环境。它提供内部真值，但不是对某个平台现实行为的证明。

### 2.2 OBD：真实日志中的 OPE 校准

OBD 提供已知随机化机制、logged action、propensity 和 reward，可用于检查 IPS、SNIPS、DR 能否恢复已知 on-policy policy value。

OBD 是单步 bandit 数据，不等价于零售 slate。它校准的是 OPE 实现与有限重叠下的统计行为，不验证商品交互、需求预测或完整页面价值。

### 2.3 CGPZ：真实零售需求预测

CGPZ 用于比较传统预测模型与 TSFM，评估它们对商品销量的预测能力。主要预测指标为 WMAPE 与 \(R^2\)，并按时间切分，禁止使用未来信息。

CGPZ 没有可识别的 slate logging policy、完整候选集或整页 propensity，因此不能直接给出真实 slate policy value。

V1 的预测—决策桥接采用半合成协议：

1. 各模型在 CGPZ 历史上训练并产生 out-of-sample 需求预测；
2. 把这些预测作为固定-\(M\) reranking policy 的需求输入；
3. 在共享的结构模拟器或基于真实需求轨迹校准的半合成环境中评估策略价值；
4. 明确称为 semi-synthetic value，不称为真实平台因果价值。

## 3. 对比算法

### 3.1 需求预测模型

V1 至少包含三类方法：

| 类别 | 代表方法 | 作用 |
|---|---|---|
| 朴素基线 | Last Value、Seasonal Naive、Moving Average | 检查复杂模型是否真正超过简单规律 |
| 传统统计/机器学习 | ETS/Prophet、树模型或全局回归模型 | 提供强传统基准 |
| TSFM | 至少一个公开、可复现的 zero-shot 模型；资源允许时增加 fine-tuning | 检验预训练规模和迁移是否带来收益 |

最终模型清单、超参数预算和可用协变量必须在运行前冻结。所有模型采用相同 train/validation/test 时间窗和相同预测 horizon。

若某个 TSFM 无法使用价格、促销等协变量，应设立两条赛道：

- 仅历史目标值的公平赛道；
- 使用各模型原生能力的实用赛道。

### 3.2 Slate policies

V1 的主策略为：

1. **Uniform policy**：在 \(P(M,K)\) 个合法 slate 上均匀采样，用作随机下界和支持检查。
2. **Logging policy \(\mu\)**：历史数据采集策略，也作为 \(\pi=\mu\) 的 null test target。
3. **Top-K policy**：按单品预测分数排序，忽略商品间交互。
4. **Interaction-aware policy**：优化单品预测价值、位置与 pairwise interaction 的联合 slate 目标。
5. **Oracle\(_M\)**：只在模拟器中使用真状态，为小规模 regret 提供上界；不属于可部署方法。

Top-K 与 interaction-aware policy 必须使用同一需求预测、同一候选集和同一可观测特征。二者的差异应尽量只来自“是否显式优化 slate 交互”。

Top-K 与 interaction-aware policy 均保留确定性版本和温度软化的随机版本。确定性策略用于回答最终最优排序问题；随机版本用于扫描 target/logger overlap。两种版本不得在看到 OPE 结果后互换。

### 3.3 Logging policy

V1 使用可计算整页概率的随机 logging policy。默认采用 mixture：

\[
\mu(S\mid x)
=
(1-\epsilon)\mu_{\mathrm{PL}}(S\mid x)
+
\epsilon\frac{1}{P(M,K)}.
\]

\(\mu_{\mathrm{PL}}\) 是依据 logging scores 逐位置、无放回采样的 Plackett--Luce 分布。Uniform 分量保证固定-\(M\) 动作空间中的正支持。

记录内容至少包括：

\[
(x_t,R_t(M),S_t,\mu(S_t\mid x_t),Y_t).
\]

propensity 是“整页 slate 的概率”，不能把 mixture 后的逐位置边际概率错误相乘。

### 3.4 OPE estimators

V1 headline 只保留三个核心估计器：

- IPS；
- SNIPS；
- cross-fitted DR。

DM 和 exact replay 只作程序检查或辅助消融，不作为主要策略基线。MIPS、PI、MR 等方法推迟到扩展研究。

## 4. V1 结构模拟器的建模假设

以下假设的目的，是构造透明、可控且能检查 OPE 的实验环境。它们不是对真实淘宝或任一平台行为机制的事实声明。

### 4.1 需求模型：分两阶段实现

初始代码检查版只有：

\[
\log d_{i,t}=a_i+\eta_{i,t}.
\]

它适合验证代码、propensity、slate reward 与 oracle，但没有真正的时间动态，不能支撑 TSFM headline 结论。

正式 V1 主实验至少升级为：

\[
\log d_{i,t}
=
a_i+\rho_d\log d_{i,t-1}
+g_{\mathrm{season}}(t;c_i)
+g_{\mathrm{promotion}}(i,t)
+\kappa_{c_i,t}
+\eta_{i,t},
\]

并加入零膨胀或间歇性需求。这里 \(\kappa_{c_i,t}\) 表示类别共同冲击。

趋势、更丰富的季节性、库存与断货可以作为后续增强。正式主实验前，必须验证生成序列的零比例、自相关、季节性强度和长尾程度是否覆盖 CGPZ 的经验范围。

### 4.2 用户偏好模型

透明基线采用：

\[
m_{u,i}
=
\frac{\boldsymbol\theta_u^\top\boldsymbol\phi_i}{\sqrt d}
+W_{\mathrm{cat}}[z_u,c_i].
\]

缩放 \(1/\sqrt d\) 用于避免 \(d=16\) 时内积方差过大、sigmoid 大量饱和。还需通过截距或响应温度校准整体 CTR 和各位置 CTR。

该 DGP 与 MF/BPR/双塔存在结构相似性，因此只适合做透明基准，不能单独证明 embedding 类算法普遍最好。非线性、GBDT、session/history-dependent preference 属于后续环境稳健性实验。

### 4.3 位置曝光模型

V1 主模型采用 Position-Based Model：

\[
e_j=\rho_{\mathrm{pos}}^{j-1}.
\]

它简单、可解释，且便于精确计算期望 reward。位置效应只通过 \(e_j\) 进入，不另加一个位置效用 \(b_j\)，以免重复计算。

PBM 不描述点击后停止、滚动深度或单次选择。cascade、MNL 与 \(\rho_{\mathrm{pos}}=1\) 的敏感性实验列入后续，不作为 V1 首次可运行版本的阻断项。

### 4.4 商品交互模型

透明基线使用预先声明的符号关系：

\[
s(i,k)=
\begin{cases}
-1,& c_i=c_k,\\
+1,& (c_i,c_k)\text{ 属于预设互补类别对},\\
0,& \text{其他}.
\end{cases}
\]

它构造可控的替代/互补世界，不是从真实商品关系中估计出的事实。同类别不必然替代，不同类别也不必然互补。

正式 V1 至少扫描：

\[
\gamma_0\in\{0,0.25,0.5,1.0\}.
\]

低秩连续交互、随机 pair effects 与非线性神经交互推迟到后续稳健性研究。

## 5. V1 实验

### 5.1 E0：代码与机制检查

使用当前平稳需求版本，检查：

- 同一 `RequestContext` 是否被 logging score 与 reward 共用；
- policy sampling 与 \(\log\pi(S\mid x)\) 是否一致；
- context、policy 与 outcome RNG 是否相互独立；
- \(\gamma_0=0\) 时条件期望是否可加；
- \(\pi=\mu\) 时 IPS/DR 是否恢复 logging value；
- 小规模 oracle 是否带 exhaustive certificate。

E0 通过只说明实现正确，不形成论文 headline。

### 5.2 E1：CGPZ 需求预测比较

在固定时间切分和预测 horizon 下比较朴素、传统模型与 TSFM。报告总体指标、分商品/类别/销量层级指标，以及运行时间和训练方式。

必须区分：

- zero-shot；
- fine-tuned；
- from-scratch；
- 使用或不使用未来已知协变量。

### 5.3 E2：固定-\(M\) 策略价值

在同一批评估请求上，把各需求模型的 out-of-sample 预测分别输入 Top-K 和 interaction-aware policy。

CGPZ 只有 44 个 SKU。CGPZ 桥接实验使用全体 44 个 SKU，或使用共享的 \(M\le44\) 子集；不得为了套用 \(M=50\) 而复制商品。较大的 \(M\) 只在结构模拟器中运行。

独立 rollout 评估：

- \(V_{\mathrm{rollout}}(\pi)\)；
- 相对 logging 与 Top-K 的 uplift；
- true/approximate regret\(_M\)；
- 方法排序；
- 预测误差与决策价值的关系；
- \(A_{m,e,\gamma}\) 与 \(I_{m,e,\gamma}\)。

这一步回答“预测更准和交互建模是否带来决策收益”。

**半合成桥的效度敏感性（复核补充，2026-07-26）。** “CGPZ 预测更准 → 模拟器 policy value 更高”这条链，只有当模拟器需求→点击→reward 的**耦合**够真实时才成立。除已列的预测噪声 \(\sigma\) 外，必须把**需求—效用耦合 \(\alpha\) 与响应温度**纳入扫描，并报告：预测误差与决策价值的相关性、以及“预测模型排名 → 策略价值排名”的翻转率，**是否随 \(\alpha\)/响应温度稳定**。若某个预测提升只在窄区间的 \(\alpha\) 下才转成决策收益，应判定为 simulator artifact，不得写成一般性发现。

### 5.4 E3：固定-\(M\) OPE

用 logging policy 生成历史日志，再用 IPS、SNIPS、DR 估计 E2 中固定 target policies 的价值。

以独立 rollout value 为 reference，报告 OPE bias、RMSE、coverage、ESS 和失败率。目标策略必须在看测试 reward 前冻结。

### 5.5 E4：OBD 外部校准

在 OBD 已知 logging propensity 与 on-policy buckets 上复现 IPS、SNIPS、DR。比较 OPE 估计与对应 on-policy value。

此实验只支持“OPE 实现和统计行为通过了一个真实 bandit 锚点”，不支持“真实零售 slate uplift 已被识别”。

**主次要讲清（复核补充，2026-07-26）。** OBD 是单步 bandit，只校验 IPS/SNIPS/DR 的**标量算术**；\(P(M,K)\) 整页 slate-OPE 的正确性**主要**由 E0 的 \(\pi=\mu\) null test 保证，OBD 只是“估计器算术在真实随机化数据上的 smoke test”。报告 E4 时不得让读者误读为“OBD 过 = slate-OPE 无偏”。

## 6. Metrics

### 6.1 预测能力

主要指标：

\[
\operatorname{WMAPE}
=
\frac{\sum_t|y_t-\widehat y_t|}
{\sum_t|y_t|},
\]

\[
R^2
=
1-
\frac{\sum_t(y_t-\widehat y_t)^2}
{\sum_t(y_t-\bar y)^2}.
\]

零销量较多时，补充 MAE、zero/non-zero 分层指标与按商品聚合结果。\(R^2\) 可以为负，表示模型不如直接预测测试集均值这一参考。

### 6.2 决策能力

主要报告：

- rollout policy value；
- 相对 logging policy 的 uplift；
- 相对 Top-K 的 advantage；
- regret\(_M\) 或 gap-to-best-known；
- 方法的 Kendall rank correlation；
- 预测模型排名与策略价值排名的翻转率。

最高业务 reward 的准确命名取决于模拟器输出。若使用 \(\text{price}\times\text{buy}\)，它是 GMV，不是利润、扣退货收入或 gross revenue。

### 6.3 OPE 可靠性

对 estimator \(h\)：

\[
\operatorname{Bias}(h)
=
\mathbb E[\widehat V_h]-V_{\mathrm{rollout}},
\]

\[
\operatorname{RMSE}(h)
=
\sqrt{\mathbb E
\left[
(\widehat V_h-V_{\mathrm{rollout}})^2
\right]}.
\]

同时报告：

- 95% CI empirical coverage；
- coverage 本身的二项置信区间是否包含 0.95；
- CI 平均宽度；
- effective sample size：

\[
\operatorname{ESS}
=
\frac{(\sum_t w_t)^2}{\sum_t w_t^2};
\]

- 最大权重、权重分位数和有限值失败率。

ESS 低说明固定-\(M\) OPE 结果不可靠，但不否定独立 rollout 得到的模拟器策略价值。

## 7. 实验公平性与效度边界

### 7.1 时间与信息边界

- 所有需求模型按时间切分；
- validation 只用于超参数与 checkpoint 选择；
- test reward 不参与模型、policy 或 OPE estimator 选择；
- 促销和价格只有在服务时已知，才能作为预测特征；
- 同一评估请求在各方法间配对复用。

### 7.2 计算预算

每类模型应冻结：

- 最大训练时间；
- 超参数试验数；
- 随机种子；
- early stopping 规则；
- 硬件；
- 失败与缺失结果的处理。

预训练模型同时报告预训练来源与当前实验新增计算，避免把 zero-shot、fine-tuning 和 from-scratch 混为同一种训练成本。

### 7.3 模拟器效度

第一层是程序效度：公式、propensity、oracle、随机数和 OPE null test 正确。

第二层是行为校准：需求统计量覆盖 CGPZ 的经验范围，CTR 与位置曲线覆盖 OBD 或公开资料中的合理范围。

第三层是稳健性：V1 至少扫描需求噪声、交互强度、logging 随机性和候选集规模。跨 PBM/cascade/MNL 与跨交互族的结论属于后续增强。

任何结论都必须写成“在预先声明的环境与参数范围内”，不能把模拟器内部结果直接外推为真实平台因果效应。

## 8. V1 主表

### 表 1：CGPZ 预测能力

模型、训练方式、是否使用协变量、WMAPE、\(R^2\)、MAE、运行时间。

### 表 2：模拟器中的策略价值

需求模型、slate policy、\(\gamma_0\)、rollout value、uplift、regret\(_M\)、\(A\)、\(I\)。

### 表 3：模拟器中的 OPE

target policy、logger distance、estimator、\(\widehat V\)、bias、RMSE、coverage、CI width、ESS。

### 表 4：OBD 外部校准

policy pair、estimator、on-policy reference、OPE estimate、error、coverage、ESS。

主结论必须同时查看表 1 和表 2。表 3、表 4 说明离线评估是否值得信任，不能替代策略价值本身。

## 9. V1 实施顺序

1. 完成透明模拟器 E0，包括统一请求状态、policy probability、RNG 分离和 exhaustive oracle；
2. 把用户—商品内积改为 \(1/\sqrt d\) 缩放，并完成 CTR 校准；
3. 实现 IPS、SNIPS、cross-fitted DR 与 rollout reference；
4. 在 OBD 完成 OPE 外部校准；
5. 完成 CGPZ 数据审计、时间切分和传统模型/TSFM 预测比较；
6. 升级为正式时间需求 DGP，并校准零比例、自相关、季节性和长尾；
7. 实现 Top-K 与 interaction-aware policy；
8. 运行 E2/E3，生成四张主表与稳健性分析。

初始 \(\log d_{i,t}=a_i+\eta_{i,t}\) smoke test 只属于第 1 步，不能单独作为正式 TSFM 主实验完成的证据。

**状态一致性守则（复核补充，2026-07-26）。** 论文/文档中任何“当前实现状态”“通过测试数”必须与实际提交状态（分支、commit、测试数）一致。截至 V1 数值试验完成，代码分支 `codex/v1-numerical-experiments` 已按上述顺序完成 E0–E4、正式时序 DGP、可观测 interaction-aware policy、四张主表和跨表验收，**73 项测试全绿**。结果报告为 `artifacts/v1/V1_EXPERIMENT_REPORT.md`。守则本身不变：状态须核对 `git log` 与 `pytest`，且模拟器结果、半合成 value 和 OBD 标量校准不得越过各自的证据边界。

**首次 V1 结果摘要。** CGPZ 原生协变量赛道中，zero-shot Chronos-2-small 得到 WMAPE \(0.520\)、\(R^2=0.667\)，优于本次传统基线；在结构模拟器与 CGPZ 半合成桥的正交互单元中，learned interaction policy 通常优于 Top-K，但在 \(\gamma_0=0\) 时平均优势约为零。另一方面，CGPZ 桥的预测质量→policy value 排名对需求耦合与响应温度不稳定，OBD 的 all/women campaign 覆盖率门槛失败，模拟器 overlap-pressure 单元的点覆盖率为 \(0.867\)–\(0.900\)。这些负面结果保留在主表和报告中。

## 10. 后续扩展路线

V1 完成后，再按证据需求逐项增加：

1. cascade、MNL、无位置偏差；
2. 低秩、随机和非线性交互；
3. session/history-dependent preference；
4. 第二、第三模拟环境族；
5. KuaiRand random-slot item-value 锚点；
6. RetailRocket/Taobao/Alimama 的补充预测或事实拟合；
7. 完整 \(N\to L\to M\to K\) 召回链路；
8. 长期反馈、库存、断货和用户留存。

增加某项扩展前，必须说明它解决哪个现有效度风险。不能只为了扩大数据集或算法数量而增加实验。

## 11. 版本记录

- 2026-07-25：形成包含完整召回、多数据源、多环境族和动态反馈的长期架构。
- 2026-07-26：V1 收紧为固定 \(R_t(M)\) 内的 slate reranking。
- 2026-07-26：保留透明模拟器、OBD、CGPZ、四类主策略和 IPS/SNIPS/DR；其余移入后续扩展。
- 2026-07-26：明确当前平稳需求仅用于 smoke test；正式主实验需加入时间动态与间歇性需求。
- 2026-07-26：用户偏好改为 \(1/\sqrt d\) 缩放，并把 PBM 与符号交互明确为可控实验假设。
