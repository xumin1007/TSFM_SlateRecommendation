# 附录 A：V1 固定候选集模拟器与 OPE 规范

> **当前校准说明（2026-07-26）：** 模拟器结构仍适用，但原 CGPZ
> 校准已由
> [`../plans/2026-07-26-rl4rs-v1-redesign.md`](../plans/2026-07-26-rl4rs-v1-redesign.md)
> 中的 RL4RS pre-test 时间统计校准取代；五类时序机制全部保留。

> 日期：2026-07-26
>
> 适用范围：固定 \(R_t(M)\) 内的 ordered slate reranking
>
> 状态：结构与证据边界已冻结；正式需求 DGP 的数值校准待实现

## A.1 范围与基本对象

V1 不模拟召回和粗排。对每个请求 \(t\)，环境直接给出共享候选集：

\[
R_t(M)=\{i_{t,1},\ldots,i_{t,M}\}.
\]

所有方法都在同一个 \(R_t(M)\) 内选择并排序 \(K\) 件商品：

\[
S_t=(i_{t,1},\ldots,i_{t,K}),
\qquad
|\mathcal S(R_t)|=P(M,K).
\]

因此，V1 识别的是固定候选集内的 reranking policy value。它不识别候选集生成机制，也不评价 \(R_t(M)\) 外的召回损失。

### A.1.1 单一请求状态

一次请求由不可变的 `RequestContext` 表示：

\[
\mathrm{ctx}_t=
\left(
u_t,t,R_t(M),
\log\mathbf d_t,
\mathbf m_{u_t},
\widehat{\mathbf s}_t,
\text{item/context features}
\right).
\]

同一份 \(\log\mathbf d_t\) 和 \(\mathbf m_{u_t}\) 必须同时用于：

- 生成 logging scores；
- 计算 slate 的条件期望 reward；
- 生成随机 click/buy outcome。

禁止 logger 和 reward 各自重新采样一份需求或偏好，否则会形成两个不一致的世界。

### A.1.2 策略可见与不可见信息

策略可使用：

\[
x_t=
\left(
u_t,t,R_t(M),
\widehat{\mathbf s}_t,
\text{servable features}
\right).
\]

策略不可直接使用：

\[
\log\mathbf d_t,\quad
\mathbf m_{u_t},\quad
\text{true pair effects},\quad
\text{outcome noise}.
\]

这些真状态只供模拟器、oracle 和评估程序使用。

### A.1.3 两阶段实验

| 阶段 | 需求过程 | 用途 | 是否可形成主结论 |
|---|---|---|---|
| V1a smoke test | \(\log d_{i,t}=a_i+\eta_{i,t}\) | 检查代码、policy、reward、propensity、oracle | 否 |
| V1 main | AR + seasonality + promotion + category shock + intermittent demand | TSFM 与传统模型、预测—决策、OPE 主实验 | 是 |
| 后续扩展 | 多环境族、库存、断货、长期反馈 | 外部稳健性与长期价值 | 否，除非另行预注册 |

## A.2 世界、用户与商品

### A.2.1 商品

每个商品 \(i\) 至少有：

- 基础需求截距 \(a_i\)；
- 类别 \(c_i\)；
- embedding \(\boldsymbol\phi_i\in\mathbb R^d\)；
- 价格 \(p_{i,t}\)；
- 促销状态 \(r_{i,t}\)；
- 可选品牌、毛利或库存属性。

V1 的价格分布只作边际校准，不宣称与任何真实数据集的完整联合分布一致。

### A.2.2 用户

每个用户 \(u\) 至少有：

- embedding \(\boldsymbol\theta_u\in\mathbb R^d\)；
- 用户群体 \(z_u\)；
- 价格敏感度 \(\lambda_u\)；
- 可选的购买阈值或响应温度。

用户、商品和请求由命名随机流生成。给定配置与 master seed，结果必须可复现。

### A.2.3 候选集

V1 可采用两种候选集生成方式：

1. 从可售目录随机或分层抽取 \(M\) 件；
2. 使用与 reward 分离的预先生成候选池。

候选集生成不是比较对象。所有 target policies 在同一请求上共享完全相同的 \(R_t(M)\)。

不得利用真实 reward 选择候选集，也不得为某个算法单独提供更容易的候选集。

## A.3 需求模型

### A.3.1 完整概念模型

零售需求的概念结构为：

\[
\log d_{i,t}
=
a_i
+g_{\mathrm{trend}}(t)
+g_{\mathrm{season}}(t;c_i)
+g_{\mathrm{promotion}}(i,t)
+\eta_{i,t}.
\]

这一结构反映商品基础销量差异、趋势、周期、促销与随机波动。对数尺度便于表达非负、右偏和随均值增大的波动。

### A.3.2 当前已实现的 smoke-test 版本

当前代码只有：

\[
\log d_{i,t}=a_i+\eta_{i,t}.
\]

它没有：

- 时间自相关；
- 趋势和周期；
- 促销冲击；
- 大量零销量；
- 商品间共同需求冲击；
- 库存和断货。

因此它只用于检查 slate 机制与 OPE 实现。任何基于此版本得到的 TSFM 胜负都不得进入 headline。

### A.3.3 V1 主实验的最低需求 DGP

正式 V1 至少实现潜在需求状态：

\[
\ell_{i,t}
=
a_i
+\rho_d\ell_{i,t-1}
+g_{\mathrm{season}}(t;c_i)
+\beta_{\mathrm{promo}}r_{i,t}
+\kappa_{c_i,t}
+\eta_{i,t},
\]

其中：

\[
\kappa_{c,t}
=
\rho_c\kappa_{c,t-1}
+\xi_{c,t}
\]

表示类别共同需求冲击。

为产生长尾商品的间歇性需求，加入零状态：

\[
Z_{i,t}\sim\operatorname{Bernoulli}(\omega_{i,t}),
\qquad
d_{i,t}
=
(1-Z_{i,t})\exp(\ell_{i,t}).
\]

\(\omega_{i,t}\) 可依商品活跃度、类别和季节变化。零膨胀机制必须在训练数据生成前冻结，不能为迎合某个模型临时调整。

库存与断货会把潜在需求截断成观测销量。V1 主实验可先不实现，但必须把 \(d_{i,t}\) 称为潜在需求或需求强度，不能误称已识别的真实消费需求。

### A.3.4 CGPZ 校准

正式参数不得只凭直觉指定。至少对照 CGPZ 的训练部分校准下列摘要统计：

- 商品销量均值与方差的长尾；
- 零销量比例；
- lag-1 与季节 lag 的自相关；
- 类别共同波动；
- 促销期与非促销期的销量比；
- 商品间销量规模差异。

校准目标是覆盖合理经验范围，不是逐行复制 CGPZ，也不宣称恢复了其真实联合 DGP。

### A.3.5 需求预测输入

需求模型输出：

\[
\widehat d_{i,t+h}
=
f_m(\mathcal H_{i,\le t},\mathcal C_{\le t+h}),
\]

其中 \(\mathcal H\) 是历史目标值，\(\mathcal C\) 是服务时确实已知的协变量。

不同预测模型产生的 \(\widehat d\) 被送入相同的 reranking policy。真需求 \(d\) 不可作为可部署策略输入。

## A.4 用户偏好模型

### A.4.1 V1 透明基线

用户对商品的潜在匹配为：

\[
m_{u,i}
=
\frac{\boldsymbol\theta_u^\top\boldsymbol\phi_i}{\sqrt d}
+W_{\mathrm{cat}}[z_u,c_i].
\]

用户和商品 embedding 可先从标准正态分布生成。\(1/\sqrt d\) 使内积方差不随维度线性放大。

当前未缩放实现若出现 \(+10\)、\(-8\) 等极端效用，只能用于调试。正式实验前必须改为缩放形式，或给出等价的温度缩放并验证响应不大面积饱和。

### A.4.2 CTR 校准

正式运行前至少报告：

- overall click rate；
- 各位置 click rate；
- overall 与各位置 purchase rate；
- GMV 的均值、方差和长尾；
- 用户和商品层面的 click-rate 分布；
- click probability 落在 \([0.01,0.99]\) 外的比例；
- 无交互时 Top-K 与 random 的价值差。

通过全局截距和响应温度校准 CTR。不得仅凭“平均 CTR 看起来合理”忽略大量接近 0 或 1 的确定性响应。

### A.4.3 主场优势

该偏好 DGP 与 MF、BPR、双塔的表示形式相似，因此可能赋予 embedding 方法结构性优势。

V1 的正确结论边界是：

> 在一个透明的低秩偏好环境中，比较需求误差、交互建模与 OPE 的作用。

不得仅凭此环境宣布 MF、双塔或任一 embedding 方法普遍最佳。

非线性神经 reward、GBDT reward、session/history-dependent preference 和其他环境族推迟到后续稳健性研究。

## A.5 位置曝光与响应

### A.5.1 主位置模型

V1 使用 Position-Based Model：

\[
e_j=\rho_{\mathrm{pos}}^{j-1},
\qquad
0<\rho_{\mathrm{pos}}\le 1.
\]

商品越靠后，被检查的概率越低。位置效应只由 \(e_j\) 承担，不再加入位置效用 \(b_j\)。

### A.5.2 单品基础效用

当前透明实现先定义点击基础效用：

\[
B_{u,i,t}
=
\alpha\log d_{i,t}
+\beta m_{u,i}.
\]

给定后文的 slate interaction \(G_j(S,u)\)，位置 \(j\) 的点击概率为：

\[
p^{\mathrm{click}}_j(S,x)
=
e_j\,\sigma\!\left(
B_{u,i_j,t}+G_j(S,u)
\right).
\]

购买发生在点击之后，其条件概率为：

\[
p^{\mathrm{buy}\mid\mathrm{click}}_j(S,x)
=
\sigma\!\left(
B_{u,i_j,t}+G_j(S,u)
-\lambda_u\log p_{i_j,t}
-\tau_{\mathrm{buy}}
\right).
\]

因此边际购买概率为两者乘积。该两阶段响应是透明的构造假设，不是从某个真实平台识别出的用户漏斗。

当 \(\gamma_0=0\) 时，位置 \(j\) 的响应只依赖 \(i_j,j,x\)。click count、purchase count 和 GMV 的条件期望均可按位置求和。

“条件期望可加”不等于每次随机 reward 必然可加或无噪声。

### A.5.3 Reward 口径

当前 smoke test 支持 click count：

\[
Y^{\mathrm{click}}
=
\sum_{j=1}^{K}\mathrm{click}_j.
\]

并支持：

\[
Y^{\mathrm{GMV}}
=
\sum_{j=1}^{K}p_{i_j,t}\mathrm{buy}_j.
\]

正式 V1 以 simulator-internal GMV 为主、click count 为机制诊断；也可补充 purchase count。\(Y^{\mathrm{GMV}}\) 不是利润、扣退货净收入或 gross revenue。

### A.5.4 后续位置模型

以下敏感性实验推迟到 V1 主结果完成后：

- cascade model；
- 单次选择 MNL；
- 无位置偏差 \(\rho_{\mathrm{pos}}=1\)；
- 与滚动深度或点击后停止相关的 examination。

若算法只在 PBM 下获胜，应写成 PBM-specific result，不能称为稳健结论。

## A.6 商品交互模型

### A.6.1 透明符号机制

V1 的关系符号为：

\[
s(i,k)=
\begin{cases}
-1,&c_i=c_k,\\
+1,&(c_i,c_k)\in\mathcal C_{\mathrm{comp}},\\
0,&\text{其他}.
\end{cases}
\]

同类设为替代、预设类别对设为互补，只是明确的实验机制。它不声称真实商品关系必然如此。

### A.6.2 交互进入响应

位置 \(j\) 上商品 \(i_j\) 的交互修正为：

\[
G_j(S,u)
=
\frac{\gamma_0}{K-1}
\sum_{k\neq j}
s(i_j,i_k),
\]

除以 \(K-1\) 用于避免交互量级随 slate 长度机械增长。当前透明版本不让 pair effect 额外依赖 embedding、价格或品牌。

\(\gamma_0\ge0\)，正负方向由 \(s(i,k)\) 决定。V1 主扫描：

\[
\gamma_0\in\{0,0.25,0.5,1.0\}.
\]

不得预设 policy advantage 或 OPE bias 随 \(\gamma_0\) 单调变化。

### A.6.3 后续交互族

以下机制不进入 V1 第一版：

- 低秩连续 pair interaction；
- 随机 pair effects；
- 非对称交互；
- 用户依赖的互补/替代；
- 非线性神经交互；
- 与价格、品牌和数量相关的交互。

后续若结论跨这些机制稳定，才可提升对“交互建模有效”的一般性表述。

## A.7 Policy 接口与对比策略

### A.7.1 统一接口

每个随机策略必须实现：

```text
sample(ctx, rng) -> ordered slate
log_probability(slate, ctx) -> log π(slate | ctx)
```

确定性策略也必须定义其概率：选中的 slate 概率为 1，其他 slate 为 0。若与 logger 支持不重合，则 OPE 必须明确失败，而不是把缺失概率补成小正数。

### A.7.2 Logging policy

默认 logger 为：

\[
\mu(S\mid x)
=
(1-\epsilon)\mu_{\mathrm{PL}}(S\mid x)
+
\epsilon\frac{1}{P(M,K)}.
\]

\(\mu_{\mathrm{PL}}\) 依据 logging scores 逐位置无放回采样：

\[
\mu_{\mathrm{PL}}(S\mid x)
=
\prod_{j=1}^{K}
\frac{\exp(\ell_{i_j}/T)}
{\sum_{i\in R_t\setminus\{i_1,\ldots,i_{j-1}\}}
\exp(\ell_i/T)}.
\]

mixture propensity 必须在整页层面相加。不能先对每个位置做 mixture，再把位置边际相乘。

### A.7.3 对比策略

1. Uniform：所有合法有序 slate 等概率；
2. Logging policy \(\mu\)：用于采集数据和 null test；
3. Top-K：按单品分数排序；
4. Interaction-aware：优化单品分数、位置与交互的联合目标；
5. Oracle\(_M\)：使用模拟器真状态，只用于上界。

所有可部署策略只能使用 `ctx` 中声明为 serve-time observable 的字段。

**Interaction-aware policy 的信息假设（复核补充，2026-07-26）。** 交互效应结论 \(I_{m,e,\gamma}\) 完全依赖此策略，故其可见信息必须写死：

- 它**只能**使用 serve-time observable 字段：需求预测 \(\widehat{\mathbf d}\)、商品类别 \(c_i\)（类别图属公开元数据，可用）、位置、价格等已声明特征；
- 它**不得**直接读取真实 \(\gamma_0\)、真实符号 \(s(i,k)\) 的取值或 \(z_t\) 中的真状态；交互**强度**（必要时连符号约定）必须从 logged reward **自行估计**；
- 因此 \(A_{m,e,\gamma}\) 与 \(I_{m,e,\gamma}\) 度量的是"**建模**交互的价值"，而非"**知道**真交互的价值"。

另设一个 **oracle-interaction 上界变体** `InteractionAware-Oracle`：直接给它真 \(\gamma_0\cdot s(i,k)\)，仅作上界对照、**不属于可部署方法**。报告 \(I\) 时与自学版并列，用于界定"建模交互"与"知道真交互"之间的差距。若自学版拿不到接近该上界的收益，则"交互建模有用"的结论必须相应弱化。

Top-K 和 interaction-aware policy 各定义两种预先冻结的形式：

- deterministic：对最优 slate 赋概率 1；
- stochastic：用声明的 slate score 与温度构造可计算概率的 PL/序贯无放回策略。

确定性策略用于主决策比较，随机策略用于 overlap 压力测试。不得根据哪一种 OPE 结果更好而事后选择 target policy 形式。

### A.7.4 Oracle

当

\[
P(M,K)\le 20{,}000
\]

时，枚举所有合法 slate，返回：

```text
certificate = "exhaustive"
```

超过阈值时，使用经验证的 exact global solver，或明确标为 best-known。包含 sigmoid 与 pairwise interaction 的目标一般是非线性的，未经线性化证明不得称为 ILP。

V1 只有 oracle\(_M\)，没有 oracle\(_N\)。完整目录和召回 oracle 已推迟。

## A.8 日志生成

对每个请求：

\[
\text{生成共享 }R_t(M)
\rightarrow
\text{生成单一 RequestContext}
\rightarrow
\mu\text{ 采样 }S_t
\rightarrow
\text{记录 }\mu(S_t\mid x_t)
\rightarrow
\text{生成 }Y_t.
\]

日志至少保存：

- request id、time、user/context；
- 固定候选集及 serve-time features；
- logged ordered slate；
- 整页 log propensity；
- reward；
- 数据生成 seed 与配置版本。

真需求、真偏好和真交互只保存在 simulator truth 表中，不进入可部署 policy 的输入表。

### A.8.1 RNG 分离

至少使用三条独立的命名随机流：

1. context RNG；
2. policy RNG；
3. outcome RNG。

改变 target policy 不应改变评估 contexts。改变 rollout outcome seed 不应重新生成用户、候选集或需求状态。

各方法共享同一批评估 contexts，以 paired difference 降低比较方差。

## A.9 OPE estimators

令：

\[
w_t
=
\frac{\pi(S_t\mid x_t)}
{\mu(S_t\mid x_t)}.
\]

### A.9.1 IPS

\[
\widehat V_{\mathrm{IPS}}(\pi)
=
\frac{1}{n}\sum_{t=1}^{n}w_tY_t.
\]

在正确 propensity、充分支持与有限矩条件下，IPS 对固定 target policy 无偏，但可能高方差。

### A.9.2 SNIPS

\[
\widehat V_{\mathrm{SNIPS}}(\pi)
=
\frac{\sum_t w_tY_t}
{\sum_t w_t}.
\]

SNIPS 常降低有限样本方差，但一般不是有限样本无偏估计。必须与 IPS 分开解释。

### A.9.3 Cross-fitted DR

设 \(\widehat q^{(-f)}(S,x)\) 是不使用样本 \(t\) 所在 fold 训练的 reward model，并定义：

\[
\widehat q_\pi^{(-f)}(x)
=
\sum_S
\pi(S\mid x)\widehat q^{(-f)}(S,x).
\]

则：

\[
\widehat V_{\mathrm{DR}}(\pi)
=
\frac{1}{n}
\sum_{t=1}^{n}
\left[
\widehat q_\pi^{(-f_t)}(x_t)
+w_t
\left\{
Y_t-\widehat q^{(-f_t)}(S_t,x_t)
\right\}
\right].
\]

若 propensity 已知且正确，cross-fitting 的 reward model 本身不会“重新引入 DR 偏差”；但有限支持、数值截断、模型选择泄漏和近似计算仍会影响结果。

若 \(\widehat q_\pi(x)\) 不能精确求和，必须记录 Monte Carlo 样本数及其额外误差。

### A.9.4 Rollout reference

对每个固定 target policy，使用独立 outcome RNG 做 on-policy rollout：

\[
\widehat V_{\mathrm{rollout}}(\pi)
=
\frac{1}{n_{\mathrm{roll}}}
\sum_{r=1}^{n_{\mathrm{roll}}}Y_r^\pi.
\]

rollout 标准误必须达到预先冻结的精度目标。若未达到，实验显式失败；不得在看到结果后偷偷增加重复数或放宽阈值。

OPE bias、RMSE 与 coverage 的 reference 是 rollout policy value，不是 best-known oracle。

### A.9.5 支持与诊断

每次运行至少报告：

\[
\operatorname{ESS}
=
\frac{(\sum_t w_t)^2}{\sum_t w_t^2},
\]

以及：

- non-zero weight 比例；
- 最大权重；
- \(w\) 的 50/90/95/99/99.9 分位数；
- target/logger KL 或其他距离；
- propensity 数值误差；
- CI 宽度与有限值失败率。

不得把 weight clipping 的结果冒充原始 IPS。若使用 clipping，只能作为明确标记的敏感性分析。

## A.10 OBD 校准

OBD 用于检验同一套 IPS、SNIPS、DR 实现能否在真实随机化 bandit 日志中恢复对应 on-policy value。

校准范围限于：

- 一步 action；
- 已知 logging propensity；
- 已知或可计算 target probability；
- OBD 实际提供的 reward；
- 无 slate pair interaction 的 bandit setting。

OBD 不验证：

- 零售需求 DGP；
- ordered slate interaction；
- 固定-\(M\) 页面 reward；
- 候选集生成；
- 长期反馈。

因此 OBD 是 OPE external anchor，而不是零售 slate 的外部有效性证明。

## A.11 实验网格

为了使 V1 可执行，采用“默认配置 + 核心网格 + 单因素压力测试”，不运行所有参数的笛卡尔积。

### A.11.1 Smoke-test 默认配置

建议起点：

\[
M=20,\quad K=3,\quad
\epsilon=0.10,\quad
\gamma_0=0.5,\quad d=16.
\]

这一配置只用于程序验证，不自动成为正式主配置。

### A.11.2 V1 核心网格

固定 \(K=3\)，扫描：

\[
\gamma_0\in\{0,0.25,0.5,1.0\},
\quad
M\in\{20,50\},
\quad
\epsilon\in\{0.10,0.20\}.
\]

共 \(4\times2\times2=16\) 个环境单元。每个单元使用预先冻结的多个 seeds，并在所有方法间共享 contexts。

该 \(M\in\{20,50\}\) 网格只属于结构模拟器。CGPZ 只有 44 个 SKU，其半合成桥接使用 \(M\in\{20,44\}\) 或全体 44 个 SKU，并在运行前二选一冻结。

### A.11.3 单因素压力测试

从默认主配置一次只改变一项：

- \(K=5\)；
- \(M=100\)；
- \(\epsilon=0.01\)；
- 更高 logging-score noise；
- \(\rho_{\mathrm{pos}}=1\)；
- 更高零销量比例；
- 更强需求预测噪声；
- 较小与较大日志量 \(n\)。

\(\rho_{\mathrm{pos}}=1\) 属于 PBM 的无位置偏差边界检查，不等于完整 MNL 实验。

## A.12 验证门槛

### Level 1：程序正确性

- 概率归一化；
- `sample` 与 `log_probability` 一致；
- logging propensity 与枚举概率一致；
- \(\pi=\mu\) 的 null test；
- \(\gamma_0=0\) 的条件期望可加性；
- exhaustive oracle certificate；
- RNG 分离与可复现性。

Level 1 可用 oracle-DM 作为程序测试，但不能据此声称实际 reward model 已知。

### Level 2：需求与偏好校准

- 需求零比例、长尾、自相关和季节统计覆盖 CGPZ 经验范围；
- 促销 uplift 与类别共同冲击在预设范围；
- overall 与 position CTR 在合理范围；
- sigmoid 饱和比例受控；
- 需求预测误差覆盖从 oracle 到高噪声的阶梯。

### Level 3：OPE 恢复

- 模拟器中以 rollout 为 reference；
- OBD 中以对应 on-policy bucket 为 reference；
- empirical 95% coverage 的二项置信区间包含 0.95；
- bias、RMSE、ESS 与 logger distance 的变化被完整报告。

若 coverage 未通过，结果仍应保留，但必须标记 estimator 或置信区间程序失效。

### Level 4：结论边界

- 单独报告 \(\gamma_0=0\)；
- 不把符号交互称为真实商品关系；
- 不把 PBM 结论外推到所有 examination mechanisms；
- 不把 CGPZ semi-synthetic value 称为真实 slate 因果价值；
- 不把 best-known gap 称为 true regret。

跨多个复杂环境族的胜负稳定性不是 V1 验收门槛，列入后续扩展。

## A.13 当前实现状态与阻断项

当前结构化模拟器核心已开始实现，已完成或正在完成：

- 统一 `RequestContext`；
- 平稳需求 smoke-test；
- 用户与商品表示；
- 候选集与 logging scores；
- context/policy/outcome RNG 分离。

正式主实验前的阻断项：

1. 把偏好内积改为 \(1/\sqrt d\) 缩放并校准 CTR；
2. 实现 PBM、交互 response、logging policy 与整页 propensity；
3. 实现 IPS、SNIPS、cross-fitted DR；
4. 实现正式时间需求 DGP 与间歇性需求；
5. 用 CGPZ 训练部分校准需求摘要统计；
6. 完成 OBD 外部 OPE 校准；
7. 冻结主实验 seeds、日志量、rollout 精度和 CI 方法。

## A.14 后续扩展登记

V1 完成后才能按独立计划加入：

- 完整 \(N\to L\to M\to K\)；
- KuaiRand random-slot item value；
- RetailRocket/Taobao/Alimama 多源事实拟合；
- 多偏好与多交互环境族；
- cascade/MNL examination；
- 库存、断货、利润、退货；
- Phase-2 动态反馈与长期价值。

这些扩展不得悄悄改变 V1 的 estimand、候选集或 headline metric。
