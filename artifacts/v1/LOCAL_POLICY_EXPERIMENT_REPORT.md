# 局部策略改进与 OPE 小实验报告

日期：2026-07-27

## 结论

现有结果不支持笼统地说“OPE 不能用”。更准确的研究问题是：

> 在 logging policy 附近、同时满足策略距离、重叠和 propensity
> 一阶矩诊断的局部邻域内，能否以预先规定的置信下界可靠地识别
> 增量价值？

实验支持这个改写，但也给出一个重要限制：**局部性主要改善方差和
重叠，不能自动修复错误的 logging propensity**。

- 在有精确 logging probability 和真实 rollout 对照的结构模拟中，
  当目标策略足够局部（本实验中为 beta 至少 5）时，Delta-IPS、
  Delta-SNIPS 和 past-trained Delta-DR 的偏差接近零，ESS/N 超过
  96%，20 次重复的覆盖率区间包含名义 95%。
- 当目标策略较远（beta 不超过 1）时，ESS/N 降至 6%–53%，估计
  偏差、RMSE 和欠覆盖同时恶化。
- 在 RL4RS 上，极小的局部混合确实恢复了很高的 ESS；但完整端点
  策略的平均权重为 7.21–10.66，而理论上应为 1。这说明官方
  checkpoint 的重建概率与实际日志分布不完全相容。即使 alpha 很
  小，这个一阶矩误差仍会明显污染 Delta-IPS。
- 因此 RL4RS 的局部结果可用于候选策略筛选和受限的敏感性分析，
  不能单独当成已证实的线上因果 uplift。

## 与 Local Policy Improvement 论文的关系

Liang and Vlassis 的 *Local Policy Improvement for Recommender
Systems* 使用

\[
J(\pi)-\beta E_xD_{\mathrm{KL}}(\pi(\cdot|x)\Vert\mu(\cdot|x))
\]

或其 advantage-weighted 下界来学习靠近 logger 的策略。beta 越大，
策略越局部。该方法避免在策略优化目标中直接使用高方差 density
ratio，但它不是新的 OPE 估计器。

论文真实数据实验中的 HR、nDCG 与 JS divergence 分别衡量排序表现
和策略距离；它们不能替代因果价值差及其置信区间。本报告因此把
“策略学习”“距离/重叠诊断”“因果价值证据”分开。

## 预先固定的实验

完整协议在
`docs/plans/2026-07-27-local-policy-improvement-experiments.md`。
主要设定在查看局部策略结果前固定。

### RL4RS 局部混合

在不改变测试窗口的情况下，把 Forecast-PL 和 Interaction-PL 的
T=1、T=2 端点策略分别沿两条路径拉回 logger：

- slate mixture：整张 slate 以 alpha 概率来自端点策略；
- step mixture：九个位置的条件 action distribution 分别混合。

alpha 网格为
\(\{0,.001,.002,.005,.01,.02,.05,.1,.2,.5,1\}\)。
估计目标为相对 logger 的页面 GMV 增量，使用 Delta-IPS 和
Delta-SNIPS。标准误按 20 个活跃日聚类，并进行 2,000 次日级
cluster bootstrap。

冻结的诊断门槛为：

- ESS/N 至少 20%；
- 平均权重与 1 的误差不超过 0.05；
- 最大权重不超过 100，99.9% 分位数不超过 10；
- self-normalized JS 不超过 0.02；
- self-normalized TV 不超过 0.10。

这些是本实验的工程诊断，不是识别条件或通用定理。

### 带真值的结构模拟

沿用 RL4RS 时间统计校准的结构 DGP，包括 AR、周季节性、促销、
类别共同冲击和间歇需求。设置 \(M=10,K=3,\gamma_0=.5,
\epsilon=.10\)，枚举全部 720 张有序 slate。

每次重复使用 2,000 条独立历史日志拟合 reward surrogate，3,000
条新日志做 OPE，10,000 个新 context 做真实 rollout；共 20 次
重复。目标策略为论文式指数倾斜：

\[
\pi_\beta(S|x)\propto\mu(S|x)
\exp\left(
\frac{\widehat Q(x,S)-E_\mu\widehat Q(x,S)}
{\beta\,sd_\mu(\widehat Q(x,S))}
\right).
\]

这里 beta 越大越接近 logger。比较 Delta-IPS、Delta-SNIPS 和
使用独立历史日志拟合 reward model 的 Delta-DR。

## RL4RS 结果

logger 测试期平均页面 GMV 为 83.632。下表给出每条路径中通过冻结
距离/重叠门槛的最大 alpha。区间是日聚类 95% 区间；括号中为
bootstrap 95% 下界。

| 端点 | 路径 | 最大 alpha | ESS/N | JS | Delta-SNIPS（聚类区间；bootstrap LCB） |
|---|---:|---:|---:|---:|---:|
| Forecast T=1 | slate | .005 | .644 | .00868 | .814 [.462, 1.167]；.549 |
| Forecast T=1 | step | .020 | .948 | .00428 | .676 [.555, .797]；.579 |
| Interaction T=1 | slate | .005 | .666 | .00805 | .747 [.422, 1.073]；.491 |
| Interaction T=1 | step | .020 | .952 | .00409 | .669 [.556, .782]；.579 |
| Forecast T=2 | slate | .005 | .876 | .00430 | .148 [-.023, .319]；.008 |
| Forecast T=2 | step | .020 | .945 | .00459 | .043 [-.094, .180]；-.064 |
| Interaction T=2 | slate | .005 | .880 | .00420 | .145 [-.024, .314]；-.000 |
| Interaction T=2 | step | .020 | .947 | .00447 | .041 [-.091, .174]；-.066 |

按冻结诊断，T=1 的四条局部路径同时具有正的 Delta-IPS 和
Delta-SNIPS 聚类及 bootstrap 下界；T=2 没有同时为正。这里的
conditional positive-LCB flag 不是因果改进声明，原因如下。

### 权重一阶矩揭示的 propensity 问题

以 Forecast T=1、step alpha=.02 为例：

- 平均权重为 1.03996；
- Delta-IPS 为 4.044；
- Delta-SNIPS 为 0.676；
- 仅由权重均值偏离 1 产生的 GMV 偏移
  \((\bar w-1)\bar R\) 为 3.342；
- Delta-IPS 与 Delta-SNIPS 的实际差为 3.369。

也就是说，Delta-IPS 数值的约 83% 可由一阶矩偏差解释。slate
alpha=.005 也有相同现象。T=2 的 Delta-SNIPS 接近零，而
Delta-IPS 仍显著为正，进一步说明只看 IPS 会得到错误的改进印象。

完整端点策略（alpha=1）的诊断更差：

| 端点 | 平均权重 | ESS/N | JS | 最大权重 |
|---|---:|---:|---:|---:|
| Forecast T=1 | 10.655 | .00465 | .5737 | 18,584 |
| Forecast T=2 | 7.336 | .00888 | .5318 | 8,200 |
| Interaction T=1 | 10.009 | .00455 | .5723 | 17,070 |
| Interaction T=2 | 7.209 | .00892 | .5309 | 7,795 |

因此，完整端点的 OPE 不可用；很小的局部混合可以恢复重叠，但
RL4RS checkpoint propensity 的模型误差仍然存在。

## 结构模拟结果

下表中的距离为对全部 720 张 slate 精确积分得到，而不是只对日志
权重作经验近似。真值为独立 rollout 的增量 GMV。

| beta | JS | TV | ESS/N | 真实增量 | IPS bias / coverage | SNIPS bias / coverage | DR bias / coverage |
|---:|---:|---:|---:|---:|---:|---:|---:|
| .25 | .4088 | .7558 | .064 | .0250 | -.0346 / .70 | -.0346 / .70 | -.0390 / .60 |
| .50 | .2304 | .5530 | .206 | .0187 | -.0202 / .80 | -.0205 / .80 | -.0220 / .70 |
| 1 | .0875 | .3347 | .529 | .0133 | -.0073 / .80 | -.0078 / .80 | -.0085 / .80 |
| 2 | .0264 | .1823 | .822 | .0086 | -.0018 / .85 | -.0021 / .85 | -.0025 / .85 |
| 5 | .00469 | .0766 | .965 | .0039 | .0000 / .90 | -.0001 / .90 | -.0003 / .85 |
| 10 | .00121 | .0389 | .991 | .0018 | .0004 / .90 | .0004 / .90 | .0003 / .90 |

20 次重复使单个覆盖率仍较粗糙。Clopper–Pearson 区间显示：

- beta 不超过 1 时，三种估计器的覆盖率区间上界均低于 .95；
- beta 为 2、5、10 时，经验覆盖率的区间包含 .95；
- 但按预先冻结的 JS 和 TV 门槛，只有 beta 至少 5 同时进入局部
  可接受区。

本实验中的 Delta-DR 没有系统性优于 Delta-SNIPS。DR 的“双重稳健”
不等于有限样本必然方差更小；当 reward surrogate 较弱或重尾时，
仍必须用独立模拟/线上实验校验。

## 建议的估计方法

### 1. 主估计：paired Delta-SNIPS（Hájek ratio form）

直接估计 \(V(\pi)-V(\mu)\)，而不是分别估两个绝对值再相减：

\[
\widehat\Delta_{\mathrm{SNIPS}}
=
\frac{\sum_iw_iR_i}{\sum_iw_i}
-\frac1n\sum_iR_i.
\]

Hájek 估计量以估计的权重总量归一化加权结果总量。在 bandit 文献中，
同一个 ratio form 通常称为 self-normalized IPS，即 SNIPS。它对权重
整体尺度误差比 IPS 更稳健，适合作为当前 RL4RS 的主筛选估计。

推断按时间块或用户/session 聚类；本实验按 20 个活跃日聚类，并使用
Student-\(t_{19}\) 临界值和 2,000 次日级 cluster bootstrap。

### 2. 次估计：past-trained、cross-fitted Delta-DR

\[
\widehat\Delta_{\mathrm{DR}}
=\frac1n\sum_i[
\widehat Q_\pi(x_i)-\widehat Q_\mu(x_i)
+(w_i-1)(R_i-\widehat Q(x_i,S_i))].
\]

reward model 必须只用过去数据或 cross-fitting 训练，不能复用同一
样本拟合后再无修正地评估。它适合作为与 SNIPS 的稳健性对照，
不是自动替代 SNIPS 的“更优答案”。

### 3. Delta-IPS 只作受控对照

\[
\widehat\Delta_{\mathrm{IPS}}
=n^{-1}\sum_i(w_i-1)R_i.
\]

只有当 \(\bar w\) 足够接近 1，而且
\(|\bar w-1|\bar R\) 远小于 MDE 和预期增量时，才应把它当成实质
证据。否则它主要是 propensity 校准诊断。

### 4. LPI objective 用于学习，不用于证明 uplift

可以用论文的 KL-penalized advantage objective 生成候选策略，并
用 beta 或显式 KL 预算限制更新；最终价值证据仍需 SNIPS/DR 的
下界和安全的小流量在线实验。

## 必须同时报告的指标

1. **propensity 合法性**：平均权重、\(|\bar w-1|\)、一阶矩折算的
   GMV 偏移、零支持率、checkpoint/日志版本；
2. **重叠**：ESS/N、最大权重、99.9% 分位数、非零权重率；
3. **策略距离**：优先报告对 action distribution 精确计算的
   KL、JS、TV；只能用日志时，明确标注 self-normalized 经验版本；
4. **改进证据**：Delta-SNIPS 主估计、Delta-DR 对照、按天或
   session 聚类的单侧 LCB、cluster bootstrap LCB、MDE；
5. **估计器一致性**：IPS–SNIPS、SNIPS–DR 差异，以及这个差异相对
   MDE 和候选增量的比例；
6. **模拟校验**：bias、RMSE、coverage 及 coverage 的二项区间；
7. **排序指标**：HR/nDCG 只作辅助，不把它们解释为因果 uplift。

## 可执行的研究决策

- 把主命题改为“logging policy 局部邻域内的安全改进”，而不是
  “任意新 slate policy 的全局 OPE”。
- RL4RS 当前只保留非常局部的筛选候选：本次网格中 slate mixture
  alpha 不超过 .005，step mixture alpha 不超过 .02。
- 以 Delta-SNIPS 为 RL4RS 主筛选值；T=1 可进入下一阶段的小流量
  随机实验候选，T=2 没有稳定正下界。
- 不把 RL4RS 的正结果写成已证实的因果 uplift，因为重建 propensity
  的完整端点平均权重严重偏离 1。
- 在精确 propensity 的模拟中，以 beta 至少 5 对应的距离区域作为
  本研究的“可用局部邻域”经验起点；不要把该数值当作跨数据集常数。
- 最终改进声明需要随机化的小流量 switchback/A/B 验证，并事先设定
  最大 KL/TV、流量预算、GMV 下界和伤害指标。

## 产物

- `artifacts/v1/tables/table7_rl4rs_local_policy.csv`
- `artifacts/v1/tables/table8_simulator_local_policy.csv`
- `artifacts/v1/replicates/simulator_local_policy.csv`
- `artifacts/v1/data_audits/rl4rs_local_policy.json`
- `artifacts/v1/data_audits/simulator_local_policy.json`
