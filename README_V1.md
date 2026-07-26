# README — V1 实现指南（新对话入口）

> 用途：给一个**冷启动**的新对话/agent 提供实现 V1 所需的全部定位信息。先读本文件，再按"权威文档"逐份读，然后按"当前状态 → 继续执行"动手。

## 0. 一句话

V1 = **固定候选集 \(R_t(M)\) 内的 ordered slate reranking 基准**。一个最小但完整的 **预测 → 决策 → 测量** 闭环，回答两个问题：
1. 更好的需求预测 + 显式交互建模，能否提高 slate policy value？
2. 只看历史 logging 日志时，IPS/SNIPS/DR 能否可靠测出这种提升？

**不做**：完整召回链路、多真实数据集并行、多环境族、扩展估计器、长期反馈（都在 deferred 路线）。

## 1. 权威文档（按顺序读）

| 文件 | 内容 |
|---|---|
| `TEX/mainTSFM.pdf`（源 `TEX/mainTSFM.tex`） | 论文草稿，V1 setting 的紧凑正式版；先读它建立全局 |
| `docs/specs/2026-07-25-slate-recsys-benchmark-design.md` | V1 主设计（决策问题、estimand、E0–E4、metrics、公平性、实施顺序 §9） |
| `docs/specs/2026-07-25-appendix-A-simulator-spec.md` | 模拟器与 OPE 规范（DGP、PBM、交互、policy 接口、oracle、OPE 估计器） |
| `docs/specs/2026-07-25-appendix-B-retail-reward-audit.md` | 真实数据审计（CGPZ、OBD、reward 命名、暂缓数据集） |
| `docs/plans/2026-07-26-structural-simulator.md` | **实现计划 #1**（模拟器核心 + Level-1，bite-sized TDD，含冻结常量） |
| `A Bitter Lesson for Retail Demand Forecasting.pdf` | 参考论文（CGPZ 来源、TSFM vs 传统的预测哲学） |

> 论文 `TEX/` 由 specs 派生。**改了 specs 后需重新编译论文**并核对一致（见 §7 状态一致性守则）。

## 2. 当前代码状态

- **分支**：`feat/sim-core`（代码在此；`docs/` 与论文可留在此分支，完工后合回 `main`）。
- **包**：`src/slatesim/`，用 `pip install -e '.[dev]'` 安装，`pytest` 运行。
- **已完成 = Checkpoint 1 + 2（29 项测试全绿）**：
  - CP1 请求状态层：`config.py`（`SimConfig` 冻结默认 + 命名 RNG 流 `rng_for`）、`world.py`、`demand.py`、`preference.py`、`candidates.py`、`context.py`（`RequestContext` = 单一请求状态，logger 与 reward 共用同一份 `log_demand`/`pref_row`）
  - CP2 机制层：`exposure.py`（PBM）、`interaction.py`（符号交互 + K 归一）、`response.py`（utilities、click/buy、expected+sampled reward）、`logging_policy.py`（整页 propensity `P(M,K)`）、`policies.py`（`sample`+`log_probability`；Uniform/Logging/TopK）
- **未完成**：
  - **Checkpoint 3**（计划 #1 剩余）：`environment.py`（共享 eval contexts、dataset、rollout）、`oracle.py`（exhaustive `oracle_M`）、`validation/level1.py`
  - 计划 #1 之后（按 spec §9 顺序，需各写新计划）：**OPE 估计器库**（IPS/SNIPS/cross-fitted DR + ESS/CI + \(\pi=\mu\) null test）、**OBD 外部校准**、**CGPZ 数据审计+预测比较**、**正式时间需求 DGP**、**interaction-aware policy**、四张主表。

> 论文 `mainTSFM.pdf` §9 的"29 tests"与当前提交一致（CP1+CP2）。继续开发后请同步更新论文 §9 与本文件的状态。

## 3. 继续执行怎么做

1. 先在 `feat/sim-core` 上跑 `pip install -e '.[dev]' && pytest` 确认 29 项绿。
2. **继续 inline 执行计划 #1 的 Checkpoint 3**（CP1+CP2 已完成；`docs/plans/2026-07-26-structural-simulator.md` 有逐任务 TDD 代码、命令、预期输出、commit）。用户偏好**教学式**：每个 checkpoint 先讲"现实对应什么、已知/未知什么"，再实现+跑测试+展示一条真实日志，然后暂停复核。
3. CP1–3 完成即 **E0 的 OPE-无关子集**通过（propensity 归一、oracle 证书、RNG 分离、\(\gamma_0=0\) 可加、rollout 精度）。**E0 的 \(\pi=\mu\) null test 需要 OPE 库**，属下一个计划。
4. 之后按 **spec §9 实施顺序**逐块写新计划并执行：OPE 库 → OBD 校准 → CGPZ 预测 → 正式 DGP → interaction-aware policy → E2/E3 出表。

## 4. V1 范围一屏速览

- **决策问题**：给定共享 \(R_t(M)\)，选并排 \(K\) 件；动作空间 \(P(M,K)=M!/(M-K)!\)。
- **三个证据源**：结构模拟器（主，给 policy value/regret/OPE 误差）· CGPZ（真实需求预测锚）· OBD（真实 OPE 标量校准）。
- **五个实验**：E0 机制检查 · E1 CGPZ 预测 · E2 固定-M 策略价值 · E3 固定-M OPE · E4 OBD 校准。
- **四张主表**：CGPZ 预测 · 模拟器策略价值 · 模拟器 OPE · OBD 校准。**主结论只看表1+表2**；表3+4 只说离线评估可不可信。

## 5. 模型 / 数据集 / 对比算法

- **模拟器 DGP（两阶段）**：smoke test `log d = a_i + η`（**仅调试，不进 headline**）→ 正式版 AR+季节+促销+类别冲击+间歇零膨胀，对 CGPZ 校准。偏好 \(m_{u,i}=\theta_u^\top\phi_i/\sqrt d + W_{\text{cat}}\)（必须 \(1/\sqrt d\) 缩放 + CTR 校准）。曝光 PBM \(e_j=\rho_{\text{pos}}^{j-1}\)（无 \(b_j\)）。交互 \(\Gamma_j=\frac{\gamma_0}{K-1}\sum_{k\ne j}s(i_j,i_k)\)，扫 \(\gamma_0\in\{0,0.25,0.5,1.0\}\)。reward=click（诊断）/ GMV=\(\sum p\cdot\text{buy}\)（**是 GMV，非利润/净收入**）。
- **数据集**：CGPZ（44 SKU×100 周零售，70/30 时间切分）· OBD（真实 bandit + 已知 propensity）· 结构模拟器（内部真值）。
- **预测层**：Last/Seasonal-Naive/MA · ETS/Prophet/树或全局回归 · ≥1 公开 zero-shot TSFM(+可选 fine-tune)。zero-shot/fine-tuned/from-scratch 分列；协变量不匹配分"仅历史"与"原生"两赛道。
- **策略层**：Uniform · Logging \(\mu\) · 独立 Top-K · interaction-aware · oracle\(_M\)。Top-K 与 interaction-aware 共享同一预测/候选集/特征。
- **OPE 层**：IPS · SNIPS · cross-fitted DR（headline）；DM/replay 仅程序检查。

## 6. 不可动摇的纪律（实现时必守）

1. **单一 `RequestContext`**：logger scores 与 reward 共用同一份 `log_demand`/`pref_row`，禁止各自重采样。
2. **Policy 接口**：`sample(ctx,rng)` + `log_probability(slate,ctx)`；确定性策略概率 0/1；与 logger 支持不重合时 OPE **明确失败**，不得补小正数。
3. **整页 propensity**：\(\mu(S\mid x)=(1-\epsilon)\mu_{\text{PL}}+\epsilon/P(M,K)\)，**slate 级混合**，禁止逐位置边际相乘。
4. **三条 RNG 分离**：context / policy / outcome；各方法共享同一批 eval contexts 做 paired 比较。
5. **冻结常量 + 失败策略**：`SimConfig` 里所有生成参数；`n_mc`、2% rollout 精度、各阈值冻结。**测试失败 → 记为 plan-validation failure，分析、显式改计划并留版本记录，禁止偷偷调 `n_mc`/放宽阈值凑过**。
6. **oracle**：\(P(M,K)\le 20000\) 穷举 `certificate="exhaustive"`；大规模只能 `best-known`/`approximate regret`，**不得称 ground truth**。OPE 的 ground truth 是 rollout 值 \(V_{\text{rollout}}(\pi)\)。
7. **证据边界**：模拟器结果 = simulator-internal，非现实最优；CGPZ→模拟器 = **semi-synthetic value**，非真实 uplift；OBD = 标量 OPE 校准，非 slate-OPE 证明。**smoke-test 结论不得进 headline**。

## 7. 复核补充 —— 5 个必须处理的点（已写入 specs，实现时落地）

1. **interaction-aware policy 的信息假设**（附录 A §A.7.3）：只用 observable（预测+类别图+位置+价格），交互**强度自学**，不得直接拿真 \(\gamma_0\cdot s\)；另设 `InteractionAware-Oracle` 上界变体对照。→ 决定 \(A/I\) 的可信度。
2. **半合成桥效度敏感性**（主文 §5.3 + 附录 B §B.2.6）：把耦合 \(\alpha\) 与响应温度纳入扫描，报告"预测→决策"关系随其是否稳定；窄区间才成立的 uplift = artifact。
3. **CGPZ 统计功效**（附录 B §B.2.5 后）：44 SKU 误差棒宽，报跨-SKU bootstrap CI + 销量分层；结论只"例示"不"定论"。
4. **OBD 只校标量 OPE**（主文 §5.5 + 附录 B §B.3.2）：slate-OPE 正确性主靠 E0 的 \(\pi=\mu\) null test，OBD 是估计器算术的真实数据 smoke test。
5. **文档-代码状态一致**（主文 §9）：当前论文 §9 的"29 tests"与提交一致（CP1+CP2）；继续开发时保持论文/README 的"实现状态/测试数"对齐真实提交，且 smoke-test ≠ TSFM 主实验完成。

## 8. 开发环境与约定

```bash
pip install -e '.[dev]'     # numpy, scipy, pytest
pytest                       # 跑全部测试
git branch --show-current    # 应为 feat/sim-core
```

- 代码在 `feat/sim-core`，逐任务/逐 checkpoint commit（信息用 `feat:`/`chore:`/`test:` 前缀）。
- commit 结尾附 `Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>`。
- 计划完成后用 `superpowers:finishing-a-development-branch` 收尾（合并回 `main`）。
- `arch-frozen-v7` 标签是**长期完整架构**的历史记录，**不是** V1 范围；V1 以本目录 2026-07-26 的 specs 为准。
