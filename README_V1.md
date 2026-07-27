# README — V1 数值实验

> **版本说明：**V1 已完成并保留作结果追溯。后续实验设计已迁移到
> [`README_V2.md`](README_V2.md)。不要用 V2 的定义回写或重解释 V1
> 已报告结果。
>
> 当前协议：2026-07-27 RL4RS-Slate 局部策略改进最终版。旧的 CGPZ
> 主实验已退出 V1；历史计划仅保留作变更记录。

## 1. 研究问题与证据源

V1 研究固定候选商品集合中的有序 slate 推荐，连接“响应预测 → slate
策略 → 离线评估”。

| 证据源 | V1 中的职责 | 不能证明什么 |
|---|---|---|
| RL4RS-Slate | 主预测、策略学习、9 商品局部 slate 筛选 | 无曝光条件下的自然需求或已识别 uplift |
| RL4RS 官方 logged-policy checkpoint | 从原始日志状态重构九步 propensity | 已知随机化分配概率 |
| 结构模拟器 | 有真值的策略价值与 OPE 校验 | 现实部署 uplift |
| OBD | 单动作 IPS/SNIPS/DR 算术校验 | RL4RS joint-slate OPE 无偏 |

CGPZ 不再进入 V1 下载默认项、主实验、主表或结论。

RL4RS 的预测目标统一定义为：

\[
\Pr(Y_{i,t}=1\mid i\text{ 被历史策略曝光},\mathcal H_{<t}),
\]

即“曝光条件购买率/商品响应强度”，不是商品未被推荐时的自然需求。

## 2. 冻结协议

权威执行协议为
[`docs/plans/2026-07-26-rl4rs-v1-redesign.md`](docs/plans/2026-07-26-rl4rs-v1-redesign.md)
和
[`docs/plans/2026-07-27-local-policy-improvement-experiments.md`](docs/plans/2026-07-27-local-policy-improvement-experiments.md)。
较早的 specs 和 plans 描述的是 CGPZ 版本，只作历史记录。

核心纪律：

1. Slate-SL 按自然日聚合为 283 个商品 × 131 个日历期；
2. 严格 60% train / 20% validation / 20% test 时间切分；
3. 无曝光日保留日历位置，但不作为“零响应”进入监督损失；
4. propensity 精确复现官方 checkpoint 与
   `behavior_model.py` 的三段输出归一化，不训练替代神经网络；
5. target policy 温度固定为 0.5、1、2，全部报告；
6. `ESS < 400` 或 `ESS/N < 1%` 一律标为
   `not_identified_by_log`；
7. 不给零支持补小常数；cap=10/100 只作敏感性分析；
8. 所有模型选择只看 validation，test 只评价一次。
9. 最终 estimand 是相对 logger 的增量页面 GMV；
10. RL4RS 主筛选估计为 paired Hájek/SNIPS，Delta-IPS 只作 propensity
    校准对照；
11. 局部诊断同时报告权重一阶矩、ESS、极端权重、KL/JS/TV proxy、
    Student-\(t_{19}\) 日聚类区间和 2,000 次日级 bootstrap；
12. 诊断门槛通过不等于因果识别；checkpoint propensity 下的结果只能
    提名随机小流量实验候选。

## 3. 实验组成

- E0：RL4RS 数据、约束兼容性与官方 propensity 重构审计；
- E1：Historical Mean、Last、Seasonal Naive、EWMA、Ridge-AR、
  RandomForest-AR、Chronos-2-small 零样本响应预测；
- E2：Uniform-PL、Forecast-PL、Interaction-PL 与 logger-null；
- E3：完整 RL4RS endpoint 的 overlap 失败审计；
- E4：whole-slate/step mixture 的 paired Delta-IPS 与
  Hájek/SNIPS 局部筛选；
- E5：精确 propensity、真实 rollout 下的局部 IPS/SNIPS/DR 校验；
- E6：OBD 三 campaign × 100 次重复的标量 OPE 校验；
- 结构实验：保留 AR、周季节、promotion-like 尾部冲击、类别共同冲击、
  间歇需求五类机制，并用 RL4RS pre-test 时间统计重新校准。

RL4RS 没有经确认的促销字段，因此“promotion-like”只是正残差尾部代理，
不能写成真实促销效应。

## 4. 从头重跑

```bash
pip install -e '.[dev,experiment,tsfm]'
python scripts/download_v1_data.py
python scripts/run_rl4rs_prepare.py
python scripts/run_rl4rs_propensity.py
python scripts/run_rl4rs_forecasting.py
python scripts/run_rl4rs_forecasting.py --chronos
python scripts/run_rl4rs_slate_ope.py
python scripts/run_rl4rs_local_policy.py
python scripts/run_formal_calibration.py
python scripts/run_structural_e2.py
python scripts/run_structural_e3.py
python scripts/run_simulator_local_policy.py
python scripts/run_obd_calibration.py
pytest
python scripts/validate_v1_artifacts.py
```

首次 Chronos 运行会下载冻结 revision 的公开模型。OBD 解压后约 11 GB。
RL4RS 官方归档、原始日志和 checkpoint 存在 `data/raw/`，处理缓存存在
`data/processed/`；两者均不提交 Git。

## 5. 主产物

- 完整报告：`artifacts/v1/V1_EXPERIMENT_REPORT.md`
- 表 1：`table1_rl4rs_data_audit.csv`
- 表 2：`table2_rl4rs_prediction.csv`
- 表 3：`table3_rl4rs_slate_ope.csv`
- 表 4：`table4_structural_policy_value.csv`
- 表 5：`table5_structural_ope.csv`
- 表 6：`table6_obd_calibration.csv`
- 表 7：`table7_rl4rs_local_policy.csv`
- 表 8：`table8_simulator_local_policy.csv`
- 局部实验报告：`artifacts/v1/LOCAL_POLICY_EXPERIMENT_REPORT.md`
- 诊断：capped OPE、确定性推荐、结构交互拟合与预测误差梯度
- 审计：数据哈希、checkpoint 哈希、软件版本、时间校准和失败门槛

## 6. 当前最重要的解释边界

- 官方 checkpoint 重构的 propensity 是公开行为模型下的模型概率，不是
  已知随机化概率；
- checkpoint 有 382 个输出，而公开 `item_info` 只有 283 个商品；第三层
  官方归一化仍包含未公开输出；
- 历史日志含少量重复商品/多个 special item，不能把现行环境 mask
  追溯强加给 logger，否则会给已发生动作赋零概率；
- 当 RL4RS target policy 的 overlap 门槛失败时，IPS/SNIPS/DR 数值只能
  用来显示不稳定性，不能形成策略排序；
- 极小局部 mixture 可以恢复 ESS，但不能自动修复 checkpoint propensity
  的一阶矩误差；T=1 的正 SNIPS 下界仍只属于筛选证据；
- 结构模拟结果只说明机制内行为，OBD 只说明标量估计器校验。
