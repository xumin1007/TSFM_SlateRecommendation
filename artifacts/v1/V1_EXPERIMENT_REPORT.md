# V1 数值试验报告

日期：2026-07-26  
实验代码提交：`e2bad2da26c9be3ec4afc787c4518ee4c60c072e`  
实验分支：`codex/v1-numerical-experiments`

## 1. 结论

V1 的 E0–E4 已全部执行，四张预声明主表已生成并通过跨表一致性校验。
结果对两个研究问题给出的回答是：

1. **交互建模在声明的模拟器内有价值，但不是无条件成立。** 当真实交互强度
   \(\gamma_0>0\) 时，可观测特征学习得到的 interaction-aware policy 通常优于
   独立 Top-K；当 \(\gamma_0=0\) 时平均优势约为零或略负。这说明收益确实来自
   交互机制，而不是一个无条件更强的排序器。
2. **更低的预测误差不保证更高的策略价值。** Chronos-2-small 在 CGPZ
   原生协变量赛道的预测结果最好，也在主桥接单元取得最高 Top-K value；但在
   \(\alpha\) 和响应温度敏感性网格中，排序相关从负值到正值变化，最优输入模型
   也发生切换。因此“预测更准必然带来更高业务价值”不能作为一般性结论。
3. **OPE 实现通过了程序正确性检查，但外部校准不支持全面可靠的说法。**
   模拟器 \(\pi=\mu\) null 的权重、ESS 和 KL 均精确符合预期；重叠压力单元的
   点覆盖率只有 0.867–0.900。OBD 的 men campaign 通过覆盖率门槛，但 all 和
   women campaign 未通过。所有失败均原样保留。

这些结论只适用于预先声明的 PBM、低秩偏好、符号交互和参数网格。CGPZ
桥接结果是半合成 value，不是真实平台 uplift；OBD 是单步标量 OPE 校准，
不是 ordered-slate OPE 的现实证明。

## 2. 数据、模型与协议

- CGPZ：44 个 SKU、100 周；前 70 周训练，后 30 周测试。原始文件 SHA-256：
  `c9dd3d74260d68c6c2fbe14e01bea2ad4633dc31cb322f636e3b0378213a23f5`。
- OBD 1.0：官方完整压缩包，SHA-256：
  `e8ec18196582a5937381a1776382ca940689b90a18d2dcd1fb635be6df614d78`。
  每个 campaign 做 100 次、每次 50,000 条的重复试验，不裁剪权重。
- TSFM：`autogluon/chronos-2-small`，zero-shot；模型快照 SHA-256：
  `492290ae82bb89f9769e3479ce90b3179de1f33e600c34daa0352531538b23cd`。
- 结构模拟器：200 items、1,000 users、100 periods；正式时序 DGP 含
  AR、季节、促销、类别冲击和间歇需求。
- 主策略参数：\(K=3\)，
  \(\gamma_0\in\{0,0.25,0.5,1\}\)，
  \(M\in\{20,50\}\)，\(\epsilon\in\{0.1,0.2\}\)。

软件版本见 `data_audits/software_versions.json`。

## 3. E0：机制与程序正确性

Level-1 检查全部通过：整页 propensity 归一且在合法范围内、三路 RNG
分离、共享 `RequestContext`、exact oracle 带 exhaustive certificate、rollout
精度和可复现性均满足预声明规则。

\(\pi=\mu\) 的 4,000 条 null test 中：

| Quantity | Result |
|---|---:|
| rollout reference | 2.07009 |
| rollout SE | 0.00474 |
| IPS | 2.04600 |
| DR | 2.05046 |
| ESS | 4000 |

最终测试套件共 73 项，全部通过。

## 4. E1：CGPZ 预测

| Model / lane | WMAPE ↓ | \(R^2\) ↑ | MAE ↓ |
|---|---:|---:|---:|
| Last / history | 0.758 | 0.011 | 67.863 |
| Seasonal-Naive-4 / history | 0.793 | 0.004 | 70.998 |
| MA-4 / history | 0.774 | 0.008 | 69.313 |
| ETS-damped / history | 0.807 | 0.015 | 72.197 |
| RandomForest / history | 0.690 | 0.327 | 61.749 |
| RandomForest / native | 0.709 | 0.339 | 63.478 |
| Chronos-2-small / history | 0.782 | -0.016 | 70.009 |
| **Chronos-2-small / native** | **0.520** | **0.667** | **46.563** |

Chronos native 相对 RandomForest native 的 paired per-SKU WMAPE 改善为
0.142，2,000 次 SKU bootstrap 的 95% 区间为 [0.0265, 0.2745]。但只有
44 个 SKU，分商品区间仍然较宽，结果是案例锚点而非普遍定论。可选
fine-tuning 未执行，不能把 zero-shot 结果解释成微调结果。

## 5. E2：策略价值

### 5.1 CGPZ 半合成桥

主单元 \((\alpha=0.35,\ \text{temperature}=1,\ \gamma_0=0.5)\) 中：

| Forecast input | Top-K value | Learned interaction value | Learned − Top-K |
|---|---:|---:|---:|
| Last / history | 1.446 | 1.791 | 0.345 |
| RandomForest / history | 1.446 | 1.842 | 0.395 |
| RandomForest / native | 1.452 | 1.840 | 0.389 |
| Chronos / history | 1.481 | 1.811 | 0.330 |
| **Chronos / native** | **1.502** | **1.883** | **0.381** |

Chronos native 的 interaction-aware oracle 和 exact oracle values 分别为
2.239 和 2.315，说明可学习策略仍有明显上界差距。

跨全部预测输入，learned interaction 相对 Top-K 的平均优势随
\(\gamma_0=(0,0.25,0.5,1)\) 依次为
(-0.038, 0.069, 0.354, 1.480)。

敏感性网格包含
\(\alpha\in\{0.2,0.35,0.5\}\) 和
temperature \(\in\{0.75,1,1.25\}\)。预测质量与 policy value 的 Spearman
相关范围为 [-0.286, 0.619]，pairwise reversal rate 为 [0.250, 0.643]，
且最优输入在 Seasonal-Naive 与 Chronos 之间切换。桥接关系未通过稳定性
要求，应视为 simulator-sensitive。

### 5.2 正式结构模拟器

主单元 \((M=20,\epsilon=0.1,\gamma_0=0.5)\)：

| Prediction control | Top-K | Learned interaction | IA oracle | exact oracle |
|---|---:|---:|---:|---:|
| Oracle demand | 2.154 | 2.350 | 2.932 | 2.932 |
| Chronos-calibrated error | 2.108 | 2.321 | 2.892 | 2.932 |
| RF-calibrated error | 2.085 | 2.300 | 2.853 | 2.932 |

跨结构网格，learned interaction 的平均 Top-K 优势随
\(\gamma_0=(0,0.25,0.5,1)\) 为
(-0.001, 0.070, 0.546, 1.974)。全部 480 个 E2 汇总行都满足
nonnegative regret 和
Learned \(\le\) InteractionAware-Oracle \(\le\) exact oracle。

## 6. E3：模拟器 OPE

每个单元、目标策略和估计器使用 30 次重复、3,000 条 evaluation logs；
reference 使用 20,000 个独立 rollout contexts。权重不裁剪。

- main 单元：point coverage 为 0.933–0.967；Top-K/interaction target 的
  ESS 分别约 1,438/1,380。
- overlap-pressure 单元：Top-K/interaction target 的 ESS 降至约
  1,287/1,248，最大权重升至约 19.3/20.0；point coverage 为
  0.867–0.900。
- 30 次重复下，coverage 的 exact binomial interval 仍包含 0.95，所以
  预声明 gate 为通过；这不等于点覆盖率良好。应把压力单元视为小样本下的
  undercoverage 警告。

## 7. E4：OBD 外部校准

| Campaign | DR reference | DR estimate | DR bias | DR RMSE | DR coverage | Gate |
|---|---:|---:|---:|---:|---:|---|
| all | 0.003469 | 0.003158 | -0.000311 | 0.001488 | 0.87 | **Fail** |
| men | 0.005124 | 0.005199 | 0.000074 | 0.001847 | 0.95 | Pass |
| women | 0.004815 | 0.004648 | -0.000167 | 0.001008 | 0.88 | **Fail** |

all campaign 的 IPS/SNIPS coverage 均为 0.79，women 均为 0.85，也未通过；
men 的三种估计器均通过。OBD 结果不支持“估计器已在所有真实切片校准”的
说法。

## 8. 验收与产物

| Gate | Result |
|---|---|
| E0 correctness / null checks | Pass |
| Formal DGP behavioral calibration | Pass |
| E1 prediction table complete | Pass |
| E2 value/order invariants | Pass |
| E2 bridge rank stable over sensitivity grid | **Fail, retained** |
| E3 execution and predeclared exact-interval gate | Pass |
| E3 pressure-cell point coverage near 0.95 | **No, warning retained** |
| E4 OBD all / women coverage gate | **Fail, retained** |
| Cross-table validation | Pass |

主表：

- `tables/table1_cgpz_prediction.csv`
- `tables/table2_simulator_policy_value.csv`
- `tables/table3_simulator_ope.csv`
- `tables/table4_obd_calibration.csv`

完整重复级结果在 `replicates/`，敏感性和 bootstrap 结果在 `diagnostics/`，
数据与模型审计在 `data_audits/`。

复核命令：

```bash
python scripts/validate_v1_artifacts.py
pytest
```
