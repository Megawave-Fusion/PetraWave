# 三算例的固定电流对照

各行的电场图和功率图均出自学术报告，包含两代码在共同截面上的比较。参考为 TORIC。计算与积分使用完整数值数组，图中的色标可以饱和。

| 算例 | 物理参考与离散设置 | 对照图 | 原始数值判据 |
|---|---|---|---|
| HD28-N8 | 1 A，127 个极向模，Petra-M 223 环，TORIC 5632 参考 | [复电场](cases/HD28_N8/field.png) · [分机制功率](cases/HD28_N8/power.png) | [固定电流验收](cases/HD28_N8/assessment.json) |
| HD07-N12 | 1 A，127 个极向模，Petra-M 272 环，TORIC 真空首格细分为 11 个子格 | [复电场](cases/HD07_N12/field.png) · [分机制功率](cases/HD07_N12/power.png) | [固定电流验收](cases/HD07_N12/assessment.json) |
| AUG TEST1 | 1 kA，31 个极向模，AUG 19314 平衡与剖面 | [复电场](cases/TEST1/field.png) · [分粒子功率](cases/TEST1/power.png) · [氘二次谐波近轴检查](cases/TEST1/D2_cumulative.png) | [复场与导数](cases/TEST1/field-comparison.json) · [分粒子诊断](cases/TEST1/audit.json) |

## 复算功率误差

从仓库根目录运行。此步骤只需 Python 3 和 NumPy；三个算例的共网格密度与体积已随 Git 提交。

```bash
python comparison/verify_power.py HD28_N8
python comparison/verify_power.py HD07_N12
python comparison/verify_power.py TEST1
```

每例输出 5 个通道的空间相对 L²、Petra-M 和 TORIC 各自的积分功率，并逐项核对原验收记录。成功标记为 `matches_sealed_comparison: true`。第 5 项为总量；三个算例该项的空间误差依次为 0.15614%、0.69649%、0.20523%。这些命令用于重算功率图统计。复场及其导数的误差可在上表的验收 JSON 中单独核对。

对体积为 $V_i$ 的共同观测格，空间误差为 $\sqrt{\sum_i V_i(p_i-t_i)^2 / \sum_i V_i t_i^2}$，积分功率分别为 $\sum_i V_i p_i$ 与 $\sum_i V_i t_i$。HD 的五列为零阶、离子 FLR、电子 TTMP、混合电子和总弱功，功率按 W/A² 记录。HD07 的离子 FLR 净功因符号相消而很小，应同时看净功绝对差与空间误差。TEST1 的五列为 H 基频、D 二次谐波、电子 FW、电子 IBW 和总沉积，积分单位为规定 1 kA 下的 MW。[数据文件来源和 SHA-256](sources.json)

## 结果的适用范围

固定电流、相同物理输入与指定离散条件下，三例报告所列的主场、物理导数和有限功率通道满足逐项 3% 的物理判据。HD07 的 TORIC 单独界面功预算约为端口功率的 −7.15×10⁻⁶。TEST1 的原方程体积弱功闭合差为 Petra-M 7.276×10⁻⁶、TORIC 9.315×10⁻⁶，按实测值接受。TEST1 的分粒子沉积另用粒子诊断计算；近轴第一壳层还具有网格敏感性。[报告全文](../Benchmark_report_zh.pdf)

同一 Petra-M 解的隔离复跑另有[验收记录](../acceptance.json)。每例的 `replay/` 保存后续从电场重算一个壳层、核对已保存的全盘观测，以及从物理输入重建一个单元的记录。[复跑操作](../workspace-docs/README.md#从已保存的电场重算一个壳层)

要重排学术报告，可在仓库根目录用 Typst 执行 `typst compile --root . reports/benchmark.typ benchmark.pdf`。全部七张论文插图均置于本目录。
