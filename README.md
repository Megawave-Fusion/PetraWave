# Petra-M 与 TORIC 的 2.5D 热等离子体 benchmark

在相同的规定天线电流下，Petra-M 和 TORIC 分别求解 HD28-N8、HD07-N12 与 AUG TEST1 的全波复电场。三个算例的 Petra-M 运行环境、物理输入和热算子都可离线恢复，运行时无需安装 TORIC。

| 算例 | 频率 / 环向模 | 天线电流 | 复电场误差 | 物理径向或法向导数误差 | 总功率密度图误差 |
|---|---|---:|---:|---:|---:|
| HD28-N8 | 28 MHz / 8 | 1 A | 0.0791% | 0.3724% | 0.1561% |
| HD07-N12 | 7 MHz / 12 | 1 A | 0.6237% | 0.8132% | 0.6965% |
| AUG TEST1 | 30.5 MHz / 12 | 1 kA | 0.6816% | 2.1861% | 0.2052% |

表中为两代码在规定分辨率和固定电流下的空间相对 L² 误差。TEST1 的端口功率闭合与近轴分辨率另有实测限制。[对照图与验收口径](comparison/README.md) · [学术报告 PDF](Benchmark_report_zh.pdf)

![HD28-N8 固定电流下的两代码复电场与空间差值](comparison/cases/HD28_N8/field.png)

## 按用途进入

| 目的 | 入口 |
|---|---|
| 看场形状、功率沉积和两代码差值 | [三例场图、分机制功率图和数据](comparison/README.md) |
| 复核论文中的功率误差 | [用 Python 与 NumPy 从两套密度图复算 15 项指标](comparison/README.md#复算功率误差) |
| 在新机器独立运行 Petra-M | [取得完整算例包](workspace-docs/README.md#运行三算例) → [安装、求解、观测和验收](README_zh.md) |
| 阅读或修改热模块 | [源码与物理方程 HTML](reports/hot-module.html) · [代码修改说明](reports/PetraM热模块与三算例代码修改说明.md) · [热响应核心](native/petram/phys/common/toric_dieltn.py) |

[开发源码](source) · [论文排版源稿](reports/benchmark.typ) · [发布包、工作台账与历史驱动](workspace-docs/README.md)
