# 源码

| 目录 | 用途 |
|---|---|
| [solver](solver) | 四个算例的 2.5D 求解入口、物理输入和校验参考。D3-N8 采用[高谐波热响应](solver/d3/petram_d3_response.py)和[圆截面弱式装配](solver/d3/solve_d3_disk.py)。 |
| [rf](rf) | 射频物理模块的开发源码，含轴对称、二维和三维接口及测试。 |
| [framework](framework) | 本项目保存的 Petra-M 有限元框架源码。 |

阅读 2.5D 实现可从[热介电响应](solver/native/petram/phys/common/toric_dieltn.py)开始，再看 [HD 场对齐弱式](solver/native/field_aligned_c0_trial.py)及 [TEST1 等离子体弱式](solver/native/test1_plasma_weak_operator.py)。这些项进入复数矩阵后，由[固定电流驱动](solver/run.py)求解电场。

[物理方程对照](../docs/physics/model.html) · [实现说明](../docs/physics/changes.md) · [运行环境](../docs/run.md)
