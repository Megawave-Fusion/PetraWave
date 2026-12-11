# PetraWave 2.5D 求解器

在数值环境中执行 `python src/solver/run.py --version` 可查看当前 Git 源码版本。

这里保留离线包的内部目录结构。`run.py`、`rebuild.py`、`observe.py` 和 `validate.py` 分别负责求解、装配、观测和验收。生产矩阵与离线 Python 依赖由 [Release 运行包](../../docs/run.md) 提供。

| 要查看的内容 | 路径 |
|---|---|
| 四个算例的物理输入 | [HD28-N8](cases/HD28_N8) · [HD07-N12](cases/HD07_N12) · [AUG TEST1](cases/TEST1) · [D3-N8](cases/D3_N8) |
| D3-N8 求解与验证 | [算例驱动](d3/solve_d3_disk.py) · [高谐波系数](d3/petram_d3_response.py) · [原生网格功率](d3/observe_d3.py) · [固定电流复算命令](../../docs/run.md#d3-n8) |
| 求解器调用的热模块 | [介电响应](native/petram/phys/common/toric_dieltn.py) · [HD 弱式](native/field_aligned_c0_trial.py) · [TEST1 弱式](native/test1_plasma_weak_operator.py) |
| 验收参考 | [单程序复跑记录](acceptance.json) · [各算例的参考数组](validation) |

[完整运行手册](../../docs/manual.md) · [射频组件许可证](LICENSE_PetraM_RF) · [版权声明](COPYRIGHT_PetraM_RF)
