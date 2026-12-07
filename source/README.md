# 热模块源码入口

| 要查的问题 | 实现位置 |
|---|---|
| 复算三例时运行哪份热响应代码？ | [本包运行时的介电响应](../native/petram/phys/common/toric_dieltn.py)；[固定电流求解入口](../run.py)。 |
| 微分项如何进入全波矩阵？ | [HD 场对齐 C⁰ 弱式](../native/field_aligned_c0_trial.py) 和 [TEST1 等离子体弱算子](../native/test1_plasma_weak_operator.py)。 |
| 如何查框架与射频模块的开发版本？ | [Petra-M 有限元框架](Petra-M) 和 [射频热模块开发树](PetraM_RF_TORIC_HOT)，其中包含 2D、轴对称和 3D 的接口与测试。 |

三个固定电流算例验证的是报告中指定的 2.5D 配置。三个算例的装配路径、函数与方程对应关系见[代码修改说明](../reports/PetraM热模块与三算例代码修改说明.md)和[物理方程对照](../reports/hot-module.html)。
