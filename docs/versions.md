# PetraWave 版本记录

## v1.0 · 2026-12-08

首个正式版本锁定 HD28-N8、HD07-N12、AUG TEST1 三套 2.5D 固定电流配置，包含热模块、独立 Petra-M 求解入口、TORIC 对照数据和逐通道复核工具。三个算例的复电场空间相对 L² 误差分别为 0.0791%、0.6237%、0.6816%。适用范围、功率闭合和近轴敏感性见[算例说明](../benchmarks/README.md)。

| 用途 | 固定入口 |
|---|---|
| 引用代码、算例和图表 | [PetraWave v1.0 源码](https://github.com/Megawave-Fusion/PetraWave/tree/v1.0) · [正式发布页](https://github.com/Megawave-Fusion/PetraWave/releases/tag/v1.0) |
| 下载三算例的生产矩阵与离线运行环境 | [运行包 v2026.12.04](https://github.com/Megawave-Fusion/PetraWave/releases/tag/v2026.12.04) · [恢复步骤](run.md) |
| 恢复历史工作区或查询求解驱动 | [工作区 v2026.12.07](https://github.com/Megawave-Fusion/PetraWave/releases/tag/v2026.12.07) · [方法补件 v2026.12.07-review](https://github.com/Megawave-Fusion/PetraWave/releases/tag/v2026.12.07-review) |

## 编号规则

正式标签采用 `v主版本.次版本[.修订号]`。修订号为零时省略。版本按数字分段比较。

| 示例 | 何时使用 |
|---|---|
| `v1.0.1` | 向后兼容的缺陷修复或文档勘误。数值修复若影响既有结果，发布说明须列出受影响算例及修复前后的指标。 |
| `v1.1` | 新增兼容的物理能力、算例或分析功能，既有输入和约定仍可使用。 |
| `v2.0` | 输入、输出、物理量定义或求解接口发生不兼容变化，需要迁移说明。 |

## 发布流程

1. 在本页新增版本、日期、改动和影响范围，同步修改 [求解器](../src/solver/run.py) 的 `__version__`。
2. 从仓库根目录运行 `python src/solver/run.py --version`，并按[复核命令](../tools/README.md)检查三个算例。若求解或观测发生变化，需重跑受影响算例，记录场、功率及闭合指标。
3. 将版本标签固定在通过验收的提交上，发布同名 GitHub Release，列明它采用的运行包和参考数据。已发布的标签和数据保持可追溯；后续更正使用新版本号。
