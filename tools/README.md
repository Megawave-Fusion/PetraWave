# 复核工具

## 复算功率误差

在仓库根目录用装有 NumPy 的 Python 3 运行。程序读取两套程序的共网格密度和体积，分别计算每个通道的空间误差和积分功率，并与原始验收记录核对。

```bash
python tools/check_power.py HD28_N8
python tools/check_power.py HD07_N12
python tools/check_power.py TEST1
python tools/check_power.py D3_N8
```

前三例各复算五项。D3-N8 复算氘三次谐波及电子通道的二维误差、径向误差和两侧密度图的绝对体积分。成功时显示 `"matches_sealed_comparison": true`。[指标定义与参考值](../benchmarks/README.md)

## 复核求解过程

以下两个工具需要完整离线包。先按[运行指南](../docs/run.md)准备求解环境、工作区或原始 ZIP，然后在仓库根目录执行。

| 工具 | 用途 |
|---|---|
| [replay.py](replay.py) | 读取已保存的电场，重画图，可从场重新积分指定壳层。 |
| [check_cell.py](check_cell.py) | 从物理输入重建指定算例的代表单元，逐数组与封存数据比较。 |
| [restore](restore) | 拼接并校验 Release 分卷，恢复离线包或封存工作区。 |

[壳层与单元复核示例](../docs/run.md#从已保存的电场重算一个壳层) · [单程序隔离复跑验收结果](../src/solver/acceptance.json)
