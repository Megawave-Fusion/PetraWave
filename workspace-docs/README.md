# 下载与恢复

## 运行三算例

正式运行包包括物理输入、已装配的 Petra-M 算子、观测网格、Linux x86_64 / Python 3.12 离线依赖和验收参考。下载需要能读取组织私有仓库的 GitHub 账号。以下命令在 Linux 或 WSL2 使用，整包压缩约 19.24 GiB，解压约 20.5 GiB，运行输出需另留空间。

```bash
gh release download v2026.12.04 -R Megawave-Fusion/petram-toric-2p5d-benchmarks -D assets
python3 assets/restore_bundle.py assets
unzip -q 'assets/PetraM_2p5D_三算例独立复现包.zip'
cd PetraM_2p5D
python3.12 setup_offline.py "$HOME/.venvs/petram-2p5d"
source "$HOME/.venvs/petram-2p5d/bin/activate"
python run.py HD28_N8 ../result-HD28
python observe.py HD28_N8 ../result-HD28 --jobs 1
python validate.py HD28_N8 ../result-HD28 --power ../result-HD28/power.npz
python plot.py HD28_N8 ../result-HD28 --samples
```

另两例的标识为 `HD07_N12` 和 `TEST1`。换例时也应换输出目录。若要从物理输入重新装配，按[完整运行手册](../README_zh.md)运行 `rebuild.py`。[正式运行包](https://github.com/Megawave-Fusion/petram-toric-2p5d-benchmarks/releases/tag/v2026.12.04)

## 从已保存的电场重算一个壳层

已有求解输出时，在解出的 `PetraM_2p5D` 目录执行，例如 HD28 的第 110 壳层。壳编号从零开始。HD07 和 TEST1 的本次抽查编号分别为 135、70。

```bash
python observe.py HD28_N8 ../result-HD28 --shell 110
python validate.py HD28_N8 ../result-HD28 --power ../result-HD28/power_shell_110.npz
```

若从封存电场起步，可在下节恢复出的 `acceptance/HD28_N8`、`acceptance/HD07_N12` 或 `acceptance/TEST1_offline` 中取 `electric.npz` 与 `solve.json`，复制到新的结果目录再执行上述命令。[三例抽查记录](../comparison/cases)

也可从 Git 仓库根目录调用复核脚本。下面假定独立运行包解压为当前目录下的 `PetraM_2p5D`，已恢复的工作区名为 `PetraM2.5d`，且已激活前述环境。第一个命令将结果写入新目录，第二个命令在临时目录里从物理输入重建一个环并输出逐数组的范数差。

```bash
python comparison/replay_observations.py HD28_N8 ../review-HD28 --shell 110 --package PetraM_2p5D --acceptance PetraM2.5d/acceptance
python comparison/check_cell.py HD28_N8 --package PetraM_2p5D --bundle 'assets/PetraM_2p5D_三算例独立复现包.zip'
```

## 恢复开发工作区的封存版本

在同一 `assets` 目录中备齐两个旧版本的分卷，选择全新的输出路径。恢复器校验分卷和原始工作区的 596 个文件。这个数字对应 2026-12-07 首次迁移时的快照。

```bash
gh release download v2026.12.04 -R Megawave-Fusion/petram-toric-2p5d-benchmarks -D assets --skip-existing
gh release download v2026.12.07 -R Megawave-Fusion/petram-toric-2p5d-benchmarks -D assets --skip-existing
python3 assets/restore_workspace.py assets PetraM2.5d
```

[开发工作区发布包](https://github.com/Megawave-Fusion/petram-toric-2p5d-benchmarks/releases/tag/v2026.12.07) · [原始快照范围](备份与恢复说明.md) · [封存清单](全目录.sha256)

## 查阅后续工作台账

[研究方法补件](https://github.com/Megawave-Fusion/petram-toric-2p5d-benchmarks/releases/tag/v2026.12.07-review)中的 `petram-methods.zip` 保存更新后的主台账、51 个历史实验目录的索引、两份按原求解记录哈希找回的 p1238 驱动、历史 HTML 生成脚本和后处理入口。下载后可用随附的 `SHA256SUMS` 核对 ZIP；包内也有逐文件校验清单。历史记录中的盘符和父阶段路径指向当时工作区。旧试验的全部中间矩阵未纳入这个补件。

日常复核论文请直接使用[仓库中的数据和功率程序](../comparison/README.md)。
