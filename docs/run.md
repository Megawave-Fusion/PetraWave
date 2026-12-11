# 下载与恢复

## D3-N8

使用 Linux 或 WSL2、Python 3.12 和[仓库记录的 NumPy、SciPy、Matplotlib 版本](../src/solver/requirements.txt)。D3-N8 可直接从仓库中的剖面求场，独立运行无需安装 TORIC 或 MFEM。以下命令从仓库根目录执行。仅复算 D3-N8 时，也可从 v1.1 下载独立运行包，解压后在同名目录执行相同命令。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python src/solver/run.py D3_N8 ../result-D3
python src/solver/observe.py D3_N8 ../result-D3
python src/solver/validate.py D3_N8 ../result-D3 --power ../result-D3/heating/power.json
python src/solver/plot.py D3_N8 ../result-D3 --samples
```

默认装配和求解的径向单元数为 1,920，等离子体和真空分别取 31 和 11 个极向模。`field.npz` 保存复数自由度，`heating/profiles.csv` 给出两种吸收通道的磁面平均剖面，`heating/power.json` 给出本方网格积分。`validate.py` 检验本方复跑一致性，`python tools/check_power.py D3_N8` 独立复算与 TORIC 的空间误差。[算例页](../benchmarks/D3_N8) · [复现附件](https://github.com/Megawave-Fusion/PetraWave/releases/tag/v1.1)

## 下载 D3-N8 离线附件

```bash
gh release download v1.1 -R Megawave-Fusion/PetraWave -D assets -p 'd3-n8-*.zip' -p SHA256SUMS
(cd assets && sha256sum -c SHA256SUMS)
unzip -q assets/d3-n8-solver.zip
unzip -q assets/d3-n8-reference.zip
```

独立求解的环境、物理输入和命令见解压后的 `PetraWave-D3/README.md`。程序包自带 CPython 3.12 的 Linux x86_64 依赖。另一个目录 `D3-reference/` 包含 TORIC 数值输出、共同观测格和谱宽审计，供跨代码复核使用。

## 运行三算例

前三例的运行包包括物理输入、已装配的 Petra-M 算子、观测网格、Linux x86_64 / Python 3.12 离线依赖和验收参考。以下命令在 Linux 或 WSL2 使用，整包压缩约 19.24 GiB，解压约 20.5 GiB，运行输出需另留空间。

```bash
gh release download v2026.12.04 -R Megawave-Fusion/PetraWave -D assets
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

另两例的标识为 `HD07_N12` 和 `TEST1`。换例时也应换输出目录。若要从物理输入重新装配，按[完整运行手册](manual.md)运行 `rebuild.py`。[正式运行包](https://github.com/Megawave-Fusion/PetraWave/releases/tag/v2026.12.04)

## 从已保存的电场重算一个壳层

已有求解输出时，在解出的 `PetraM_2p5D` 目录执行，例如 HD28 的第 110 壳层。壳编号从零开始。HD07 和 TEST1 的本次抽查编号分别为 135、70。

```bash
python observe.py HD28_N8 ../result-HD28 --shell 110
python validate.py HD28_N8 ../result-HD28 --power ../result-HD28/power_shell_110.npz
```

若从封存电场起步，可在下节恢复出的 `acceptance/HD28_N8`、`acceptance/HD07_N12` 或 `acceptance/TEST1_offline` 中取 `electric.npz` 与 `solve.json`，复制到新的结果目录再执行上述命令。[三例抽查记录](../benchmarks)

也可从 Git 仓库根目录调用复核脚本。下面假定独立运行包解压为当前目录下的 `PetraM_2p5D`，已恢复的工作区名为 `PetraM2.5d`，且已激活前述环境。第一个命令将结果写入新目录，第二个命令在临时目录里从物理输入重建一个环并输出逐数组的范数差。

```bash
python tools/replay.py HD28_N8 ../review-HD28 --shell 110 --package PetraM_2p5D --acceptance PetraM2.5d/acceptance
python tools/check_cell.py HD28_N8 --package PetraM_2p5D --bundle 'assets/PetraM_2p5D_三算例独立复现包.zip'
```

## 恢复开发工作区的封存版本

在同一 `assets` 目录中备齐两个旧版本的分卷，选择全新的输出路径。恢复器校验分卷和原始工作区的 596 个文件。这个数字对应 2026-12-07 首次迁移时的快照。

```bash
gh release download v2026.12.04 -R Megawave-Fusion/PetraWave -D assets --skip-existing
gh release download v2026.12.07 -R Megawave-Fusion/PetraWave -D assets --skip-existing
python3 assets/restore_workspace.py assets PetraM2.5d
```

[开发工作区发布包](https://github.com/Megawave-Fusion/PetraWave/releases/tag/v2026.12.07) · [原始快照范围](archive/backup.md) · [封存清单](archive/inventory.sha256)

## 查阅后续工作台账

[研究方法补件](https://github.com/Megawave-Fusion/PetraWave/releases/tag/v2026.12.07-review)中的 `petram-methods.zip` 保存更新后的主台账、51 个历史实验目录的索引、两份按原求解记录哈希找回的 p1238 驱动、历史 HTML 生成脚本和后处理入口。下载后可用随附的 `SHA256SUMS` 核对 ZIP；包内也有逐文件校验清单。历史记录中的盘符和父阶段路径指向当时工作区。旧试验的全部中间矩阵未纳入这个补件。

日常复核论文请直接使用[仓库中的数据和功率程序](../benchmarks/README.md)。
