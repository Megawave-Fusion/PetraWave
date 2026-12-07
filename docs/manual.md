# Petra-M 2.5D 三算例独立复现包

以下命令从解压后的 `PetraM_2p5D` 目录执行。首次使用请先[下载和还原运行包](run.md)。

本包复现 2026 年 12 月 4 日三算例学术报告的 **Petra-M 侧**。HD28-N8、HD07-N12 和 AUG TEST1 都从规定的天线电流求复电场。首次运行者只需本包和一台具备 Python 3.12 的 Linux x86_64 工作站。Windows 可用 Ubuntu 24.04 的 WSL2。物理输入、网格选取、源项和边界装配代码、生产矩阵、数值库安装包及验收基准均随包提供。

| 算例标识 | 频率 | 环向模 | 极向模 | 等离子体与驱动 | 预期端口有功 |
|---|---:|---:|---:|---|---:|
| HD28_N8 | 28 MHz | 8 | −63 至 +63 | 解析 H/D 圆截面，223 个环带及轴核，1 A | 0.2401763292 W |
| HD07_N12 | 7 MHz | 12 | −63 至 +63 | 解析 H/D 圆截面，272 个环带及轴核，1 A | 0.6000866090 W |
| TEST1 | 30.5 MHz | 12 | −15 至 +15 | AUG 19314 平衡与剖面，102 环的主网格，近轴加密及桥接，1 kA | 138435.0128 W |

## 第一次运行

将 ZIP64 完整解压到本地磁盘。以下命令在解压得到的 `PetraM_2p5D` 目录执行。Linux 自带的 `sha256sum` 可核验每个文件。环境安装使用包内 Linux CPython 3.12 wheel，安装脚本会检查依赖和 MFEM 导入。建议使用独立的空环境目录和空输出目录，给 WSL 或 Linux 分配 16 GiB 以上内存。完整从物理输入重装配需要更多临时空间和时间。

磁盘较紧时可一次只解压并运行一个算例。任选一个算例标识，把包顶层的脚本、`native/`、`wheels_linux_cp312/`、`cases/该算例/` 和 `validation/该算例/` 解压至原相对路径即可。`products.sha256` 的整包核验命令针对完整解压的情况。

```bash
sha256sum --quiet -c products.sha256
python3.12 setup_offline.py "$HOME/.venvs/petram-2p5d"
source "$HOME/.venvs/petram-2p5d/bin/activate"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=1
for c in HD28_N8 HD07_N12 TEST1; do
  python run.py "$c" "../output/$c" || exit 1
  python validate.py "$c" "../output/$c" || exit 1
  python plot.py "$c" "../output/$c" || exit 1
done
```

每个目录得到 `electric.npz`、`solve.json` 和 `field.png`。HD 文件含三个物理分量的环带及磁轴核系数、界面迹和径向网格；TEST1 文件含等离子体和真空的三分量复系数、天线片场及其电流右端。HD 的真空在这条复现路径中以等价端口响应参加联立求解，输出覆盖报告采用的整个等离子体和天线功率。TEST1 的原始模系数到 V/m 的转换及每个算例的极向合成都在 `plot.py` 中。绝对幅值跟随固定电流。

`run.py` 读取随包 Petra-M 生产单元算子，重新求解全域自由度。HD 求解器先解全部环带界面，再逐环回代内部自由度。单元文件中的 `schur` 是静力凝聚矩阵，`lift` 将两个端点的未知量恢复到内部；两者由本侧有限元矩阵产生。天线驱动由独立的真空域消元传递到等离子体边界。TEST1 求解器直接组装本侧各通道矩阵、轴核、界面约束、PEC 外壁和天线右端，并对原方程回代。报告归档的场仅放在 `validation/` 供 `validate.py` 事后比较。

HD07 的环带内部自由度消元涉及大数相消。包中的 `trace_correction/` 保存按每个单元的原始矩阵计算的高精度 Schur 修正。求解器以普通精度矩阵做快速分解，以修正后的端点方程计算残差并迭代校正。修正只取决于物理矩阵，对任意端点试探场均适用。从物理输入重装配会重新生成这些修正。算法在 `precise_trace.py`。

## 重算功率沉积

需要导出画图网格上的复矢量时，运行 `python plot.py TEST1 ../output/TEST1 --samples`。附加的 `field_samples.npz` 含米制 R、Z 坐标、三个局域电场分量（V/m）及物理导数（V/m²）。HD 为物理径向导数，TEST1 为包含局域基底导数的物理法向导数。报告定量积分采用各算例的高阶求积，图像采样可用于检查形状与相位。

以下命令由刚求得的电场及其空间导数重新计算热响应和空间沉积。单壳检查通常比全图快得多。`--shell` 从 0 开始，完整计算时去掉这个参数。每个进程会持有一份热响应工作区，内存较少时使用 `--jobs 1`。

```bash
python observe.py TEST1 ../output/TEST1 --shell 70
python validate.py TEST1 ../output/TEST1 --power ../output/TEST1/power_shell_70.npz

for c in HD28_N8 HD07_N12 TEST1; do
  python observe.py "$c" "../output/$c" --jobs 2 || exit 1
  python validate.py "$c" "../output/$c" --power "../output/$c/power.npz" || exit 1
  python plot.py "$c" "../output/$c" || exit 1
done
```

完整输出的 `power.npz` 以 **径向壳 × 通道 × 极向位置** 存放密度，并给出每格物理体积。HD 的零阶、离子 FLR、电子 TTMP、混合电子项和总弱功单位为 1 A 下的 W/m³。TEST1 的 H 基频、D 二次谐波、电子 FW、电子 IBW、总沉积及 D 基频、H 二次谐波尾项单位为 1 kA 下的 MW/m³。将同一通道的密度乘体积再求和即可得到 W 或 MW。TEST1 的分粒子沉积诊断与原方程体积弱功采用不同定义，需分别跟报告对应表格比较。`power.png` 展示前五项，保留正负号，颜色在各图绝对值的第 99 百分位饱和，数值文件保留全部极值。

## 仅给物理输入，重新装配

`cases/HD*/torica.inp` 是通用文本格式的物理参数表；`mesh.npz` 定义报告使用的节点、基函数选择与模态归一化，`vacuum.json` 定义真空间距和求积规则。TEST1 的 `equigs_19314` 与 `profnt_19314a` 分别给出平衡与实验剖面，`g019314.T06500` 随包供溯源，`annulus.json` 记录环带与求积细分。没有这些物理量不能唯一指定 AUG 放电；本包已备齐。文件名中出现 TORIC 对应模型沿革或输入格式。

```bash
c=TEST1
python rebuild.py "$c" "../assembled/$c" &&
python run.py "$c" "../rebuilt_output/$c" --assembled "../assembled/$c" &&
python validate.py "$c" "../rebuilt_output/$c"
```

将 `c` 换成任一 HD 算例可使用同一入口。HD 支持 `--part boundary` 和 `--part rings --first 0 --stop 1`（左闭右开）分别重建外区/轴核与指定环带，完整求解需要本例全部环带。采用不同基底表达同一真空接口时，直接比较对等离子体迹的作用 `Vᴴ S V` 和 `Vᴴ load` 更有意义。完整重建保留报告中的全部模态耦合与热导数项。调整物理参数需要为新配置重新生成离散与观测输入并单独验证。

Linux 安装了 `bubblewrap` 时，可在关闭网络的隔离环境中验证三个步骤。第一条从本案生产算子重新求场。第二条读取本次复场、物理输入与观测网格，重新计算指定壳层的沉积。第三条仅挂载物理输入和网格控制，从零装配一个环带。隔离环境中均无法读取历史场与校验目录。

```bash
PYTHON="$(command -v python)" bash isolated.sh HD28_N8 ../isolated/HD28_N8
PYTHON="$(command -v python)" bash isolated_observe.sh HD28_N8 ../isolated/HD28_N8 --shell 0
PYTHON="$(command -v python)" bash isolated_rebuild.sh HD28_N8 ../scratch/HD28_N8 --part rings --first 0 --stop 1
```

## 如何理解复现结果

- `validate.py` 逐组比较原始复系数，保留幅值和相位，同时比较端口有功、无功。功率图使用各通道自身为分母的体积加权相对 L²。验收时 `validation/` 可移走，求解和制图仍可进行；运行 `validate.py` 时再放回。
- `acceptance.json` 记录本次交付在本地实际完成的独立复跑、装配和后处理检查。`native_source_index.json` 给出专用驱动的源文件、符号与原始源码指纹。热响应核心见 `native/petram/phys/common/toric_dieltn.py`、`toric_rotdiv.py` 和 `native/field_aligned_c0_trial.py`、`native/test1_plasma_weak_operator.py`。
- 附件 `Benchmark_report_zh.pdf` 给出此前两套程序的物理对照。报告中的跨程序误差与这里对同一 Petra-M 解的复现误差衡量不同问题。使用其他求解器验证、或复现图中的 TORIC 一栏，须另有对方的解。
- 独立性适用于本项目的三套 2.5D 驱动和对应的热模型。运行者无需 TORIC 的 Fortran 程序、库、磁面系数输出或边界场。模型遵循与 TORIC 对标的物理近似，部分系数按其公式移写；此验证的直接对象是项目的 Python/MFEM 热模块及专用求解驱动。

## 本次交付的实测结果

三个算例分别在隔离环境中重求场、重算全部观测壳层的沉积。误差以报告中同一 Petra-M 配置的归档解为参考。场列比较原复系数（HD 为全部环带，TEST1 为等离子体），功率列取各通道体积加权误差的最大值。逐分量、真空或磁轴区及端口的记录见 `acceptance.json`。

| 算例 | 端口有功 / W | 复系数相对 L² | 通道空间相对 L² 最大值 | 本次复跑图 |
|---|---:|---:|---:|---|
| HD28_N8 | 0.2401763292 | 2.57e-10 | 1.84e-10 | [电场](../benchmarks/HD28_N8/figures/petram-field.png) · [功率](../benchmarks/HD28_N8/figures/petram-power.png) |
| HD07_N12 | 0.6000866087 | 2e-09 | 1.95e-08 | [电场](../benchmarks/HD07_N12/figures/petram-field.png) · [功率](../benchmarks/HD07_N12/figures/petram-power.png) |
| TEST1 | 138435.0128 | 1.13e-15 | 1.2e-14 | [电场](../benchmarks/TEST1/figures/petram-field.png) · [功率](../benchmarks/TEST1/figures/petram-power.png) |

整包解压后的文件约占 20.5 GiB。Python 环境、运行输出及从零装配目录需另留空间。
