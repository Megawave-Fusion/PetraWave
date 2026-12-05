# Petra-M 热模块与三例固定电流求解的代码修改说明

版本快照 · 2026-12-04　｜　HD28-N8、HD07-N12、AUG TEST1（19314）

## 从哪里开始读

**公式从材料系数读起，算例从独立驱动读起。** 以 HD28 为例，输入的密度、温度、磁场和每个试探模的平行波数先产生复系数；四类材料弱式块在角向耦合所有保留模；径向和极向离散与自产生的真空、天线片电流和壁边界一起给出受迫全域解。TEST1 共用四块收缩公式，增加了实平衡几何、实测剖面输入、单独的轴条件和分粒子沉积诊断。

| 要找的实现 | 可直接打开的源码与符号 |
|---|---|
| 从物理输入得到局域热系数 | [toric_dieltn.py](../../src/PetraM_RF_TORIC_HOT/python/petram/phys/common/toric_dieltn.py) · toric_dieltn_coefficients；[HD 批量求值](../../benchmarks/hd28_hd07_independent_2p5d/batched_real_hot_provider.py) · BatchedRealHotProvider |
| HD 和 TEST1 **共同使用的热算子** | [factorized_full_hot_provider.py](../../benchmarks/hd28_hd07_independent_2p5d/factorized_full_hot_provider.py) · full_components；[局域张量与离子 FLR 模态块](../../src/PetraM_RF_TORIC_HOT/python/petram/phys/common/toric_poloidal_hot.py)；[TTMP 与混合电子弱式](../../src/PetraM_RF_TORIC_HOT/python/petram/phys/common/toric_ttmp_weak_form.py) |
| TEST1 磁面响应和面积测度 | [test1_plasma_weak_operator.py](../../benchmarks/hd28_hd07_independent_2p5d/test1_plasma_weak_operator.py) · surface_geometry、plasma_surface_blocks，返回 curl、zero_order、flr、ttmp、mixed_electron |
| 在普通 Petra-M 域菜单中接入热模型 | [em2da_toric_hot.py](../../src/PetraM_RF_TORIC_HOT/python/petram/phys/em2da/em2da_toric_hot.py) · EM2Da_ToricFLR；[辅助变量与面通量](../../src/PetraM_RF_TORIC_HOT/python/petram/phys/common/toric_flr_2da_mixed.py) |
| 三次最终独立驱动 | [HD28 solve](../../benchmarks/hd28_hd07_independent_2p5d/solve_hd28_wider_223_disk.py) · [HD07 solve](../../benchmarks/hd28_hd07_independent_2p5d/solve_hd07_dyadic_disk_5632_design.py) · [TEST1 drives](../../benchmarks/hd28_hd07_independent_2p5d/drive_test1_factored_axis_validation.py) |

四个入口（普通域类、两个 HD 的 solve、TEST1 的 drives）内已加源码备注。三例采用项目专用的全域装配与求解驱动；在 GUI 中选择普通热域并不会自动执行这些 benchmark。材料公式一致与任意网格上的两种装配完全等价，是两个需要分别验证的命题。

## 1　原版基线与修改量

用当前源码声明的版本对齐三个正式源码包。核心采用 petram 26.8.9；射频采用 petram_rf 26.2.7，叠加提供原有冷等离子体及 local-k 模型的 petram_rfp 26.2.10。后两个包共享 petram 命名空间，仅比较其中一个会把原版已有的 Maxwell 代码计为新增。逐文件清单生成器在内存中读取发布包，先验证发布包 SHA-256，再对归一化换行后的源代码作行级比较。[核心发布包](https://pypi.org/project/petram/26.8.9/) · [RF 发布包](https://pypi.org/project/petram-rf/26.2.7/) · [RFP 发布包](https://pypi.org/project/petram-rfp/26.2.10/)

| 范围 | 新增文件 | 修改文件 | 当前树缺少 | 增加 / 删除行 |
|---|---:|---:|---:|---:|
| 核心 python/petram 运行包 | 0 | 5 | 0 | 22 / 13 |
| RF + RFP 的 python/petram 运行包 | 35 | 6 | 2 | 17,371 / 541 |
| 核心全树指定源码及配置（含运行包） | 6 | 6 | 0 | 183 / 15 |
| RF 全树指定源码及配置（含运行包） | 56 | 7 | 2 | 21,927 / 542 |

新增量包括 2.5D、3D、端口和其他验证所用公共实现。快照差异不能追溯个人逐行作者；“缺少”的两个发布包文件为 ec/ec_model.py 和 em3d/templates/coldplasma.py，现有 em2da_coldplasma.py 仍在。项目外层 benchmark 脚本另行统计，七个求解、观测和验收入口显式导入可达 203 个不同本地脚本，含仅供诊断或其他分支使用的函数。附表逐文件列出路径、状态、增删行和驱动依赖。另附可重建数字的程序及发布包摘要。[逐文件清单](源码逐文件差异.md) · [清单生成器](source_inventory.py)

## 2　物理方程怎样改变

如需检查每一行，上游三个发布包与本地两个运行包的 **48 个 Python 文件**逐行对照可直接搜索函数名；附表中的全树统计还另计配置、随库工具、测试。[运行包逐行差异](运行包逐行差异.diff)

原有 Maxwell 频域旋度算子和外加电流仍提供框架。采用 \(e^{-i\omega t}\) 记号，连续方程的 SI 形式为
\[
 \nabla\times\mu_r^{-1}\nabla\times E-k_0^2E=i\omega\mu_0(J_\mathrm{ant}+J_\mathrm{pl}).
\]
冷模型取 \(J_\mathrm{pl}=-i\omega\epsilon_0(K_\mathrm{cold}-I)E\)，在积分点形成乘法型质量矩阵。原版还提供预设局域波数的 local-k 接口。三个热算例采用 TORIC 的 Maxwellian 有限拉莫尔半径（FLR）近似，保留沿场动理学响应以及垂直方向最低非零 FLR 修正。对垂直波数的首个修正为二次阶，弱式可在检验场与试探场上各出现一个导数。其适用性受低阶 FLR 展开的尺度限制；IBW 阻尼通过色散闭合补入。

1. **局域热块。** 在局域 \((\psi,\eta,\parallel)\) 基底下 \(K_0=\bigl(\begin{smallmatrix}S&-iD&0\\ iD&S&0\\0&0&P\end{smallmatrix}\bigr)\)，\(S=(R+L)/2,\ D=(R-L)/2\)。每个极向试探模有自己的 \(k_{\parallel,m}=\mathbf b\cdot(n\nabla\phi+m\nabla\theta)\)。代码在归一化量上计算离子基频、二次谐波及电子响应，近共振区用等离子体色散函数 \(Z\)，远离时用渐近式，按输入启用展宽。三个算例的无碰撞设置允许动理学相位滞后产生吸收。
2. **离子 FLR。** 圆偏振通道先将三个场分量及其斜率投到磁面微分组合，再用 rho、lambda_i、经选择的 IBW 电子阻尼修正等系数形成双线性型。几何导数包括基矢变化。源码中的材料系数 rho 与归一化磁面坐标同名，物理意义不同。[几何微分](../../src/PetraM_RF_TORIC_HOT/python/petram/phys/common/toric_rotdiv.py) · [IBW 表面闭合](../../src/PetraM_RF_TORIC_HOT/python/petram/phys/common/toric_ibw_eld.py)
3. **电子 TTMP 与交叉项。** 平行扰动磁场由 \((\nabla\times E)_\parallel/(i\omega)\) 决定。clbe 给出压缩磁场的 TTMP 响应；cxie 连接平行电场与压缩磁场。混合功有符号。局域基反射会改变轴向量分量的符号，TEST1 在构造 curl 通道时明确实施该变换；交叉项对它尤其敏感。
4. **保留模间耦合。** 写 \(E=e^{in\phi}\sum_m u_m(\rho)e^{im\theta}\)。三分量值和径向斜率组成六个交错的局域试探量。对通道 \(a\)，典型弱块的结构为
\[
 A^{a}_{m'm}  =\int d\rho\ \langle e^{i(m-m')\theta}
       B_{m'}^\dagger H_{a,m} B_m\,J\rangle_{\theta}.
\]
\(B\) 含基函数、导数或旋度，\(H\) 含复材料响应；有些交叉块左右投影不同。full_components 对有符号模差 \(m'-m\) 取 FFT 系数，局域质量项只落在场值自由度，导数项同时进入斜率块。测度只计一次。物理解包含保留谱内的跨模耦合；供材料求值使用的色散根、线性求解的预条件器均不替代微分算子。

## 3　代码按职责怎样接入

| 职责 | 文件与改动 |
|---|---|
| 2.5D Maxwell 模型与域 | em2da_model.py 注册热辅助空间；标准混合形式在原有两个电场空间后增加六个方向导数和六个乘子。严格极向谱选项用保留模直接表示角向导数。em2da_e.py 将电本质边界限制在两个电场空间。em2da_lkplasma.py 在已有类上新增 240 行接口，可创建热质量块、FLR 单元和混合贡献。em2da_toric_hot.py 连接材料、辅助弱式、面通量和伴随。原冷域保留可作回归。 |
| 边界与电流片 | em2da_interior_sheet.py、em2da_toric_antenna.py 和 common/toric_antenna_source.py 提供片源接口。独立驱动用 [输入电流映射](../../benchmarks/hd28_hd07_independent_2p5d/input_only_toric_equivalent_antenna_source.py) 构造保留复谱；内外界面通过场与磁通量的匹配方程连接，外壁实施模型规定的导体条件。 |
| HD 环区与正则核心 | [field_aligned_c0_trial.py](../../benchmarks/hd28_hd07_independent_2p5d/field_aligned_c0_trial.py) 装配环单元；[drive_targeted_whole_hot_disk.py](../../benchmarks/hd28_hd07_independent_2p5d/drive_targeted_whole_hot_disk.py) 恢复完整解。复用有输入和代码摘要的环块、正则核心和自己装配的真空外区。HD28 扩大高阶极向区；HD07 对嵌套径向网格和参考真空首格分别做控制。 |
| TEST1 实平衡 | [几何](../../benchmarks/hd28_hd07_independent_2p5d/build_test1_native_domain.py)、[局域材料输入](../../benchmarks/hd28_hd07_independent_2p5d/test1_constitutive_inputs.py)、[物理旋度](../../benchmarks/hd28_hd07_independent_2p5d/test1_physical_curl_blocks.py)、[IBW 响应](../../benchmarks/hd28_hd07_independent_2p5d/test1_ibw_eld_response.py)。曲线坐标中保留交叉度规、场向基的导数和径向测度；按算例在 ρ>0.975 对平行场实施边缘惩罚。 |
| TEST1 核心、界面、外区 | [轴条件](../../benchmarks/hd28_hd07_independent_2p5d/test1_factored_axis_tangent.py) 的 RegularAxisTangent 先约去平衡切向量的共同 ρ 因子，再构造极细首格的轴值约束。[独立全域求解](../../benchmarks/hd28_hd07_independent_2p5d/solve_test1_native_exterior_once.py) 耦合 Hermite 核心、C⁰ 环区与真空。外区静态消元保留自产矩阵、同电流右端和回代。 |
| 功率观测 | HD 在各自的场上恢复零阶、离子 FLR、电子 TTMP、mixed-electron 四项有符号弱功。TEST1 另用 [HeatingSurface](../../benchmarks/hd28_hd07_independent_2p5d/test1_species_observer.py) 计算 H 基频、D 二次谐波、电子 FW、电子 IBW 和极小离子尾项；对同一观测体积做积分。 |
| 3D 库的已有工作 | [em3d_toric_hot.py](../../src/PetraM_RF_TORIC_HOT/python/petram/phys/em3d/em3d_toric_hot.py) 有 FLR、SSFW 两个域类；em3d_model.py 增设混合空间，em3d_div.py 限定散度乘子的边界归属，em3d_extj.py 支持指定振荡源积分阶。三维混合装配在 common/toric_flr_3d_mixed.py。三例的误差表适用于固定环向模的 2.5D 驱动。 |
| 核心支持 | helper/dof_map.py 修正配对边界的第二侧坐标映射；helper/matrix_file.py 用 17 位有效数字导出复矩阵；solver/superlu_model.py 支持写出解向量。其余差异在切面输出和点云求值；逐文件清单给出规模。核心新增热物理位于 RF 扩展层。 |

## 4　怎样核验同一个物理问题

两程序从同一套物理输入分别形成天线电流及相位、各自的真空和等离子体矩阵，并分别求解。外区标量示意为 \(S=-A_{ie}A_{ee}^{-1}A_{ei}\)，有效驱动 \(g=-A_{ie}A_{ee}^{-1}j_e\)。本轮使用各自外区形成的 \(S,g\)。早期两边界固定为 TORIC 场迹、直接导入 TORIC 外区矩阵、或只验证同一 Hermite 离散的试验在台账中有单独记录。封存精细参考可用于选网格和事后误差度量；最终固定电流场比较保留原始幅相。

原自由方程检查 \(\|Ax-b\|/\|b\|\)（对相应行及其基准归一化）。功率分别检查天线做功、原方程体积弱功、以及分通道观测功。后两项来自不同公式时须分别标明。可重复提取以每次输出的 products.sha256 和 JSON 中 parent、manifests、code 为起点，先检来源再对积分箱和单位。报表上的 3% 指指定物理观测量的跨程序误差。TEST1 原 2×10⁻⁸ 单解功率线和本次接受的实测值都保留。

## 5　本次收尾实际改动与复现

- [参考诊断生成](../../benchmarks/hd28_hd07_independent_2p5d/replay_test1_gauss_point_species.py) 在建立 TORIC 观测器时可传入非均匀真空节点；[分批采样](../../benchmarks/hd28_hd07_independent_2p5d/compare_test1_dyadic_species.py) 从实际网格反求真空单元数，检查节点和场自由度一致；[工作进程](../../benchmarks/hd28_hd07_independent_2p5d/check_test1_finest_species.py) 支持新结果清单和共用探针。Fortran 参考沿用 TORIC 的物理诊断例程。
- [固定电流分粒子复算](../../benchmarks/hd28_hd07_independent_2p5d/observe_test1_refined_vacuum_species.py) 对 6 批径向分段使用相同探针及相邻点；[共振分区和同场交叉检验](../../benchmarks/hd28_hd07_independent_2p5d/audit_test1_refined_vacuum_deposition.py) 独立核对 Python 与 Fortran 功率单位和通道。给定已封存输入，在算例目录依次运行这两个脚本即可读取或生成本轮观测；各次全域解的耗时远大于读取结果。
- 四处新增代码备注前后，以 Python AST 去除位置信息后逐文件计算 SHA-256，四对相等。按字节校验的材料内核及历史缓存仍沿用原摘要。运行包的增删行包含这次备注；完整档案记录的是生成该档案时的源码摘要。
- 运行环境须同时能导入项目的核心包与 RF 包，并有 NumPy、SciPy、PyMFEM；TORIC 复算还取决于本地 Fortran 构建和原始平衡、剖面及缓存。历史驱动的分盘路径与归档入口保存在原 manifests。发布到其他主机前，应先把这些依赖改为配置输入，详见[工作计划](聚变波加热代码发展计划.md)。

物理模型参考：M. Brambilla, *Plasma Physics and Controlled Fusion* 41 (1999), 1–34；电子 IBW 阻尼闭合见 *Nuclear Fusion* 38 (1998)。[TORIC 全波模型](https://doi.org/10.1088/0741-3335/41/1/002) · [IBW 阻尼](https://doi.org/10.1088/0029-5515/38/12/306)
