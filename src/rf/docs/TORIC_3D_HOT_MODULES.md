# Petra-M EM3D TORIC 热模块

> 原生 TORIC/NHDS 外部测试见项目根目录
> `benchmarks/external_hot/REPORT_zh.md`。严格 SSFW 标记只适用于实数
> `N_parallel`、无碰撞和 `n_harmonics=41` 的局部闭合；3-D 全波功率审计仍需单独验收。

本目录新增两个 EM3D domain：

* HotPlasma(TORIC-FLR)：TORIC IFLR=1 的局域 Maxwellian 响应、FLR
  系数和 fast/slow/Bernstein 局域根；
* HotPlasma(TORIC-SSFW)：按 TORIC `t4_dieltn/t4_direl_hot` 的实数-k
  SSFW 局部闭合；TTMP 和电子混合导数项由 FLR 混合弱式接口单独装配。

两者都只在显式选择新 domain 时生效，旧的 Vac、Anisotropic、
LocalKPlasma 和已有算例不改变。

## 1. 共同的 3-D 方程

Petra-M 使用 exp(-i omega t) 约定，3-D 弱式的局域部分写成

    curl mu^{-1} curl E
    - omega^2 epsilon0 K(x) E
    - i omega sigma E
    = i omega J_ant.

新增模块把局域热响应放进

    C_epsilon(x) = -epsilon0 omega^2 c_norm K_phys(x),

然后由原有 VectorFEMassIntegrator 组装。mu 和 sigma 仍沿用 EM3D
的标准归一化和 PML 接口。

## 2. 坐标统一

给定 3-D 网格点的物理磁场 B=(Bx,By,Bz) 和输入的 kpe_vec，先构造

    b = B/|B|
    e1 = normalize(kpe_vec - (kpe_vec.b)b)
    e2 = b cross e1

令 Q=(e1,e2,b)，TORIC 的局域 Stix 张量

    Kloc = [[S,-iD,0], [iD,S,0], [0,0,P]]

通过 Kphys = Q Kloc Q^T 进入 Petra-M。这里的 x,y,z 是 3-D 网格
使用的物理分量；不会把 k_parallel、k_perp 当成 3-D 场的三个独立
方向。它们只定义局部响应的谱参数和局部基底。

## 3. TORIC-FLR

Toric3DFLRBackend 首先把 vtable 的 kpa（单位 1/m）换成

    N_parallel = c k_parallel / omega.

随后调用已经移植的 TORIC t4_dieltn collisionless Maxwellian 分支，
得到 R,L,S,D,P 和 (rho, lambda_i, lambda_e, xi_e)。jobflr=1 时局部
近似根为

    c_wsig = (rho + lambda_i)/2
    c_hb = c_ns + c_nr lambda_i + c_nl rho
    c_hc = c_nr c_nl

    Nperp_FW/BW^2 =
      (-c_hb +- sqrt(c_hb^2 - 4 c_wsig c_hc))/(2 c_wsig)
    Nperp_SW^2 = P                     (xomph2*denec > 50)
                 -(N_parallel^2-S)P/S (otherwise).

上面的二次式对应 FW/BW（旧文档误写为 FW/SW）。原程序还按判别式实部
分支：当 Re(discriminant)>0，直接使用 FW=-(Npar²-R)(Npar²-L)/(Npar²-S)、
BW=S/c_wsig；其他分支采用数值稳定的二次根形式并交换根。应以代码中的
分支实现和外部逐点对照为准，而不是无条件使用一条二次公式。

这三个根用于分支诊断和一致性检查。局域零阶矩阵仍是 TORIC 的
R,L,P 响应；它不是完整 FLR 算子。

完整的一阶 FLR 结构由 Toric3DFLRIntegrator 提供。每个 circular
branch 组装

    (T_plus W)* alpha_plus (T_plus E)
    (T_minus W)* alpha_minus (T_minus E)

其中 alpha_plus=(lambda_i+celdbw)/2、alpha_minus=(rho+celdbw)/2，且

    T E = c0 E - i c_m [(dx/deta) . grad] E
                + c_psi [(dx/dpsi) . grad] E.

这里第二个 TORIC 通道是 Fourier 模数 `m`，不是裸的 `d/deta`；因为
TORIC 使用 `exp(+i m eta)`，三维算子必须采用 `m=-i d/deta`。另外，旧 API
中的 `grad_eta`、`grad_psi` 名称仅为兼容保留，实际输入必须是坐标切向量
`dx/deta`、`dx/dpsi`，不能输入 reciprocal gradients `grad(eta)`、
`grad(psi)`。这个接口要求调用者提供已经从 TORIC 磁面/柱坐标映射得到的
ctj_plus、ctj_minus、Q 和上述两个切向量。因此不会错误地把一个
猜测的 kperp 永久塞进普通介电张量。旧的 `Toric3DFLRIntegrator` 仍保留
作回归对照，但正式路径使用
`Toric3DFLRMixedAssembler`：

    G_eta,j = -i (dx/deta) . grad(E_j),
    G_psi,j =     (dx/dpsi) . grad(E_j),

并用 H1 辅助变量和混合约束

    (W,G_a,j) + (a . grad(W), E_j)
        - integral_boundary W (a . n) E_j ds = 0.

对变量方向必须保留体积分 `(W div(a),E_j)`；eta 通道中的方向和散度都
同时乘 `-i`。当前实现通过
`direction_divergence`/`div_grad_eta`/`div_grad_psi` 显式提供这一项。
不能用常方向制造解通过来证明一般弯曲磁场或变量 PML 下已经正确，
因此变量方向反例回归仍然是必需的。

因此装配时只调用 H1 测试函数的 `CalcDShape` 和 H(curl) 试探函数的
`CalcPhysVShape`，不再对 H(curl) 形函数作单元内有限差分。将

    F_b = A_b,0 E + A_b,eta G_eta + A_b,psi G_psi

代入两个 circular branch 的 `(F_b(W), alpha_b F_b(E))`，再用
`lambda` 乘子保留上述约束，就得到稀疏的
`[E,G_eta,G_psi,lambda_eta,lambda_psi]` 块系统。调用方式为：

    domain.set_toric_flr_operator(..., discretization="mixed")
    blocks = domain.make_toric_flr_mixed_system(
        e_fes, aux_fes, base_form=assembled_E_form
    )

其中 `blocks["operator"]` 是 MFEM `BlockOperator`，`base_form` 或
`base_matrix` 会与 FLR 的 E-E 块相加，`aux_fes` 省略时自动用同阶 H1
空间。独立块驱动器可以用 `make_toric_flr_block_vector` 创建 RHS；传入
`e_rhs` 后它只填第 0 块，其余 12 个辅助块为零。串行 MFEM 默认由
`Toric3DAuxiliaryDerivativeAssembler` 逐边界面调用体 H(curl) 形函数，
直接装配 `∫_boundary (a.n) W E ds`；因此它不会把 H(curl) 的二维切向迹
误当成完整 Cartesian 场。`include_boundary_flux=False` 可回到只含体积分
的紧支撑测试形式。并行路径也使用同一局部体单元矩阵，通过 MFEM 的
`AssembleElementMatrix` 和 `ParMixedBilinearForm.ParallelAssemble()` 映射到
true DOF；当前 WSL 的并行 PyMFEM 已用 1 rank 和 2 rank smoke test 验证。
两 rank 结果中，完整常场残差为 `1.54e-16`，只含体积分的控制残差为
`0.745`。`run_toric_3d_complex_mixed_benchmark.py`
同时比较了“只含体积分”的常场残差和加入边界通量后的残差，后者约为
`1e-16`，并做了线性/二次制造场检查。
若方向来自线性 PML 的 `S^{-T}` 映射，它可以是复向量；弱导数和边界通量
都在 real/imag 模式下分别装配，不再取方向的实部。2-rank 回归中，复方向
的完整常场残差为 `1.75e-17`，去掉边界通量的对照为 `0.149`。

在 Python 驱动算例中，`discretization="explicit"` 会把旧的有限差分
积分器加入标准 E 空间装配，适合作为回归对照；`discretization="mixed"`
则在 Petra-M 预处理时自动把 12 个 H1 辅助变量加入根 EM3D，并由标准
`fill_bf/fill_mixed` 装配 13 个未知量块。E 仍为 ND，6 个 G 和 6 个
lambda 为 H1；已有 `EM3D_ExtJ` 只对 `kfes=0` 添加 RHS，因此天线源只
进入 E 块。混合域默认 `toric_flr_boundary_flux=True`，标准引擎也用体
单元局部矩阵加入精确边界通量；设为 false 只适合体积分控制实验。

必须在 `engine.preprocess_modeldata()` 前设置
`domain.set_toric_flr_operator(..., discretization="mixed")`。本地
`run_toric_3d_full_engine_smoke.py` 已经走过
`ParallelEngine -> StdSolver -> run_assemble_mat`：2 个 MPI rank、13 个
未知量空间、115 个真实自由度和 13×13 块矩阵均成功装配，并通过微型
SuperLU 因子分解/求解布局检查。若不选择 mixed
接口，旧网格和没有磁面度量的 3-D 算例不会被静默改变。

### TTMP 与电子混合项

`toric_ttmp_weak_form.py` 按 `t4_operev.F` 生成 TTMP 和混合电子项的
通道系数。输入是已经完成局部基底/平衡几何处理的
`corote(:,3,iv,id)` 切片；输出按 `(函数, eta, psi)` 三个通道拆成
`E, G_eta_x/y/z, G_psi_x/y/z` 七个能量块；其中 `G_eta` 是 `mE` 的
三维等价量 `-i dE/deta`，不是未乘相位因子的普通方向导数。
`Toric3DPhysicalMatrixMassIntegrator` 将每个后映射物理 3×3 矩阵装配到
E/E、E/G、G/E 或 G/G 的对应 MFEM 块。这样 Fourier `m` 通道由
`G_eta=-i dE/deta` 表示，
不会把一个固定 Fourier `m` 当成整个三维场的波数。

```python
domain.set_toric_flr_operator(
    discretization="mixed",
    ...,  # ctj/Q/grad_eta/grad_psi/rho/lambda_i 等已有数据
    ttmp_blocks=toric_ttmp_blocks(corote_3, clbe, trjac, Q=Q),
    mixed_electron_blocks=toric_mixed_electron_blocks(
        corote_3, cxie, akparn, akparm, trjac, Q=Q
    ),
)
```

独立 Fortran 对照已经验证原始块与这些后映射块的一致性；2-rank Petra-M
engine smoke 也实际装配了包含这两类项的 13-block 系统。这个门控不替代
真实非均匀平衡、PML 和功率审计验收。

## 4. TORIC-SSFW

严格实数-k 路径使用 `t4_dieltn` 对应的热 `R,L,S,D` 计算

    Nperp^2 =
      - (Nparallel^2-R)(Nparallel^2-L)/(Nparallel^2-S)
      = (D^2-(Nparallel^2-S)^2)/(Nparallel^2-S).

然后按 TORIC `t4_direl_hot` 将 `Re(N_perp²)` 送入独立转写的
`hdielt/zetbes` 响应，再按同一 B、`kperp` 基底旋转到 3-D 物理分量。
这部分是局域 3×3 矩阵；TTMP 和电子混合微分项不塞进这个矩阵，而由
13-block FLR 混合弱式单独装配。

外部参数网格中 FW 根最大相对误差为 `6.238e-8`，`S/D/P` 最大相对误差为
`2.741e-6`。严格标记要求实数 `N_parallel`、碰撞无关、`n_harmonics=41`；
复数波数使用显式 analytic continuation，元数据不会把它误称为严格 TORIC。

复 `N_parallel` 必须指定因果延拓分支：实轴负 k 要用 `-Z(-zeta)`。
纯虚 k 不能自动选支；部分复点的延拓会在双精度中溢出，现明确报错。
NHDS 本轮真实波数对照不验证任意复波数、更不验证所有入射/反射边界问题。

平方根不能在每个调用处直接写 `sqrt`。本移植固定相位约定

    exp(i k x - i omega t),

并定义 `outgoing_sqrt(N^2)` 为 `Im(k)>=0` 的衰减支；若根为实数则再
要求 `Re(k)>=0`。同一个 `k^2` 的入射/反射对固定为

    k_inc = k_forward,    k_ref = -k_forward.

若 `k^2=-4+0.2i`，示例根为
`k_forward≈0.049984+2.000624i`、
`k_ref≈-0.049984-2.000624i`，并且两者平方相同。这个规则也用于
SSFW 的 `N_perp^2`；诊断中同时输出 `kperp_forward/backward`。

## 5. 数值检查边界

实现时应按以下顺序验收：

1. 固定均匀 B、n、T、k_parallel，检查 Q.T Kphys Q = Kloc；
2. 检查 jobflr=0 的 FW 根等于
   -(Npar^2-R)(Npar^2-L)/(Npar^2-S)；
3. 检查完整三次 FLR 根代回 TORIC 多项式的残差；
4. 用串行 MFEM 一个四面体做实部/虚部矩阵组装，并与 NumPy
   点值缩放结果比较；
5. 在均匀介质中改变 kpe_vec、旋转 B，检查物理结果只发生正确的
   相似旋转；
6. 对复数 `N_parallel,N_perp` 检查实数极限；当前 benchmark 中相对差为
   `3.73e-6`（来自旧 Numba `zfunc` 的实数有理逼近）；
7. 检查 `k_forward^2-k^2` 和 `k_forward+k_backward`；
8. 用内部 H1 行检查 H(curl) 常场导数残差，做线性制造场网格收敛，
   并用零边界通量的二次制造场检查完整弱式；当前后者相对残差约为
   `1e-16`；
9. 最后才在 3-D 天线和 PML 算例中比较功率审计。

## 6. 明确限制

* SSFW 是本移植中的命名，不是 TORIC 原始变量名。
* 局域 FLR 根和完整 FLR 微分算子是两件事；前者不能证明后者已经
  组装。
* 复数全谐波核需要 `scipy.special.ive`；实数 Numba 快速核不受影响。
* 串行混合系统已包含体 H(curl) 形函数的物理边界通量；并行 true-DOF
  的装配路径已经用本地 WSL 的 1/2-rank PyMFEM 运行时验证。为避免未验证
  路径影响旧算例，分布式默认仍关闭边界通量；正式集群运行时应显式设置
  `include_boundary_flux=True` 并重复该 smoke test。
* 3-D 柱坐标/笛卡尔坐标的实际分量顺序必须由网格与平衡数据约定统一；
  本模块不会从一个 B 向量自动推断完整磁面度量。
* PML 的复坐标伸缩现在会作用到微分算子中的坐标切向量
  `dx/deta`、`dx/dpsi` 两个导数通道；但仍需要在目标集群上用真实 PML
  网格做数值回归，尤其
  检查 PML 子域的边界通量和功率审计。

## 7. 最小输入字段

两个 domain 复用现有 LocalKPlasma 的 vtable 字段：

* bext：3 个磁场分量，单位 T；
* dens_e、dens_i：电子/离子密度，单位 m^-3；
* temperature_e、temperatures_i、temperatures_c：eV；
* mass：离子质量，单位 Da；charge_q：离子电荷数；
* kpa_kpe：k_parallel、k_perp，单位 m^-1；
* kpe_vec：k_perp 的物理方向向量。

对于空间变化的输入，可以把这些字段写成 Petra-M 的表达式；它们会在
每个 MFEM 积分点被采样。bext、kpe_vec 和所有密度/温度的实际物理
分量顺序必须和当前 3-D 网格的坐标约定一致。

## 8. PML 混合导数审计

对对角线性伸缩 `S(x)`，混合导数方向和散度使用

    a_tilde = S^{-T} a,
    div(a_tilde) = sum_i d_i(a_i/s_i)
                 = sum_i [(d_i a_i)/s_i - a_i (d_i s_i)/s_i^2].

`pml_transform_direction` 和 `pml_transform_divergence` 实现这两个变换。
空间变化方向必须提供方向 Jacobian，或已经变换的
`pml_div_grad_eta`/`pml_div_grad_psi`；缺少这些数据时混合装配会拒绝继续，
不会默认为零散度。

混合装配将 `ir`（四面体体积分规则）和 `boundary_ir`（三角形面积分规则）
分开。PML 专项 smoke 使用 16 阶规则，方向误差为 `2.8e-17`，散度误差为
`5.6e-17`，完整边界弱式残差低于 `1.4e-13`；去掉边界通量的控制残差为
`0.745`/`0.182`。这证明 PML 导数弱式和边界项的数值一致性，但不替代真实
PML 平衡的完整 TTMP/FLR 系数变换及功率审计。
