# AUG TEST1

采用 ASDEX Upgrade 19314 的平衡和剖面，30.5 MHz，环向模数 12，31 个极向模，规定天线电流 1 kA。

| 复电场相对 L² | 物理法向导数相对 L² | 总功率密度相对 L² |
|---:|---:|---:|
| 0.6816% | 2.1861% | 0.2052% |

## 复电场

![AUG TEST1 的两代码电场与差值](figures/field.png)

## 分粒子功率沉积

![AUG TEST1 的两代码功率沉积与差值](figures/power.png)

分粒子沉积和原方程体积弱功使用不同定义。端口与体积弱功的闭合差为 Petra-M 7.276×10⁻⁶、TORIC 9.315×10⁻⁶。近轴第一壳层仍有网格敏感性。[氘二次谐波径向检查](figures/deuterium.png)

[物理输入](../../src/solver/cases/TEST1) · [共网格数据](data) · [场误差](checks/field.json) · [功率验收](checks/power.json) · [复算方法](../../tools/README.md)
