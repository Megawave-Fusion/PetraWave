# HD28-N8

解析 H/D 平衡，28 MHz，环向模数 8，规定天线电流 1 A。Petra-M 用 223 个径向环，TORIC 采用 5632 参考，两侧均保留 127 个极向模。

| 复电场相对 L² | 物理径向导数相对 L² | 总功率密度相对 L² |
|---:|---:|---:|
| 0.0791% | 0.3724% | 0.1561% |

## 复电场

![HD28-N8 的两代码电场与差值](figures/field.png)

## 分机制功率沉积

![HD28-N8 的两代码功率沉积与差值](figures/power.png)

HD 各机制记录有符号弱功。按通道积分后，功率单位为 W/A²。

[物理输入](../../src/solver/cases/HD28_N8) · [共网格数据](data) · [场误差](checks/field.json) · [功率验收](checks/power.json) · [复算方法](../../tools/README.md)
