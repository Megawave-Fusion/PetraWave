# PetraWave

PetraWave 是基于 Petra-M 的磁约束等离子体射频波加热代码。首个正式版本 **[v1.0](https://github.com/Megawave-Fusion/PetraWave/releases/tag/v1.0)** 收录热等离子体 2.5D 实现和三个独立端到端算例。在相同天线电流下与 TORIC 比较，点算例名可查看复电场、功率沉积与差值图。

| 算例 | 驱动条件 | 复电场误差 | 总功率密度图误差 |
|---|---|---:|---:|
| [HD28-N8](benchmarks/HD28_N8) | 28 MHz，1 A | 0.0791% | 0.1561% |
| [HD07-N12](benchmarks/HD07_N12) | 7 MHz，1 A | 0.6237% | 0.6965% |
| [AUG TEST1](benchmarks/TEST1) | 30.5 MHz，1 kA | 0.6816% | 0.2052% |

表中为相对于 TORIC 的空间 L² 误差。[比较方法与适用范围](benchmarks/README.md)

[阅读论文 PDF](docs/paper/report.pdf)　·　[独立运行 Petra-M](docs/run.md)　·　[查看热模块源码](src/README.md)　·　[复算误差](tools/README.md)　·　[版本记录](docs/versions.md)
