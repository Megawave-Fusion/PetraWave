# PetraWave

PetraWave 是基于 Petra-M 的磁约束等离子体射频波加热代码。**[v1.1](https://github.com/Megawave-Fusion/PetraWave/releases/tag/v1.1)** 收录四个 2.5D 热等离子体算例。每例从规定的天线电流独立求场，与 TORIC 比较绝对复电场和功率沉积。

| 算例 | 驱动条件 | 复电场误差 | 功率密度图误差（通道） |
|---|---|---:|---:|
| [HD28-N8](benchmarks/HD28_N8) | 28 MHz，1 A | 0.0791% | 0.1561%（总沉积） |
| [HD07-N12](benchmarks/HD07_N12) | 7 MHz，1 A | 0.6237% | 0.6965%（总沉积） |
| [AUG TEST1](benchmarks/TEST1) | 30.5 MHz，1 kA | 0.6816% | 0.2052%（总沉积） |
| [D3-N8](benchmarks/D3_N8) | 45.7 MHz，1 kA | 0.6250% | 0.4128%（氘三次谐波） |

表中为相对于 TORIC 的空间 L² 误差。D3-N8 的正式验收采用 11 个真空模，宽谱试验的边缘复场尚未达到 3% 收敛门槛。[比较方法与适用范围](benchmarks/README.md)

[前三例学术报告](docs/paper/report.pdf)　·　[独立运行](docs/run.md)　·　[热模块源码](src/README.md)　·　[复算误差](tools/README.md)　·　[版本记录](docs/versions.md)
