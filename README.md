# Petra-M 2.5D 热等离子体三算例

HD28-N8、HD07-N12 与 AUG TEST1 均已在无网络、无 TORIC 安装的隔离环境中重算复电场和空间功率沉积。使用固定天线电流，保留绝对幅值和相位。下表以学术报告中的原 Petra-M 解为参考。

| 算例 | 天线电流 | 端口有功 | 复场系数相对误差 | 空间功率通道相对误差最大值 |
|---|---:|---:|---:|---:|
| HD28-N8 | 1 A | 0.2401763292 W | 2.57×10⁻¹⁰ | 1.84×10⁻¹⁰ |
| HD07-N12 | 1 A | 0.6000866087 W | 2.00×10⁻⁹ | 1.95×10⁻⁸ |
| AUG TEST1 | 1 kA | 138.435013 kW | 1.13×10⁻¹⁵ | 1.20×10⁻¹⁴ |

[学术报告 PDF](Benchmark_report_zh.pdf) · [源码与方程对照 HTML（下载后打开）](reports/hot-module.html) · [复算场图与功率图](preview) · [验收数据](acceptance.json)

## 组织归档与恢复

本仓库存放 HD28-N8、HD07-N12 和 AUG TEST1 三算例。可直接浏览[两棵开发源码树](source)、[学术报告](Benchmark_report_zh.pdf)和[备份范围说明](workspace-docs/备份与恢复说明.md)。

2026 年 12 月 7 日迁移的本地备份共 596 个文件，分两个 Release 保存。仅复跑三个算例请使用 [v2026.12.04](https://github.com/Megawave-Fusion/petram-toric-2p5d-benchmarks/releases/tag/v2026.12.04)。要恢复整份工作目录，还需下载 [v2026.12.07](https://github.com/Megawave-Fusion/petram-toric-2p5d-benchmarks/releases/tag/v2026.12.07)，其中含开发源码、TORIC 对照资料、验收输出、重建检查、台账和备份清单。TORIC 资料保留原授权，供有权访问的组织成员内部使用。

在已登录组织账号的 GitHub CLI 环境执行以下命令。下载和解包合计建议预留 60 GiB，恢复过程使用 Python 3.11 或更新版本的标准库。

```bash
gh release download v2026.12.04 -R Megawave-Fusion/petram-toric-2p5d-benchmarks -D assets
gh release download v2026.12.07 -R Megawave-Fusion/petram-toric-2p5d-benchmarks -D assets
python assets/restore_workspace.py assets PetraM2.5d
```

恢复脚本在新目录中逐项核验各分卷和原始文件的 SHA-256。恢复期间目录中会出现 .restore-in-progress 标记，成功后脚本会移除它。若恢复中断，可在新的空路径重新执行同一命令。原始[文件校验清单](workspace-docs/全目录.sha256)列出 595 个文件，清单自身也单独校验。仅在清单中登记路径的历史盘外数据仍须从原介质恢复。

## 获取完整运行环境

仓库收录可浏览的代码、物理输入和验证数据。完整复现包另含离线依赖和原生有限元矩阵，压缩后约 19.24 GiB，解压后约 20.5 GiB。首次运行请从 [v2026.12.04 Release](https://github.com/Megawave-Fusion/petram-toric-2p5d-benchmarks/releases/tag/v2026.12.04) 获取全部分卷、清单和恢复脚本。使用已获此私有仓库访问权的 GitHub 账号，可执行：

```bash
gh release download v2026.12.04 --repo Megawave-Fusion/petram-toric-2p5d-benchmarks --dir assets
python3 assets/restore_bundle.py assets
```

脚本核对每卷和整包 SHA-256 后生成原始 ZIP。将其解压，在 Linux x86_64 或 Windows WSL2、Python 3.12 下按[离线运行说明](README_zh.md)依次安装、求解与验证。使用者无需另找 AUG 平衡或剖面。TEST1 已从物理输入全量重装配。两个 HD 算例完成了整盘矩阵复算，并从物理输入重建了代表环带、轴核和真空／天线边界。

