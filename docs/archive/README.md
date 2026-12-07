# 历史记录

[备份范围](backup.md) · [阶段台账](ledger.md) · [原始文件校验清单](inventory.sha256)

本目录保留首次迁移快照的说明和记录。台账中的工作盘路径、历史阶段文件名和校验清单对应当时的目录结构，可在恢复出的工作区中查阅。[封存版运行说明](manual.md) · [封存版验收](acceptance.json)

获取后续更新的台账、实验索引和原驱动，请见[研究方法补件](https://github.com/Megawave-Fusion/petram-toric-2p5d-benchmarks/releases/tag/v2026.12.07-review)。[工作区恢复命令](../run.md#恢复开发工作区的封存版本)

## 正式求解驱动

[研究方法补件](https://github.com/Megawave-Fusion/petram-toric-2p5d-benchmarks/releases/tag/v2026.12.07-review)中 `petram-methods.zip` 的 `historical_verified` 子目录保存两个 HD 算例的原驱动，可按 SHA-256 对照当时的求解记录。

## 开发快照中的原文件

按[恢复命令](../run.md#恢复开发工作区的封存版本)取回快照。打开其中的 `关键备份补充_20261205/PetraM_源码_算例_基准证据.zip`，可按下列路径查阅物理实现说明引用的原件。

**`project/benchmarks/hd28_hd07_independent_2p5d`**

`audit_test1_refined_vacuum_deposition.py`、`batched_real_hot_provider.py`、`build_test1_native_domain.py`、`check_test1_finest_species.py`、`compare_test1_dyadic_species.py`、`drive_targeted_whole_hot_disk.py`、`drive_test1_factored_axis_validation.py`、`factorized_full_hot_provider.py`、`field_aligned_c0_trial.py`、`input_only_toric_equivalent_antenna_source.py`、`observe_test1_refined_vacuum_species.py`、`replay_test1_gauss_point_species.py`、`solve_test1_native_exterior_once.py`、`test1_constitutive_inputs.py`、`test1_factored_axis_tangent.py`、`test1_ibw_eld_response.py`、`test1_physical_curl_blocks.py`、`test1_plasma_weak_operator.py`、`test1_species_observer.py`

**`project/reports/三算例交付_20261204`**

`source_inventory.py`、`源码逐文件差异.md`、`聚变波加热代码发展计划.md`、`运行包逐行差异.diff`
