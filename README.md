# Dual-rate constitutive and full-field surrogates for implicit multiscale simulation of hierarchical composites

Original source code accompanying the manuscript. The online framework combines the high-frequency constitutive surrogate (HCS) with the shared low-frequency full-field surrogate (S-LFS). T-LFS is the task-separated offline comparator, not a third online model.

| Directory | Contents and points of entry |
|---|---|
| [HCS](HCS/) | Constitutive network and physics-informed loss in `legacy_pinn.py`; grouped-split training in `train_grouped_split.py`. |
| [S-LFS](S-LFS/) | Shared architecture in `model/clean_sharedtrunk_norouting_model.py`; interleaved training in `training/02_train_interleaved_baseline.py`; ONNX inference in `onnx/runtime/run_onnx_rve_numpy.py` (Shared option); output assembly in `onnx/assembler/physics_assembler_numpy.py`. The `shared_support/` directory contains data, geometry and training utilities also used across field-model workflows. |
| [T-LFS](T-LFS/) | Displacement/strain, stress and state-variable branches, plus the frozen inference and assembly sources for this comparator. |
| [Abaqus_UMAT](Abaqus_UMAT/) | Abaqus material subroutine and calibrated constitutive server. The directly predicted stress and the solver-updated stress are distinct quantities. |
| [Evaluation](Evaluation/) | Formal validation, held-out test and external-domain evaluation entry points in `formal/`, with their associated adapters, metrics and comparison scripts. |

[SOURCE_INDEX.csv](SOURCE_INDEX.csv) maps every source file to its recorded original location, provenance record, byte count and SHA-256. Directories have been regrouped for reading; source bytes, original filenames, imports and historical paths are unchanged. This is a source archive, not a standalone runtime. It does not contain figures, figure Source Data, datasets, model weights or mobile application code.
