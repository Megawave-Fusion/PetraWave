# TORIC/Petra-M runtime environment

The isolated development copy uses two runtimes because MFEM's upstream
Python build does not currently support Windows.

## Windows: NumPy/Numba development runtime

The copy contains a virtual environment at:

```text
D:\我的文档\Documents\白\petram_3d_github\PetraM_RF_TORIC_HOT\.venv
```

It contains NumPy, SciPy, Numba, llvmlite, and the build helpers.  It is
suitable for the pure-Python tests, complex plasma-dispersion evaluation, and
the copied RF Numba kernels.

## WSL: MFEM runtime smoke test

The existing WSL environment
`/home/baiyukun/venvs/petram-mfem-par` contains the working parallel MFEM
package and is used read-only.  From WSL, run:

```bash
cd /mnt/d/我的文档/Documents/白/petram_3d_github/PetraM_RF_TORIC_HOT
source /home/baiyukun/venvs/petram-mfem-par/bin/activate
export PYTHONPATH=/mnt/d/我的文档/Documents/白/petram_3d_github/Petra-M/python:$PWD/python
python tools/run_toric_runtime_smoke.py
```

The script checks four layers: the copied Maxwellian hot tensor, the local
TORIC-compatible response wrapper, the actual Petra-M `build_coefficients`
path, and one MFEM point evaluation of its Numba matrix coefficient.  It sets
`petram.mfem_config.use_parallel = True` locally; it does not modify the
Petra-M source configuration or any existing case.

The serial MFEM module is not required for this smoke test.  The next FLR
integration test will use the same parallel runtime.

## Uniform plasma regression model

The isolated tree also contains a constant-equilibrium integration test.  It
assembles cold plasma, the collisionless Maxwellian `t4_dieltn` tensor, the
native FLR blocks, and the combined hot-plus-FLR form on a rectangular R-Z
mesh:

```bash
python tools/run_uniform_plasma_test.py
```

Run it from the same WSL environment and `PYTHONPATH` shown above.  The test
uses an explicit constant post-geometry `ctj` only to exercise the Petra-M
FLR assembly contract.  A real mirror case must replace it with metric-derived
data from `MirrorToricFLRPoint`.

For a nonuniform analytic check, run:

```bash
python tools/run_analytic_mirror_test.py
```

This uses a divergence-free analytic mirror field, Gaussian density, a
positive temperature profile, and spatially varying complex `n_parallel`.
