# TORIC hot-plasma port status

This copy is the isolated development tree for the Petra-M 2D TORIC hot
plasma port.  The original Petra-M tree is not modified by this work.

## Current increment

- `petram/phys/common/toric_hot.py`
  - field-aligned local basis;
  - Stix tensor construction;
  - local-to-cylindrical tensor rotation;
  - response data structures.
- `petram/phys/common/toric_flr.py`
  - `t4_direl_flr` zero-Larmor and approximate-FLR root paths;
  - raw complete-FLR cubic roots with pointwise branch matching;
  - complex `N_perp^2` preservation;
  - conversion from `N_perp^2` to `k_perp`.
- `petram/phys/common/toric_hot_backend.py`
  - a lazy adapter to Petra-M's existing Maxwellian hot tensor;
  - a separate exact collisionless-Maxwellian `t4_dieltn` response entry
    point, including complex `n_parallel` through the analytic plasma
    dispersion function;
  - the existing full local tensor remains deliberately marked as a
    compatibility backend, not the final all-harmonic `t4_dieltn` tensor.
- `petram/phys/common/toric_dieltn.py`
  - translates the collisionless Maxwellian subset of `t4_dieltn` into
    `R,L,S,D,P` plus `rho`, `lambda_i`, `lambda_e`, and `xi_e`;
  - rotates the local Stix tensor into the physical cylindrical basis;
  - provides a pointwise evaluator whose inputs may be constants or spatial
    callables.
- `petram/phys/common/toric_dieltn_mfem.py`
  - exposes that pointwise tensor as a real/imaginary MFEM 3x3 matrix
    coefficient;
  - provides a direct quadrature-point R-Z hot mass integrator for spatially
    varying analytic/interpolated profiles;
  - accepts an explicit Petra-M normalization scale, but is not registered in
    the old local-k assembly automatically.
- `petram/phys/common/toric_flr_weak_form.py`
  - translates the TORIC `ctjflr` construction into the first-order form
    `T_+^H alpha_+ T_+ + T_-^H alpha_- T_-`;
  - provides a reference element and global assembly path independent of
    MFEM.  Its input is the post-`copflr` local-field map, not raw TORIC
    `ctjflr`.
- `petram/phys/common/toric_rotdiv.py`
  - ports the raw `t4_rotdiv` channel formulas;
  - ports the eight `t4_operev` `copflr` assignments with distinct test and
    trial Fourier mode numbers.
- `petram/phys/common/toric_copflr_weak_form.py`
  - assembles the native TORIC 2-polarization function/`dpsi` block without
  converting it into a dielectric tensor;
  - preserves the `A, B, -B, A` circular-block sign pattern from
    `t4_operev`.
- `petram/phys/common/toric_ttmp_weak_form.py`
  - transcribes the TORIC TTMP and mixed-electron `t4_operev` blocks;
  - expands the function/eta/psi channels into the Petra-M
    `E/G_eta/G_psi` production block map and applies the explicit physical
    basis rotation;
  - defines `G_eta=-i*(dx/deta.grad)E` and
    `G_psi=(dx/dpsi.grad)E`, matching TORIC's `exp(+i*m*eta)` convention;
    the legacy `grad_eta/grad_psi` argument names are coordinate tangents,
    not reciprocal coordinate gradients.
- `petram/phys/common/toric_flr_3d_mixed.py`
  - `Toric3DPhysicalMatrixMassIntegrator` assembles those post-mapped 3-by-3
    coefficients for every E/G test-trial orientation;
  - `Toric3DFLRMixedAssembler` and the EM3D engine hooks accept
    `ttmp_blocks` and `mixed_electron_blocks` without replacing them by a
    fixed Fourier `m`.
- `petram/phys/common/toric_mirror_geometry.py`
  - provides an explicit mirror metric point that combines the full
    `ToricRotDivMetric`, R-Z field-aligned basis, and native `copflr` block;
  - validates the boundary between raw `(2,3)` `ctjflr` and postmapped `(3,3)`
    MFEM operators.  It intentionally does not infer TORIC metric derivatives
    from a local B vector alone.
- `petram/phys/common/toric_flr_coefficients.py`
  - computes the SI form of TORIC's local `rho` coefficient;
  - supplies a clearly labelled cold first-harmonic proxy for `lambda_i`;
  - implements the TORIC `czihrm`/`clbe`/`cxie` algebra for real
    `n_parallel` and the analytic complex-argument continuation for complex
    near-field roots.
- `EM2Da_LocalKPlasma.toric_flr_element_matrix`
  - exposes the FLR element block to a future MFEM element integrator;
  - does not enable FLR in existing cases automatically.
- `EM2Da_LocalKPlasma.make_toric_flr_integrators`
  - provides the four explicit ND/`h1_phi` and mixed FLR integrators;
  - requires post-geometry `(3,3)` operators, so raw TORIC `(plus/minus,
    function/m/dpsi)` `ctjflr` cannot be passed accidentally.
- `EM2Da_LocalKPlasma.make_toric_dieltn_matrix_coefficient`
  - provides the explicit model-level factory for the local TORIC matrix
    coefficient;
  - leaves normalization and registration with the caller.
- `EM2Da_LocalKPlasma.set_toric_flr_data` plus
  `add_toric_flr_bf_contribution`/`add_toric_flr_mix_contribution`
  - provides the explicit production registration path for all four FLR
    blocks;
  - remains opt-in and requires the post-geometry `ctj` data contract.
- `petram/phys/common/toric_flr_mfem.py`
  - provides the actual MFEM `PyBilinearFormIntegrator`;
  - supports the separate EM2Da `nd` and `h1_phi` spaces and their two mixed
    orientations;
  - evaluates `ctj±`, `Q`, `grad_psi`, `rho`, and `lambda_i` pointwise;
  - has been assembled successfully with Petra-M's WSL parallel MFEM build.
- the vendor RF common modules are copied into this isolated tree so that the
  existing local-k domain has a reproducible source dependency.
- the isolated `pyproject.toml` exposes the optional `toric-hot` dependency
  group (`numpy`, `numba`, `scipy`).
- `tools/run_uniform_plasma_test.py`
  - assembles a constant-B, constant-density/temperature R-Z model through
    cold, local-hot, FLR, and hot-plus-FLR paths;
  - verifies spatial uniformity and finite MFEM sparse matrices.
- `tools/run_analytic_mirror_test.py`
  - tests a divergence-free analytic mirror field with Gaussian density and
    temperature profiles;
  - verifies nonuniform local hot response and spatial hot/FLR/combined MFEM
    matrices.

## Planned assembly layers

1. Add pointwise comparisons against TORIC output for the new collisionless
   `t4_dieltn` coefficients.  The exact local subset is now available both as
   a Python evaluator and an MFEM matrix coefficient; the full all-harmonic
   complex local tensor still uses Petra-M's compatibility backend.
2. The existing `EM2Da_LocalKPlasma` R-Z finite-element mass terms already
   provide the compatibility local-hot path; the new hook keeps the TORIC
   FLR term separate from that mass matrix.
3. The explicit production registration path is now present, including the
   TTMP/mixed-electron E/G channel blocks.  A real mirror equilibrium provider
   must supply the metric derivatives and post-geometry field map; the code
   intentionally does not invent them from B alone.
4. Validate complex roots, antenna near fields, and mirror end boundaries
   with a user equilibrium file.  The constant-equilibrium regression is
   already implemented in `tools/run_uniform_plasma_test.py`.

The MFEM smoke test currently verifies all four matrix orientations on a
one-element R-Z mesh: ND-ND, H1-H1, ND-to-H1, and H1-to-ND.  It is a runtime
integration test, not yet a full physical mirror case; the FLR option remains
off unless a caller explicitly adds `ToricFLRIntegrator`.

The local root `k_perp` is not substituted for the Petra-M radial derivative;
it remains a branch/diagnostic quantity until the explicit FLR operator is
assembled.
