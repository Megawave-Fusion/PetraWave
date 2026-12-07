"""Uniform-plasma integration test for the isolated TORIC/Petra-M port.

This is intentionally a small regression model, not a physical antenna
case.  It uses constant B, density, temperature and local n_parallel on a
rectangular R-Z mesh, then checks:

1. cold-plasma and exact collisionless-Maxwellian local tensors are finite;
2. the pointwise TORIC evaluator is spatially uniform;
3. the local hot tensor can be sampled through an MFEM matrix coefficient;
4. the reduced ion-FLR operator assembles on the ND space; and
5. hot local response plus FLR response assemble into one finite sparse form.

The FLR operator uses an explicit post-geometry ``ctj`` proxy for this
uniform test.  It exercises the Petra-M assembly contract while leaving the
nonuniform mirror metric adapter as a separate production input.
"""

from __future__ import annotations

import json
from math import pi
import importlib.util

import numpy as np

import petram.mfem_config as mfem_config

if importlib.util.find_spec("mpi4py") is not None:
    mfem_config.use_parallel = True
    import mfem.par as mfem
else:
    # The regression is also useful on a serial MFEM-only workstation.  The
    # production Petra-M/HPC path still selects mfem.par when mpi4py exists.
    mfem_config.use_parallel = False
    import mfem.ser as mfem

from petram.phys.common.rf_dispersion_coldplasma_numba import (
    epsilonr_pl_cold_std,
)
from petram.phys.common.toric_dieltn import ToricDieltnPointwiseEvaluator
from petram.phys.common.toric_dieltn_mfem import ToricDieltnMatrixCoefficient
from petram.phys.common.toric_copflr_weak_form import (
    make_toric_copflr_weak_form,
)
from petram.phys.em2da.em2da_lkplasma import EM2Da_LocalKPlasma


def matrix_constant(value: np.ndarray):
    dense = mfem.DenseMatrix(value.shape[0], value.shape[1])
    dense.GetDataArray()[:, :] = np.asarray(value, dtype=float)
    return mfem.MatrixConstantCoefficient(dense)


def assemble_mass(fes, matrix):
    form = mfem.BilinearForm(fes)
    form.AddDomainIntegrator(mfem.VectorFEMassIntegrator(matrix_constant(matrix)))
    form.Assemble()
    # Keep the form alive together with its sparse matrix.  MFEM's Python
    # binding returns a view here rather than an owning copy.
    return form, form.SpMat()


def main() -> None:
    omega = 2.0 * pi * 27.0e6
    B = np.array([0.0, 0.0, 0.5])
    ion_mass = 3.343583719e-27
    evaluator = ToricDieltnPointwiseEvaluator(
        omega=omega,
        B=B,
        n_parallel=2.0 + 0.15j,
        electron_temperature_ev=100.0,
        electron_density_m3=1.0e19,
        ion_temperatures_ev=[100.0],
        ion_densities_m3=[1.0e19],
        ion_masses_kg=[ion_mass],
        ion_charges_e=[1],
    )
    coefficients, response = evaluator(np.array([0.25, 0.25]))
    _, response_other = evaluator(np.array([0.75, 0.75]))

    cold = epsilonr_pl_cold_std(
        omega,
        B,
        np.array([1.0e19]),
        np.array([ion_mass]),
        np.array([1], dtype=np.int32),
        100.0,
        1.0e19,
        0,
    )
    # For B parallel to Z, the local and cylindrical axes coincide.  The
    # EM2Da ND field uses the R-Z subblock (indices 0 and 2).
    hot_rz = np.real(response.K_physical[np.ix_([0, 2], [0, 2])])
    cold_rz = np.real(cold[np.ix_([0, 2], [0, 2])])

    mesh = mfem.Mesh.MakeCartesian2D(
        4, 2, mfem.Element.QUADRILATERAL, True, 1.0, 1.0
    )
    nd_fes = mfem.FiniteElementSpace(mesh, mfem.ND_FECollection(1, 2))
    local_k_model = EM2Da_LocalKPlasma()

    cold_form, cold_matrix = assemble_mass(nd_fes, cold_rz)
    hot_form, hot_matrix = assemble_mass(nd_fes, hot_rz)

    # A constant reduced m=0 post-geometry operator.  The nonzero d/dpsi
    # entry makes the test sensitive to the FLR derivative contraction.
    ctj_plus = np.zeros((3, 3), dtype=np.complex128)
    ctj_minus = np.zeros((3, 3), dtype=np.complex128)
    ctj_plus[0, 0] = 1.0
    ctj_plus[0, 2] = 0.25
    ctj_plus[1, 0] = 0.35
    ctj_plus[1, 2] = 0.1
    ctj_minus[2, 0] = 0.5
    ctj_minus[2, 2] = -0.15
    ctj_minus[1, 0] = -0.2
    local_k_model.set_toric_flr_data(
        ctj_plus,
        ctj_minus,
        np.eye(3, dtype=np.complex128),
        np.array([1.0, 0.0]),
        coefficients.flr.rho,
        coefficients.flr.lambda_i,
    )
    flr_form = mfem.BilinearForm(nd_fes)
    # Use the model-level opt-in registration path.
    local_k_model.add_toric_flr_bf_contribution(flr_form, real=True, kfes=0)
    flr_form.Assemble()
    flr_matrix = flr_form.SpMat()

    h1_fes = mfem.FiniteElementSpace(mesh, mfem.H1_FECollection(1, 2))
    h1_form = mfem.BilinearForm(h1_fes)
    local_k_model.add_toric_flr_bf_contribution(h1_form, real=True, kfes=1)
    h1_form.Assemble()
    h1_matrix = h1_form.SpMat()

    mixed_nd_h1 = mfem.MixedBilinearForm(nd_fes, h1_fes)
    local_k_model.add_toric_flr_mix_contribution(
        mixed_nd_h1, 0, 1, real=True
    )
    mixed_nd_h1.Assemble()
    mixed_nd_h1.Finalize()
    mixed_nd_h1_matrix = mixed_nd_h1.SpMat()

    mixed_h1_nd = mfem.MixedBilinearForm(h1_fes, nd_fes)
    local_k_model.add_toric_flr_mix_contribution(
        mixed_h1_nd, 1, 0, real=True
    )
    mixed_h1_nd.Assemble()
    mixed_h1_nd.Finalize()
    mixed_h1_nd_matrix = mixed_h1_nd.SpMat()

    native_cop = make_toric_copflr_weak_form(
        np.array([1.0, 0.0, 0.25], dtype=np.complex128),
        np.array([0.5, 0.0, -0.15], dtype=np.complex128),
        coefficients.flr.lambda_i,
        coefficients.flr.rho,
        trjac=1.0,
        m_test=0.0,
        m_trial=0.0,
    )
    native_cop_matrix = native_cop.element_matrix(
        np.array([[1.0, 0.5]], dtype=np.complex128),
        np.array([[0.2, -0.1]], dtype=np.complex128),
        np.array([[0.8, -0.3]], dtype=np.complex128),
        np.array([[0.1, 0.4]], dtype=np.complex128),
        np.array([1.0]),
    )

    # Assemble the local hot mass plus FLR operator.  The real/imag mode is
    # selected explicitly before MFEM takes ownership of the integrator.
    combined = mfem.BilinearForm(nd_fes)
    combined.AddDomainIntegrator(
        mfem.VectorFEMassIntegrator(matrix_constant(hot_rz))
    )
    local_k_model.add_toric_flr_bf_contribution(combined, real=True, kfes=0)
    combined.Assemble()
    combined_matrix = combined.SpMat()

    # Exercise the model-level matrix coefficient contract on the same mesh.
    matrix_coeff = ToricDieltnMatrixCoefficient(evaluator, scale=1.0 + 0.0j)
    trans = mesh.GetElementTransformation(0)
    ip = mfem.IntegrationPoint()
    ip.Set2(0.25, 0.25)
    point_matrix = mfem.DenseMatrix()
    matrix_coeff.Eval(point_matrix, trans, ip)
    point_array = np.asarray(point_matrix.GetDataArray()).reshape(3, 3)

    result = {
        "model": "uniform_collisionless_maxwellian_mirror_proxy",
        "mesh_elements": int(mesh.GetNE()),
        "cold_tensor_finite": bool(np.isfinite(cold).all()),
        "hot_tensor_finite": bool(np.isfinite(response.K_physical).all()),
        "uniform_response_error": float(
            np.linalg.norm(response.K_physical - response_other.K_physical)
        ),
        "hot_minus_cold_rz_norm": float(np.linalg.norm(hot_rz - cold_rz)),
        "mfem_point_tensor_finite": bool(np.isfinite(point_array).all()),
        "cold_matrix_finite": bool(np.isfinite(cold_matrix.MaxNorm())),
        "hot_matrix_finite": bool(np.isfinite(hot_matrix.MaxNorm())),
        "flr_matrix_finite": bool(np.isfinite(flr_matrix.MaxNorm())),
        "h1_flr_matrix_finite": bool(np.isfinite(h1_matrix.MaxNorm())),
        "mixed_nd_h1_finite": bool(np.isfinite(mixed_nd_h1_matrix.MaxNorm())),
        "mixed_h1_nd_finite": bool(np.isfinite(mixed_h1_nd_matrix.MaxNorm())),
        "native_copflr_finite": bool(np.isfinite(native_cop_matrix).all()),
        "combined_matrix_finite": bool(np.isfinite(combined_matrix.MaxNorm())),
        "cold_matrix_nnz": int(cold_matrix.NumNonZeroElems()),
        "hot_matrix_nnz": int(hot_matrix.NumNonZeroElems()),
        "flr_matrix_nnz": int(flr_matrix.NumNonZeroElems()),
        "h1_flr_matrix_nnz": int(h1_matrix.NumNonZeroElems()),
        "mixed_nd_h1_nnz": int(mixed_nd_h1_matrix.NumNonZeroElems()),
        "mixed_h1_nd_nnz": int(mixed_h1_nd_matrix.NumNonZeroElems()),
        "combined_matrix_nnz": int(combined_matrix.NumNonZeroElems()),
        "cold_matrix_norm": float(cold_matrix.MaxNorm()),
        "hot_matrix_norm": float(hot_matrix.MaxNorm()),
        "flr_matrix_norm": float(flr_matrix.MaxNorm()),
        "native_copflr_norm": float(np.linalg.norm(native_cop_matrix)),
        "combined_matrix_norm": float(combined_matrix.MaxNorm()),
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
