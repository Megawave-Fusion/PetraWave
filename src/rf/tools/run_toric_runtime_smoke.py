"""Run the TORIC hot-response runtime smoke test.

This test deliberately uses Petra-M's parallel MFEM build when it is
available.  The Windows virtual environment is still useful for NumPy and
Numba, but MFEM's upstream Python build currently does not support Windows.
The script therefore stays independent of a particular installation path:
put Petra-M core and this isolated tree on ``PYTHONPATH`` before running it.
"""

from __future__ import annotations

import json
from math import pi

import numpy as np

import petram.mfem_config as mfem_config

# The existing WSL environment contains the working parallel MFEM package.
# Set this before importing any Petra-M module that selects mfem.ser/mfem.par.
mfem_config.use_parallel = True

import mfem.par as mfem

from petram.phys.em2da.em2da_lkplasma import EM2Da_LocalKPlasma
from petram.phys.common.rf_dispersion_lkplasma_numba import (
    epsilonr_pl_hot_std,
)
from petram.phys.common.rf_dispersion_lkplasma import build_coefficients
from petram.phys.common.toric_hot_backend import (
    MaxwellianHotInput,
    evaluate_compatibility_tensor,
    evaluate_toric_dieltn_backend,
)
from petram.phys.common.toric_dieltn import ToricDieltnPointwiseEvaluator
from petram.phys.common.toric_flr_mfem import ToricFLRIntegrator


def main() -> None:
    omega = 2.0 * pi * 27.0e6
    B = np.array([0.0, 0.0, 0.5])
    terms = np.ones((2, 8), dtype=np.int32)

    K = epsilonr_pl_hot_std(
        omega,
        B,
        np.array([100.0]),
        np.array([1.0e19]),
        np.array([3.343583719e-27]),
        np.array([1], dtype=np.int32),
        100.0,
        1.0e19,
        2.0,
        12.0,
        20,
        terms,
        True,
    )

    hot_input = MaxwellianHotInput(
        omega=omega,
        B=B,
        ion_temperatures_ev=[100.0],
        ion_densities_m3=[1.0e19],
        ion_masses_kg=[3.343583719e-27],
        ion_charges_e=[1],
        electron_temperature_ev=100.0,
        electron_density_m3=1.0e19,
        n_parallel=2.0,
        n_perpendicular=12.0,
    )
    response = evaluate_compatibility_tensor(hot_input)
    exact_coefficients, exact_response = evaluate_toric_dieltn_backend(
        MaxwellianHotInput(
            omega=omega,
            B=B,
            ion_temperatures_ev=hot_input.ion_temperatures_ev,
            ion_densities_m3=hot_input.ion_densities_m3,
            ion_masses_kg=hot_input.ion_masses_kg,
            ion_charges_e=hot_input.ion_charges_e,
            electron_temperature_ev=hot_input.electron_temperature_ev,
            electron_density_m3=hot_input.electron_density_m3,
            n_parallel=2.0 + 0.15j,
            n_perpendicular=12.0,
        )
    )

    coeffs = build_coefficients(
        ["r", "z"],
        omega,
        B,
        100.0,
        1.0e19,
        100.0,
        [1.0e19],
        [100.0],
        [2.0],
        [1],
        [2.0, 12.0],
        [1.0, 0.0, 0.0],
        "explicit",
        "w/o col.",
        1.0,
        {},
        {},
        kpe_alg="std",
        sdim=2,
        mmode=0.0,
        terms=(True, terms, True),
    )

    mesh = mfem.Mesh.MakeCartesian2D(
        1, 1, mfem.Element.QUADRILATERAL, True, 1.0, 1.0
    )
    # Check the explicit EM2Da factory without registering anything in the
    # production assembly path.  The four objects are later exercised below
    # with the same one-element mesh.
    local_k_model = EM2Da_LocalKPlasma()
    factory_integrators = local_k_model.make_toric_flr_integrators(
        np.eye(3, dtype=np.complex128),
        np.zeros((3, 3), dtype=np.complex128),
        np.eye(3, dtype=np.complex128),
        np.array([1.0, 0.0]),
        0.0,
        2.0,
    )
    trans = mesh.GetElementTransformation(0)
    ip = mfem.IntegrationPoint()
    ip.Set2(0.25, 0.25)
    point_matrix = mfem.DenseMatrix(3, 3)
    coeffs[0].mfem_numba_coeff.Eval(point_matrix, trans, ip)
    point_array = np.asarray(point_matrix.GetDataArray()).reshape(3, 3)

    dieltn_evaluator = ToricDieltnPointwiseEvaluator(
        omega=omega,
        B=B,
        n_parallel=2.0 + 0.15j,
        electron_temperature_ev=100.0,
        electron_density_m3=1.0e19,
        ion_temperatures_ev=[100.0],
        ion_densities_m3=[1.0e19],
        ion_masses_kg=[3.343583719e-27],
        ion_charges_e=[1],
    )
    dieltn_coefficient = local_k_model.make_toric_dieltn_matrix_coefficient(
        dieltn_evaluator, scale=1.0 + 0.5j
    )
    dieltn_matrix = mfem.DenseMatrix()
    dieltn_coefficient.Eval(dieltn_matrix, trans, ip)
    dieltn_real_array = np.asarray(dieltn_matrix.GetDataArray()).reshape(3, 3)
    dieltn_coefficient.set_realimag_mode("imag")
    dieltn_coefficient.Eval(dieltn_matrix, trans, ip)
    dieltn_imag_array = np.asarray(dieltn_matrix.GetDataArray()).reshape(3, 3)

    # Exercise the actual PyBilinearFormIntegrator on a scalar H1 field.  The
    # production EM2Da path uses the same class in ND/H1 mixed blocks; this
    # scalar check isolates the MFEM callback and cylindrical measure first.
    fec = mfem.H1_FECollection(1, 2)
    fes = mfem.FiniteElementSpace(mesh, fec)
    flr_form = mfem.BilinearForm(fes)
    ctj = np.zeros((3, 3), dtype=np.complex128)
    ctj[1, 0] = 1.0
    flr_integrator = ToricFLRIntegrator(
        ctj,
        np.zeros((3, 3), dtype=np.complex128),
        np.eye(3, dtype=np.complex128),
        np.array([1.0, 0.0]),
        0.0,
        2.0,
        trial_kind="h1_phi",
        test_kind="h1_phi",
    )
    flr_integrator.set_realimag_mode("real")
    direct_element = mfem.DenseMatrix()
    flr_integrator.AssembleElementMatrix(
        fes.GetFE(0), mesh.GetElementTransformation(0), direct_element
    )
    flr_form.AddDomainIntegrator(flr_integrator)
    flr_form.Assemble()
    flr_matrix = flr_form.SpMat()

    nd_fec = mfem.ND_FECollection(1, 2)
    nd_fes = mfem.FiniteElementSpace(mesh, nd_fec)
    nd_ctj = np.zeros((3, 3), dtype=np.complex128)
    nd_ctj[0, 0] = 1.0
    nd_integrator = ToricFLRIntegrator(
        nd_ctj,
        np.zeros((3, 3), dtype=np.complex128),
        np.eye(3, dtype=np.complex128),
        np.array([1.0, 0.0]),
        0.0,
        2.0,
        trial_kind="nd",
        test_kind="nd",
    )
    nd_integrator.set_realimag_mode("real")
    nd_element = mfem.DenseMatrix()
    nd_integrator.AssembleElementMatrix(
        nd_fes.GetFE(0), mesh.GetElementTransformation(0), nd_element
    )
    nd_form = mfem.BilinearForm(nd_fes)
    nd_form.AddDomainIntegrator(nd_integrator)
    nd_form.Assemble()
    nd_matrix = nd_form.SpMat()

    mix_ctj = np.zeros((3, 3), dtype=np.complex128)
    mix_ctj[0, 0] = 1.0
    mix_ctj[1, 0] = 1.0
    mixed_nd_test = mfem.MixedBilinearForm(nd_fes, fes)
    mixed_nd_integrator = ToricFLRIntegrator(
        mix_ctj,
        np.zeros((3, 3), dtype=np.complex128),
        np.eye(3, dtype=np.complex128),
        np.array([1.0, 0.0]),
        0.0,
        2.0,
        trial_kind="nd",
        test_kind="h1_phi",
    )
    mixed_nd_integrator.set_realimag_mode("real")
    mixed_nd_element = mfem.DenseMatrix()
    mixed_nd_integrator.AssembleElementMatrix2(
        nd_fes.GetFE(0), fes.GetFE(0), mesh.GetElementTransformation(0), mixed_nd_element
    )
    mixed_nd_test.AddDomainIntegrator(mixed_nd_integrator)
    mixed_nd_test.Assemble()
    mixed_nd_test.Finalize()
    mixed_nd_test_matrix = mixed_nd_test.SpMat()

    mixed_h1_test = mfem.MixedBilinearForm(fes, nd_fes)
    mixed_h1_integrator = ToricFLRIntegrator(
        mix_ctj,
        np.zeros((3, 3), dtype=np.complex128),
        np.eye(3, dtype=np.complex128),
        np.array([1.0, 0.0]),
        0.0,
        2.0,
        trial_kind="h1_phi",
        test_kind="nd",
    )
    mixed_h1_integrator.set_realimag_mode("real")
    mixed_h1_element = mfem.DenseMatrix()
    mixed_h1_integrator.AssembleElementMatrix2(
        fes.GetFE(0), nd_fes.GetFE(0), mesh.GetElementTransformation(0), mixed_h1_element
    )
    mixed_h1_test.AddDomainIntegrator(mixed_h1_integrator)
    mixed_h1_test.Assemble()
    mixed_h1_test.Finalize()
    mixed_h1_test_matrix = mixed_h1_test.SpMat()

    result = {
        "mfem_mode": "parallel",
        "em2da_flr_factory_blocks": sorted(
            ["%s/%s" % key for key in factory_integrators]
        ),
        "hot_tensor_shape": list(K.shape),
        "hot_tensor_finite": bool(np.isfinite(K).all()),
        "hot_tensor_norm": float(np.linalg.norm(K)),
        "compatibility_tensor_shape": list(response.K_physical.shape),
        "compatibility_tensor_finite": bool(np.isfinite(response.K_physical).all()),
        "toric_dieltn_tensor_finite": bool(
            np.isfinite(exact_response.K_physical).all()
        ),
        "toric_dieltn_R_finite": bool(np.isfinite(exact_coefficients.R)),
        "toric_dieltn_lambda_i_imag": float(exact_coefficients.flr.lambda_i.imag),
        "rho": [float(response.flr.rho.real), float(response.flr.rho.imag)],
        "lambda_i": [
            float(response.flr.lambda_i.real),
            float(response.flr.lambda_i.imag),
        ],
        "mfem_coeff_types": [type(c).__name__ for c in coeffs],
        "mfem_point_matrix_finite": bool(np.isfinite(point_array).all()),
        "mfem_point_matrix_norm": float(np.linalg.norm(point_array)),
        "toric_dieltn_mfem_real_finite": bool(np.isfinite(dieltn_real_array).all()),
        "toric_dieltn_mfem_imag_finite": bool(np.isfinite(dieltn_imag_array).all()),
        "toric_dieltn_mfem_real_norm": float(np.linalg.norm(dieltn_real_array)),
        "toric_dieltn_mfem_imag_norm": float(np.linalg.norm(dieltn_imag_array)),
        "mfem_flr_matrix_rows": int(flr_matrix.NumRows()),
        "mfem_flr_matrix_nnz": int(flr_matrix.NumNonZeroElems()),
        "mfem_flr_matrix_max_norm": float(flr_matrix.MaxNorm()),
        "mfem_nd_flr_matrix_rows": int(nd_matrix.NumRows()),
        "mfem_nd_flr_matrix_nnz": int(nd_matrix.NumNonZeroElems()),
        "mfem_nd_flr_matrix_max_norm": float(nd_matrix.MaxNorm()),
        "mfem_mixed_nd_test_rows": int(mixed_nd_test_matrix.NumRows()),
        "mfem_mixed_nd_test_cols": int(mixed_nd_test_matrix.NumCols()),
        "mfem_mixed_nd_test_nnz": int(mixed_nd_test_matrix.NumNonZeroElems()),
        "mfem_mixed_nd_element_max": float(np.max(np.abs(mixed_nd_element.GetDataArray()))),
        "mfem_mixed_h1_test_rows": int(mixed_h1_test_matrix.NumRows()),
        "mfem_mixed_h1_test_cols": int(mixed_h1_test_matrix.NumCols()),
        "mfem_mixed_h1_test_nnz": int(mixed_h1_test_matrix.NumNonZeroElems()),
        "mfem_mixed_h1_element_max": float(np.max(np.abs(mixed_h1_element.GetDataArray()))),
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
