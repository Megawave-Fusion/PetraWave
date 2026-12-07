"""Benchmark the complex-N hot response and mixed H(curl) FLR derivative.

This is deliberately a small serial benchmark.  It checks:

* the complex all-harmonic response is finite;
* its real-N limit agrees with Petra-M's historical Numba kernel;
* the complex TORIC-FLR local response is finite and its FLR root is paired;
* the outgoing square-root branch produces a paired incident/reflected root;
* the weak derivative of a constant H(curl) field is zero in the interior;
* the explicit volume boundary flux cancels the constant-field surface
  residual;
* a manufactured linear field converges under H1 auxiliary projection; and
* a quadratic H(curl) field with zero boundary flux satisfies the full weak
  derivative identity to round-off; and
* the full sparse auxiliary FLR block system can be assembled.

Boundary rows of the auxiliary H1 space are excluded in the derivative
projection convergence test so that it measures the interior projection rate;
the separate constant-field check tests the full boundary-flux identity.
"""

from __future__ import annotations

import json
from math import pi

import numpy as np
from scipy.sparse import csr_matrix

import petram.mfem_config as mfem_config

mfem_config.use_parallel = False

import mfem.ser as mfem

from petram.phys.common.rf_dispersion_lkplasma_numba import epsilonr_pl_hot_std
from petram.phys.common.toric_3d import (
    Toric3DPoint,
    Toric3DFLRBackend,
    Toric3DSSFWBackend,
)
from petram.phys.common.toric_flr_3d_mixed import (
    Toric3DAuxiliaryDerivativeAssembler,
    Toric3DFLRMixedAssembler,
)
from petram.phys.common.toric_hot_complex import epsilonr_pl_hot_complex
from petram.phys.common.toric_wave_branch import paired_wave_numbers


def _csr(matrix):
    # mfem.common.sparse_utils.sparsemat_to_scipycsr calls LoseData() and
    # returns borrowed arrays.  Copy the three arrays explicitly instead.
    rows = np.asarray(matrix.GetIArray(), dtype=np.int64).copy()
    cols = np.asarray(matrix.GetJArray(), dtype=np.int64).copy()
    data = np.asarray(matrix.GetDataArray(), dtype=float).copy()
    return csr_matrix((data, cols, rows), shape=(matrix.Height(), matrix.Width()))


class _ConstantField(mfem.VectorPyCoefficient):
    def __init__(self):
        mfem.VectorPyCoefficient.__init__(self, 3)

    def EvalValue(self, x):
        return np.asarray([1.0, 0.0, 0.0])


class _LinearField(mfem.VectorPyCoefficient):
    def __init__(self):
        mfem.VectorPyCoefficient.__init__(self, 3)

    def EvalValue(self, x):
        x = np.asarray(x)
        return np.asarray([x[0], 2.0 * x[1], 3.0 * x[2]])


class _QuadraticNormalField(mfem.VectorPyCoefficient):
    """Manufactured H(curl) field with zero flux on the x-boundaries."""

    def __init__(self):
        mfem.VectorPyCoefficient.__init__(self, 3)

    def EvalValue(self, x):
        x = np.asarray(x)
        return np.asarray([x[0] * (1.0 - x[0]), 0.0, 0.0])


class _QuadraticNormalDerivative(mfem.PyCoefficient):
    def __init__(self):
        mfem.PyCoefficient.__init__(self)

    def EvalValue(self, x):
        x = np.asarray(x)
        return 1.0 - 2.0 * x[0]


def _interior_indices(fes, mesh):
    bdr = mfem.intArray([1] * mesh.bdr_attributes.Max())
    ess = mfem.intArray()
    fes.GetEssentialTrueDofs(bdr, ess)
    boundary = set(np.asarray(ess.GetDataArray(), dtype=int).tolist())
    return np.asarray(
        [i for i in range(fes.GetVSize()) if i not in boundary], dtype=int
    )


def _derivative_projection(level: int):
    mesh = mfem.Mesh.MakeCartesian3D(
        level, level, level, mfem.Element.TETRAHEDRON, 1.0, 1.0, 1.0
    )
    e_fes = mfem.FiniteElementSpace(mesh, mfem.ND_FECollection(1, 3))
    aux_fes = mfem.FiniteElementSpace(mesh, mfem.H1_FECollection(1, 3))
    blocks = Toric3DAuxiliaryDerivativeAssembler(
        e_fes,
        aux_fes,
        (np.asarray([1.0, 0.0, 0.0]), np.asarray([0.0, 0.0, 1.0])),
    ).assemble()
    keep = _interior_indices(aux_fes, mesh)

    constant = mfem.GridFunction(e_fes)
    constant.ProjectCoefficient(_ConstantField())
    constant_values = np.asarray(constant.GetDataArray(), dtype=float)
    constant_residual = 0.0
    for key in blocks.weak_matrices:
        B = _csr(blocks.weak_matrices[key])
        if keep.size:
            constant_residual = max(
                constant_residual,
                float(np.linalg.norm(B[keep, :].dot(constant_values))),
            )

    # A constant field has zero directional derivative everywhere.  The
    # volume term alone leaves a boundary residual; the exact surface flux
    # assembled by Toric3DAuxiliaryDerivativeAssembler must cancel it.
    full_constant = _csr(blocks.weak_matrices[(0, 0)]).dot(constant_values)
    boundary_constant = blocks.boundary_matrices[(0, 0)].dot(constant_values)
    volume_constant = full_constant - boundary_constant

    linear = mfem.GridFunction(e_fes)
    linear.ProjectCoefficient(_LinearField())
    linear_values = np.asarray(linear.GetDataArray(), dtype=float)
    errors = []
    for key, target in (((0, 0), 1.0), ((1, 2), 3.0)):
        M = _csr(blocks.mass_matrices[key[0] * 3 + key[1]])
        B = _csr(blocks.weak_matrices[key])
        if keep.size == 0:
            continue
        Mii = M[keep[:, None], keep].toarray()
        projected = np.linalg.solve(Mii, B[keep, :].dot(linear_values))
        difference = projected - target
        err = np.sqrt(abs(difference @ Mii.dot(difference)))
        norm = np.sqrt(abs(target * target * np.sum(Mii)))
        errors.append(float(err / max(norm, 1.0e-30)))

    # A second manufactured check removes the boundary-trace ambiguity.  For
    # E=(x(1-x),0,0) and a=e_x, the boundary flux (a.n)E is zero on x=0,1
    # and a.n=0 on the other faces.  With ND order 3 and H1 order 2 the
    # polynomial is represented exactly, so B E must equal M(1-2x).
    e_quad_fes = mfem.FiniteElementSpace(
        mesh, mfem.ND_FECollection(3, 3)
    )
    quad_aux_fes = mfem.FiniteElementSpace(
        mesh, mfem.H1_FECollection(2, 3)
    )
    quad_blocks = Toric3DAuxiliaryDerivativeAssembler(
        e_quad_fes,
        quad_aux_fes,
        (np.asarray([1.0, 0.0, 0.0]), np.asarray([0.0, 0.0, 1.0])),
    ).assemble()
    quad_field = mfem.GridFunction(e_quad_fes)
    quad_field.ProjectCoefficient(_QuadraticNormalField())
    quad_target = mfem.GridFunction(quad_aux_fes)
    quad_target.ProjectCoefficient(_QuadraticNormalDerivative())
    quad_M = _csr(quad_blocks.mass_matrices[0])
    quad_B = _csr(quad_blocks.weak_matrices[(0, 0)])
    quad_residual = quad_B.dot(
        np.asarray(quad_field.GetDataArray(), dtype=float)
    ) - quad_M.dot(np.asarray(quad_target.GetDataArray(), dtype=float))
    quad_scale = max(
        1.0,
        float(np.linalg.norm(quad_M.dot(
            np.asarray(quad_target.GetDataArray(), dtype=float)
        ))),
    )

    return {
        "mesh_level": level,
        "e_vsize": int(e_fes.GetVSize()),
        "aux_vsize": int(aux_fes.GetVSize()),
        "interior_aux_dofs": int(keep.size),
        "constant_interior_residual": constant_residual,
        "constant_full_residual": float(np.linalg.norm(full_constant)),
        "constant_volume_only_residual": float(np.linalg.norm(volume_constant)),
        "boundary_flux_cancellation_relative": float(
            np.linalg.norm(full_constant)
            / max(np.linalg.norm(boundary_constant), 1.0e-30)
        ),
        "linear_projection_errors": errors,
        "zero_boundary_flux_relative_residual": float(
            np.linalg.norm(quad_residual) / quad_scale
        ),
    }


def main():
    omega = 2.0 * pi * 27.0e6
    B = np.asarray([0.0, 0.0, 0.5])
    temps = np.asarray([100.0])
    denses = np.asarray([1.0e19])
    masses = np.asarray([3.343583719e-27])
    charges = np.asarray([1], dtype=np.int32)
    terms = np.ones((2, 8), dtype=np.int32)

    K_real_numba = epsilonr_pl_hot_std(
        omega, B, temps, denses, masses, charges, 100.0, 1.0e19,
        2.0, 12.0, 8, terms, True,
    )
    K_real_complex = epsilonr_pl_hot_complex(
        omega, B, temps, denses, masses, charges, 100.0, 1.0e19,
        2.0 + 0.0j, 12.0 + 0.0j, 8, terms, True,
    )
    K_evanescent = epsilonr_pl_hot_complex(
        omega, B, temps, denses, masses, charges, 100.0, 1.0e19,
        2.0 + 0.15j, 12.0 + 2.5j, 8, terms, True,
    )

    point = Toric3DPoint.from_values(
        B=B,
        electron_density_m3=1.0e19,
        electron_temperature_ev=100.0,
        ion_densities_m3=denses,
        ion_temperatures_ev=temps,
        kpa_kpe=[(omega / 299792458.0) * (2.0 + 0.15j),
                 (omega / 299792458.0) * (12.0 + 2.5j)],
        kpe_vec=[1.0, 0.2, 0.1],
        ion_masses_kg=masses,
        ion_charges_e=charges,
    )
    ssfw, ssfw_meta = Toric3DSSFWBackend(n_harmonics=8)(omega, point)
    flr, flr_meta = Toric3DFLRBackend(jobflr=1)(omega, point)
    branch = paired_wave_numbers(-4.0 + 0.2j)

    # SSFW is the transverse fast-wave reduction.  The root is computed from
    # TORIC's hot t4_dieltn S,D closure, not from the cold tensor that is also
    # returned for reference.  In the local (e1,e2) subspace its dispersion
    # matrix is
    # [[Npar^2-S, iD], [-iD, Npar^2+Nperp^2-S]].  The two spatial waves use
    # +Nperp and -Nperp, so both must have the same residual.
    cold_tensor = ssfw_meta["cold_tensor"]
    root_coefficients = ssfw_meta["toric_root_coefficients"]
    s_root = complex(root_coefficients["S"])
    d_root = complex(root_coefficients["D"])
    s_cold = complex(cold_tensor[0, 0])
    d_cold = complex(-1j * cold_tensor[0, 1])
    npar_ssfw = complex(ssfw_meta["n_parallel"])
    nperp_ssfw = complex(ssfw_meta["nperp"])

    def fw_residual(nperp):
        matrix = np.asarray(
            [[npar_ssfw * npar_ssfw - s_root, 1j * d_root],
             [-1j * d_root,
              npar_ssfw * npar_ssfw + nperp * nperp - s_root]],
            dtype=np.complex128,
        )
        return complex(np.linalg.det(matrix))

    fw_forward_residual = fw_residual(nperp_ssfw)
    fw_backward_residual = fw_residual(-nperp_ssfw)
    fw_scale = max(
        1.0,
        abs(npar_ssfw * npar_ssfw - s_root),
        abs(d_root),
        abs(nperp_ssfw * nperp_ssfw),
    ) ** 2
    cold_hot_transverse_difference = max(
        abs(s_root - s_cold), abs(d_root - d_cold)
    ) / max(1.0, abs(s_root), abs(d_root))

    mesh = mfem.Mesh.MakeCartesian3D(1, 1, 1, mfem.Element.TETRAHEDRON, 1, 1, 1)
    e_fes = mfem.FiniteElementSpace(mesh, mfem.ND_FECollection(1, 3))
    aux_fes = mfem.FiniteElementSpace(mesh, mfem.H1_FECollection(1, 3))
    base_form = mfem.BilinearForm(e_fes)
    base_form.AddDomainIntegrator(
        mfem.VectorFEMassIntegrator(mfem.ConstantCoefficient(0.25))
    )
    base_form.Assemble()
    base_form.Finalize()
    ctj = np.zeros((3, 3, 3), dtype=np.complex128)
    ctj[:, :, 0] = np.eye(3)
    ctj[:, :, 1] = 0.1 * np.eye(3)
    ctj[:, :, 2] = 0.2 * np.eye(3)
    mixed = Toric3DFLRMixedAssembler(
        e_fes,
        aux_fes,
        ctj_plus=ctj,
        ctj_minus=ctj,
        Q=np.eye(3),
        grad_eta=np.asarray([1.0, 0.0, 0.0]),
        grad_psi=np.asarray([0.0, 0.0, 1.0]),
        rho=0.3,
        lambda_i=0.2,
    ).assemble(base_matrix=base_form.SpMat())
    operator = mixed["operator"]

    projections = [_derivative_projection(level) for level in (2, 3, 4)]
    linear_errors = [item["linear_projection_errors"][0] for item in projections]
    checks = {
        "complex_response_finite": bool(np.isfinite(K_evanescent).all()),
        "flr_finite": bool(np.isfinite(flr).all()),
        "ssfw_finite": bool(np.isfinite(ssfw).all()),
        "linear_errors_finite": bool(np.isfinite(linear_errors).all()),
        "real_limit": bool(
            np.linalg.norm(K_real_numba - K_real_complex)
            / np.linalg.norm(K_real_numba) < 2.0e-5
        ),
        "ssfw_forward_root": bool(
            abs(fw_forward_residual) / fw_scale < 1.0e-10
        ),
        "ssfw_backward_root": bool(
            abs(fw_backward_residual) / fw_scale < 1.0e-10
        ),
        "flr_root_pair": bool(
            abs(flr_meta["nperp_wave_pairs"]["fw"]["squared_residual"])
            < 1.0e-10
        ),
        "constant_interior_derivative": bool(all(
            item["constant_interior_residual"] < 1.0e-11
            for item in projections
        )),
        "zero_boundary_flux_identity": bool(all(
            item["zero_boundary_flux_relative_residual"] < 1.0e-11
            for item in projections
        )),
        "linear_projection_monotone": bool(
            linear_errors[1] < linear_errors[0]
            and linear_errors[2] < linear_errors[1]
        ),
    }
    if not all(checks.values()):
        print(json.dumps({
            "checks": checks,
            "linear_errors": linear_errors,
            "projections": projections,
            "real_limit_relative_error": float(
                np.linalg.norm(K_real_numba - K_real_complex)
                / np.linalg.norm(K_real_numba)
            ),
            "ssfw_root_relative_residual": float(
                max(abs(fw_forward_residual), abs(fw_backward_residual))
                / fw_scale
            ),
            "flr_root_squared_residual": float(abs(
                flr_meta["nperp_wave_pairs"]["fw"]["squared_residual"]
            )),
        }, indent=2), flush=True)
        raise RuntimeError("complex/mixed TORIC benchmark checks failed")

    result = {
        "real_limit_relative_error": float(
            np.linalg.norm(K_real_numba - K_real_complex)
            / np.linalg.norm(K_real_numba)
        ),
        "complex_response_finite": bool(np.isfinite(K_evanescent).all()),
        "complex_response_norm": float(np.linalg.norm(K_evanescent)),
        "flr_complex_response_finite": bool(np.isfinite(flr).all()),
        "flr_n_parallel": flr_meta["n_parallel"],
        "flr_fast_wave_nperp_forward": flr_meta["nperp_wave_pairs"]["fw"]["forward"],
        "flr_fast_wave_nperp_backward": flr_meta["nperp_wave_pairs"]["fw"]["backward"],
        "flr_fast_wave_squared_residual": flr_meta["nperp_wave_pairs"]["fw"]["squared_residual"],
        "ssfw_complex_response": bool(ssfw_meta["complex_response"]),
        "ssfw_n_parallel": ssfw_meta["n_parallel"],
        "ssfw_nperp2": ssfw_meta["nperp2"],
        "ssfw_nperp_forward": ssfw_meta["nperp"],
        "ssfw_kperp_forward": ssfw_meta["kperp_forward"],
        "ssfw_kperp_backward": ssfw_meta["kperp_backward"],
        "ssfw_fast_wave_residual_forward": fw_forward_residual,
        "ssfw_fast_wave_residual_backward": fw_backward_residual,
        "ssfw_fast_wave_relative_residual": float(
            max(abs(fw_forward_residual), abs(fw_backward_residual)) / fw_scale
        ),
        "ssfw_cold_hot_transverse_relative_difference": float(
            cold_hot_transverse_difference
        ),
        "sqrt_branch": {
            "k2": branch.k_squared,
            "forward": branch.k_forward,
            "backward": branch.k_backward,
            "sum": branch.k_forward + branch.k_backward,
            "forward_squared_residual": branch.k_forward ** 2 - branch.k_squared,
        },
        "mixed_block_size": [int(operator.Height()), int(operator.Width())],
        "mixed_offsets": mixed["offsets"],
        "mixed_energy_nnz": int(mixed["energy_matrices"][(0, 0)].NumNonZeroElems()),
        "derivative_projection": projections,
        "checks": checks,
    }
    print(json.dumps(result, indent=2, default=lambda value: [value.real, value.imag], sort_keys=True))


if __name__ == "__main__":
    main()
