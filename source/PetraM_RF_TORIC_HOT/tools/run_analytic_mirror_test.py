"""Analytic nonuniform mirror-plasma regression test.

The model is deliberately simple but physically structured:

    psi(R,Z) = B0 R^2/2 * (1 + a Z^2/L^2)

with the axisymmetric field obtained from
``B_R = -(1/R) dpsi/dZ`` and ``B_Z = (1/R) dpsi/dR``.  This guarantees
``div(B)=0`` analytically.  Density and temperature are positive Gaussian/
linear profiles.  The local TORIC response is evaluated at every MFEM
quadrature point, while the FLR ``ctj`` is an explicit smooth post-geometry
proxy; the native metric-derived adapter is tested separately in the unit
suite.
"""

from __future__ import annotations

import json
from math import pi

import numpy as np

import petram.mfem_config as mfem_config

mfem_config.use_parallel = True

import mfem.par as mfem

from petram.phys.common.rf_dispersion_coldplasma_numba import (
    epsilonr_pl_cold_std,
)
from petram.phys.common.toric_dieltn import ToricDieltnPointwiseEvaluator
from petram.phys.common.toric_hot import local_field_aligned_basis
from petram.phys.em2da.em2da_lkplasma import EM2Da_LocalKPlasma


B0 = 0.5
A_MIRROR = 0.8
L_MIRROR = 1.0
R_SHIFT = 0.8
Z_SHIFT = -0.5
N0 = 1.0e19
T0 = 100.0
ION_MASS = 3.343583719e-27


def rz(point):
    point = np.asarray(point, dtype=float)
    return float(point[0] + R_SHIFT), float(point[1] + Z_SHIFT)


def psi_gradient(point):
    R, Z = rz(point)
    return np.array(
        [
            B0 * R * (1.0 + A_MIRROR * Z * Z / (L_MIRROR * L_MIRROR)),
            B0 * A_MIRROR * R * R * Z / (L_MIRROR * L_MIRROR),
        ],
        dtype=float,
    )


def magnetic_field(point):
    R, Z = rz(point)
    br = -B0 * A_MIRROR * R * Z / (L_MIRROR * L_MIRROR)
    bz = B0 * (1.0 + A_MIRROR * Z * Z / (L_MIRROR * L_MIRROR))
    return np.array([br, 0.0, bz], dtype=float)


def density(point):
    R, Z = rz(point)
    return N0 * np.exp(-((R - 1.3) / 0.35) ** 2 - (Z / 0.35) ** 2)


def temperature(point):
    _, Z = rz(point)
    return T0 * (1.0 + 0.15 * Z / L_MIRROR)


def nparallel(point):
    R, _ = rz(point)
    return 2.0 + 0.20 * (R - 1.3) + 0.12j


def local_basis(point):
    return local_field_aligned_basis(
        magnetic_field(point),
        kperp_direction=kperp_direction_3d(point),
    )


def kperp_direction_3d(point):
    gradient = psi_gradient(point)
    return np.array([gradient[0], 0.0, gradient[1]], dtype=float)


def ctj_plus(point):
    scale = 1.0 + 0.15 * np.linalg.norm(magnetic_field(point)) / B0
    out = np.zeros((3, 3), dtype=np.complex128)
    out[:, 0] = scale * np.array([1.0, 0.30, 0.15])
    out[:, 2] = scale * np.array([0.25, 0.08, -0.12])
    return out


def ctj_minus(point):
    scale = 0.7 + 0.10 * np.linalg.norm(magnetic_field(point)) / B0
    out = np.zeros((3, 3), dtype=np.complex128)
    out[:, 0] = scale * np.array([0.20, -0.25, 0.80])
    out[:, 2] = scale * np.array([-0.10, 0.06, 0.20])
    return out


def build_evaluator():
    return ToricDieltnPointwiseEvaluator(
        omega=2.0 * pi * 27.0e6,
        B=magnetic_field,
        n_parallel=nparallel,
        electron_temperature_ev=temperature,
        electron_density_m3=density,
        ion_temperatures_ev=lambda point: [temperature(point)],
        ion_densities_m3=lambda point: [density(point)],
        ion_masses_kg=[ION_MASS],
        ion_charges_e=[1],
        kperp_direction=kperp_direction_3d,
    )


def matrix_constant(value):
    dense = mfem.DenseMatrix(value.shape[0], value.shape[1])
    dense.GetDataArray()[:, :] = np.asarray(value, dtype=float)
    return mfem.MatrixConstantCoefficient(dense)


def main():
    evaluator = build_evaluator()
    sample_points = [
        np.array([0.0, 0.0]),
        np.array([0.5, 0.25]),
        np.array([1.0, 0.5]),
        np.array([0.25, 0.75]),
    ]
    responses = [evaluator(point)[1] for point in sample_points]
    response_norms = [float(np.linalg.norm(item.K_physical)) for item in responses]
    b_magnitudes = [float(np.linalg.norm(magnetic_field(point))) for point in sample_points]
    densities = [float(density(point)) for point in sample_points]

    # Analytic divergence check:
    # 1/R*d(R*BR)/dR = -2 B0 a Z/L^2 and dBZ/dZ = +2 B0 a Z/L^2.
    divergence_errors = []
    for point in sample_points:
        _, Z = rz(point)
        div_r = -2.0 * B0 * A_MIRROR * Z / (L_MIRROR * L_MIRROR)
        div_z = 2.0 * B0 * A_MIRROR * Z / (L_MIRROR * L_MIRROR)
        divergence_errors.append(abs(div_r + div_z))

    cold_samples = []
    for point in sample_points:
        B = magnetic_field(point)
        cold_samples.append(
            epsilonr_pl_cold_std(
                2.0 * pi * 27.0e6,
                B,
                np.array([density(point)]),
                np.array([ION_MASS]),
                np.array([1], dtype=np.int32),
                temperature(point),
                density(point),
                0,
            )
        )

    mesh = mfem.Mesh.MakeCartesian2D(
        4, 3, mfem.Element.QUADRILATERAL, True, 1.0, 1.0
    )
    nd_fes = mfem.FiniteElementSpace(mesh, mfem.ND_FECollection(1, 2))
    model = EM2Da_LocalKPlasma()

    hot_form = mfem.BilinearForm(nd_fes)
    hot_form.AddDomainIntegrator(
        model.make_toric_dieltn_mass_integrator(
            evaluator, cylindrical_measure=False
        )
    )
    hot_form.Assemble()
    hot_matrix = hot_form.SpMat()

    # The FLR coefficients and geometry are all evaluated at the same MFEM
    # point as the local tensor.  The mesh is translated in the analytic
    # callbacks, so cylindrical measure is disabled for this normalized test
    # mesh; the coefficient itself still uses the physical R=x+R_SHIFT.
    model.set_toric_flr_data(
        ctj_plus,
        ctj_minus,
        local_basis,
        psi_gradient,
        lambda point: evaluator(point)[0].flr.rho,
        lambda point: evaluator(point)[0].flr.lambda_i,
        cylindrical_measure=False,
    )
    flr_form = mfem.BilinearForm(nd_fes)
    model.add_toric_flr_bf_contribution(flr_form, real=True, kfes=0)
    flr_form.Assemble()
    flr_matrix = flr_form.SpMat()

    combined = mfem.BilinearForm(nd_fes)
    combined.AddDomainIntegrator(
        model.make_toric_dieltn_mass_integrator(
            evaluator, cylindrical_measure=False
        )
    )
    model.add_toric_flr_bf_contribution(combined, real=True, kfes=0)
    combined.Assemble()
    combined_matrix = combined.SpMat()

    result = {
        "model": "analytic_axisymmetric_mirror_gaussian_plasma",
        "mesh_elements": int(mesh.GetNE()),
        "analytic_divergence_max": float(max(divergence_errors)),
        "B_magnitude_range": [min(b_magnitudes), max(b_magnitudes)],
        "density_range": [min(densities), max(densities)],
        "local_hot_norm_range": [min(response_norms), max(response_norms)],
        "local_hot_spatial_variation": float(max(response_norms) - min(response_norms)),
        "cold_tensor_finite": bool(all(np.isfinite(item).all() for item in cold_samples)),
        "hot_matrix_finite": bool(np.isfinite(hot_matrix.MaxNorm())),
        "flr_matrix_finite": bool(np.isfinite(flr_matrix.MaxNorm())),
        "combined_matrix_finite": bool(np.isfinite(combined_matrix.MaxNorm())),
        "hot_matrix_nnz": int(hot_matrix.NumNonZeroElems()),
        "flr_matrix_nnz": int(flr_matrix.NumNonZeroElems()),
        "combined_matrix_nnz": int(combined_matrix.NumNonZeroElems()),
        "hot_matrix_norm": float(hot_matrix.MaxNorm()),
        "flr_matrix_norm": float(flr_matrix.MaxNorm()),
        "combined_matrix_norm": float(combined_matrix.MaxNorm()),
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
