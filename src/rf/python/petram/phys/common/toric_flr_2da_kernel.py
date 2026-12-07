"""Geometry-exact kernels for the axisymmetric single-n TORIC operator.

This module is deliberately independent of Petra-M and MFEM.  It contains
the small pieces of algebra that are otherwise easy to obscure inside a
custom finite-element integrator:

* reconstruction of the physical cylindrical field from Petra-M EM2Da's
  two electric spaces, ``Et=(E_R,E_Z)`` and ``rEf=R E_phi``;
* the ``exp(+i*n*phi)`` contribution to a directional derivative;
* the cylindrical ``R dR dZ`` weak directional-derivative identity; and
* the three TORIC derivative-channel maps used by the FLR energy form.

The functions are used both by the production PyMFEM integrators and by a
stand-alone manufactured-solution audit.  Keeping one implementation for
both paths prevents a benchmark from silently testing a different sign or
Jacobian convention from the production code.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np


E_POLOIDAL = "E_poloidal"
E_TOROIDAL = "E_toroidal"
AUXILIARY = "G"
FIELD_KINDS = (E_POLOIDAL, E_TOROIDAL, AUXILIARY)


def lift_rz_point(point: Iterable[float]) -> np.ndarray:
    """Return the 3-D point ``(R,0,Z)`` corresponding to an R-Z point."""

    value = np.asarray(point, dtype=float).reshape(-1)
    if value.shape == (3,):
        return value.copy()
    if value.shape != (2,):
        raise ValueError("an EM2Da point must have shape (2,) or (3,)")
    return np.asarray((value[0], 0.0, value[1]), dtype=float)


def _finite_array(value, shape, name, *, dtype=np.complex128):
    result = np.asarray(value, dtype=dtype)
    if result.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {result.shape}")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} contains non-finite values")
    return result


def em2da_physical_samples(
    kind: str,
    radius: float,
    *,
    nd_values=None,
    scalar_values=None,
    component: int | None = None,
    auxiliary_basis=None,
) -> np.ndarray:
    """Return physical cylindrical samples with shape ``(3, ndof)``.

    ``nd_values`` uses MFEM's natural ``(ndof,2)`` R-Z ordering.  The scalar
    toroidal unknown is Petra-M's ``rEf=R E_phi`` and is therefore divided by
    ``radius`` here.  An auxiliary scalar represents one component in the
    supplied basis; for the TORIC provider this basis is ``Q`` and the scalar
    fields are the local ``(psi,eta,parallel)`` derivative components.
    """

    kind = str(kind)
    radius = float(radius)
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError("the 2.5-D TORIC operator requires R > 0")

    if kind == E_POLOIDAL:
        values = np.asarray(nd_values, dtype=np.complex128)
        if values.ndim != 2 or values.shape[1] != 2:
            raise ValueError("nd_values must have shape (ndof,2)")
        if not np.isfinite(values).all():
            raise ValueError("nd_values contains non-finite values")
        result = np.zeros((3, values.shape[0]), dtype=np.complex128)
        result[0] = values[:, 0]
        result[2] = values[:, 1]
        return result

    values = np.asarray(scalar_values, dtype=np.complex128).reshape(-1)
    if not np.isfinite(values).all():
        raise ValueError("scalar_values contains non-finite values")
    result = np.zeros((3, values.size), dtype=np.complex128)
    if kind == E_TOROIDAL:
        result[1] = values / radius
        return result
    if kind == AUXILIARY:
        if component not in (0, 1, 2):
            raise ValueError("an auxiliary field needs component 0, 1, or 2")
        basis = (
            np.eye(3, dtype=np.complex128)
            if auxiliary_basis is None
            else _finite_array(auxiliary_basis, (3, 3), "auxiliary_basis")
        )
        return basis[:, int(component), None] * values[None, :]
    raise ValueError(f"field kind must be one of {FIELD_KINDS}, got {kind!r}")


def toric_channel_maps(ctj, Q, *, eta_multiplier=0.0j):
    """Return the three mapped TORIC channel matrices.

    The legacy ``eta_multiplier`` is retained only for compatibility with
    the audited 3-D algebra.  In the full mixed 2.5-D formulation it must be
    zero: the eta and psi derivative channels are independent unknowns.
    """

    ctj = _finite_array(ctj, (3, 3, 3), "ctj")
    basis = _finite_array(Q, (3, 3), "Q")
    multiplier = complex(eta_multiplier)
    if not np.isfinite(multiplier):
        raise ValueError("eta_multiplier must be finite")
    return (
        (ctj[:, :, 0] + multiplier * ctj[:, :, 1]) @ basis.T,
        ctj[:, :, 1] @ basis.T,
        ctj[:, :, 2] @ basis.T,
    )


def toric_factorized_mass_kernel(
    test_samples,
    trial_samples,
    ctj,
    Q,
    alpha,
    *,
    test_channel: int,
    trial_channel: int,
    eta_multiplier=0.0j,
) -> np.ndarray:
    """Return one unweighted ``T_test^H alpha T_trial`` element kernel."""

    if test_channel not in (0, 1, 2) or trial_channel not in (0, 1, 2):
        raise ValueError("TORIC channel indices must be 0, 1, or 2")
    test = np.asarray(test_samples, dtype=np.complex128)
    trial = np.asarray(trial_samples, dtype=np.complex128)
    if test.ndim != 2 or test.shape[0] != 3:
        raise ValueError("test_samples must have shape (3,ntest)")
    if trial.ndim != 2 or trial.shape[0] != 3:
        raise ValueError("trial_samples must have shape (3,ntrial)")
    maps = toric_channel_maps(ctj, Q, eta_multiplier=eta_multiplier)
    mapped_test = maps[int(test_channel)] @ test
    mapped_trial = maps[int(trial_channel)] @ trial
    return complex(alpha) * np.conjugate(mapped_test).T @ mapped_trial


def physical_matrix_mass_kernel(test_samples, trial_samples, matrix):
    """Return one unweighted physical 3-by-3 matrix mass kernel."""

    test = np.asarray(test_samples, dtype=np.complex128)
    trial = np.asarray(trial_samples, dtype=np.complex128)
    if test.ndim != 2 or test.shape[0] != 3:
        raise ValueError("test_samples must have shape (3,ntest)")
    if trial.ndim != 2 or trial.shape[0] != 3:
        raise ValueError("trial_samples must have shape (3,ntrial)")
    coefficient = _finite_array(matrix, (3, 3), "matrix")
    return np.conjugate(test).T @ coefficient @ trial


def projected_component_samples(physical_samples, basis, component: int):
    """Return samples of one scalar component ``q_component.T E``."""

    values = np.asarray(physical_samples, dtype=np.complex128)
    if values.ndim != 2 or values.shape[0] != 3:
        raise ValueError("physical_samples must have shape (3,ndof)")
    basis = _finite_array(basis, (3, 3), "basis")
    if component not in (0, 1, 2):
        raise ValueError("component must be 0, 1, or 2")
    # TORIC's geometry basis is real and orthogonal, and its source uses Q.T
    # rather than Q.H.  Do not silently change the convention here.
    return basis[:, int(component)] @ values


def fourier_directional_strong(
    value,
    d_r_value,
    d_z_value,
    direction,
    radius: float,
    toroidal_mode: int,
    *,
    direction_factor=1.0 + 0.0j,
):
    r"""Evaluate ``factor * a.grad(value*exp(i*n*phi))`` at fixed phi."""

    direction = _finite_array(direction, (3,), "direction")
    radius = float(radius)
    if radius <= 0.0:
        raise ValueError("the Fourier directional derivative requires R > 0")
    factor = complex(direction_factor)
    return factor * (
        direction[0] * np.asarray(d_r_value)
        + direction[2] * np.asarray(d_z_value)
        + 1.0j * int(toroidal_mode) * direction[1] * np.asarray(value) / radius
    )


def weak_directional_volume_kernel(
    test_shape,
    test_gradient,
    projected_trial,
    direction,
    direction_divergence,
    radius: float,
    toroidal_mode: int,
    *,
    direction_factor=1.0 + 0.0j,
    constraint_sign=1.0,
) -> np.ndarray:
    r"""Return the unweighted cylindrical weak derivative kernel.

    The returned matrix represents ``constraint_sign * D`` where

    ``D(W,F) = integral R W [a_R d_R + a_Z d_Z + i n a_phi/R] F dR dZ``.

    After integration by parts, its volume contribution is

    ``-R F [a_p.grad(W) + div_cyl(a) W] + i*n*a_phi W F``.

    The matching boundary contribution is produced by
    :func:`weak_directional_boundary_kernel`.  Setting
    ``constraint_sign=-1`` gives the lower saddle block in
    ``M G - D E = 0``.
    """

    shape = np.asarray(test_shape, dtype=np.complex128).reshape(-1)
    gradient = np.asarray(test_gradient, dtype=np.complex128)
    trial = np.asarray(projected_trial, dtype=np.complex128).reshape(-1)
    if gradient.shape != (shape.size, 2):
        raise ValueError("test_gradient must have shape (ntest,2)")
    direction = _finite_array(direction, (3,), "direction")
    radius = float(radius)
    if radius <= 0.0:
        raise ValueError("the weak directional kernel requires R > 0")
    factor = complex(direction_factor)
    divergence = complex(direction_divergence)
    sign = complex(constraint_sign)
    poloidal = gradient[:, 0] * direction[0] + gradient[:, 1] * direction[2]
    coefficient = -radius * (poloidal + divergence * shape)
    coefficient += 1.0j * int(toroidal_mode) * direction[1] * shape
    return sign * factor * coefficient[:, None] * trial[None, :]


def weak_directional_boundary_kernel(
    test_shape,
    projected_trial,
    direction,
    outward_scaled_normal,
    radius: float,
    *,
    direction_factor=1.0 + 0.0j,
    constraint_sign=1.0,
) -> np.ndarray:
    """Return the boundary kernel paired with the volume kernel above."""

    shape = np.asarray(test_shape, dtype=np.complex128).reshape(-1)
    trial = np.asarray(projected_trial, dtype=np.complex128).reshape(-1)
    direction = _finite_array(direction, (3,), "direction")
    normal = _finite_array(
        outward_scaled_normal, (2,), "outward_scaled_normal"
    )
    radius = float(radius)
    if radius <= 0.0:
        raise ValueError("the weak boundary kernel requires R > 0")
    normal_flux = direction[0] * normal[0] + direction[2] * normal[1]
    return (
        complex(constraint_sign)
        * complex(direction_factor)
        * radius
        * normal_flux
        * shape[:, None]
        * trial[None, :]
    )


def cylindrical_scalar_mass_kernel(test_shape, trial_shape, radius: float):
    """Return the unweighted ``integral R W V dR dZ`` mass kernel."""

    test = np.asarray(test_shape, dtype=np.complex128).reshape(-1)
    trial = np.asarray(trial_shape, dtype=np.complex128).reshape(-1)
    radius = float(radius)
    if radius <= 0.0:
        raise ValueError("the cylindrical scalar mass requires R > 0")
    return radius * np.conjugate(test)[:, None] * trial[None, :]


def hermitian_split_adjoint(real_part, imaginary_part):
    """Return real/imaginary matrices representing ``(R+iI)^H``."""

    real = np.asarray(real_part, dtype=float)
    imag = np.asarray(imaginary_part, dtype=float)
    if real.shape != imag.shape or real.ndim != 2:
        raise ValueError("real_part and imaginary_part must be equal-size matrices")
    return real.T.copy(), -imag.T.copy()


__all__ = [
    "AUXILIARY",
    "E_POLOIDAL",
    "E_TOROIDAL",
    "FIELD_KINDS",
    "cylindrical_scalar_mass_kernel",
    "em2da_physical_samples",
    "fourier_directional_strong",
    "hermitian_split_adjoint",
    "lift_rz_point",
    "physical_matrix_mass_kernel",
    "projected_component_samples",
    "toric_channel_maps",
    "toric_factorized_mass_kernel",
    "weak_directional_boundary_kernel",
    "weak_directional_volume_kernel",
]
