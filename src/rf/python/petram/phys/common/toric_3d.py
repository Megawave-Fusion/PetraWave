"""Three-dimensional TORIC hot-plasma adapters.

The TORIC formulas are evaluated in a local field-aligned basis. Petra-M's
3-D EM solver needs a physical vector tensor at each MFEM quadrature point.
This module is the narrow bridge between the two:

* Toric3DProfile samples Petra-M coefficients at a physical point;
* Toric3DFLRBackend evaluates the collisionless TORIC local response and
  approximate FLR roots;
* Toric3DSSFWBackend follows TORIC's IFLR=0 fast-wave-only branch;
* Toric3DMatrixCoefficient exposes the local tensor to MFEM.

The last item is intentionally only the local (zero-order) response. A true
FLR contribution is a first-order operator, not a permanently stored
k_perp tensor. toric_flr_3d_mfem.py contains the explicit operator adapter.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import traceback
from typing import Any, Callable

import numpy as np

from petram.phys.phys_const import Da, c as LIGHT_SPEED

from .toric_dieltn import (
    evaluate_toric_dieltn_response,
    toric_dieltn_coefficients,
)
from .toric_flr import approximate_flr_roots
from .toric_hot import local_field_aligned_basis, rotate_local_tensor
from .toric_hot_complex import (
    epsilonr_pl_hot_complex,
    epsilonr_toric_hdielt,
)
from .toric_wave_branch import outgoing_sqrt, paired_wave_numbers


Array = np.ndarray
Provider = Any


def _physical_point(trans=None, ip=None, point=None) -> Array:
    if point is not None:
        return np.asarray(point, dtype=float).reshape(-1)
    if trans is None or ip is None:
        raise ValueError("a physical point or (trans, ip) is required")
    value = trans.Transform(ip)
    if hasattr(value, "GetDataArray"):
        return np.asarray(value.GetDataArray(), dtype=float).reshape(-1).copy()
    return np.asarray(value, dtype=float).reshape(-1).copy()


def _provider_value(value: Provider, point: Array, trans=None, ip=None) -> Any:
    """Evaluate constants, Python callables and Petra-M coefficients."""

    if callable(value):
        return value(point)

    # NumbaCoefficient has a scalar eval bug in older Petra-M releases; use
    # its underlying real/imag MFEM coefficients for that one case.
    if hasattr(value, "mfem_numba_coeff") and hasattr(value, "ndim"):
        if trans is None or ip is None:
            raise ValueError("MFEM coefficient evaluation needs (trans, ip)")
        if value.ndim == 0:
            ret = 0.0
            if value.real is not None:
                ret = value.real.Eval(trans, ip)
            if value.imag is not None:
                ret = ret + 1j * value.imag.Eval(trans, ip)
            return ret
        return value.eval(trans, ip)

    if hasattr(value, "eval") and trans is not None and ip is not None:
        return value.eval(trans, ip)
    if hasattr(value, "EvalValue"):
        return value.EvalValue(point)
    if hasattr(value, "Eval") and trans is not None and ip is not None:
        # This is the serial/parallel MFEM constant-coefficient interface
        # returned by VCoeff(..., return_mfem_constant=True).
        if mfem is not None and hasattr(value, "GetHeight"):
            out = mfem.DenseMatrix(value.GetHeight(), value.GetWidth())
            value.Eval(out, trans, ip)
            return np.asarray(out.GetDataArray()).copy()
        if mfem is not None and hasattr(value, "GetVDim"):
            out = mfem.Vector(value.GetVDim())
            value.Eval(out, trans, ip)
            return np.asarray(out.GetDataArray()).copy()
        return value.Eval(trans, ip)
    if hasattr(value, "value"):
        return value.value
    return value


def _array_value(value: Provider, point: Array, trans=None, ip=None) -> Array:
    return np.asarray(_provider_value(value, point, trans, ip))


@dataclass(frozen=True)
class Toric3DPoint:
    """All physical inputs needed by one local TORIC evaluation."""

    B: Array
    electron_density_m3: float
    electron_temperature_ev: float
    ion_densities_m3: Array
    ion_temperatures_ev: Array
    kpa_kpe: Array
    kpe_vec: Array
    ion_masses_kg: Array
    ion_charges_e: Array
    collision_temperature: float = 0.0

    @classmethod
    def from_values(
        cls,
        *,
        B: Any,
        electron_density_m3: Any,
        electron_temperature_ev: Any,
        ion_densities_m3: Any,
        ion_temperatures_ev: Any,
        kpa_kpe: Any,
        kpe_vec: Any,
        ion_masses_kg: Any,
        ion_charges_e: Any,
        collision_temperature: Any = 0.0,
    ) -> "Toric3DPoint":
        B = np.asarray(B, dtype=float).reshape(3)
        ni = np.asarray(ion_densities_m3, dtype=float).reshape(-1)
        ti = np.asarray(ion_temperatures_ev, dtype=float).reshape(-1)
        # The two entries are physical k_parallel and k_perp in 1/m.  They
        # are allowed to be complex because a near-field solution can contain
        # evanescent incident/reflected roots.  kpe_vec remains a real
        # direction vector and is normalized/projected below by the basis
        # builder.
        kpa_kpe = np.asarray(kpa_kpe, dtype=np.complex128).reshape(2)
        kpe_vec = np.asarray(kpe_vec, dtype=float).reshape(3)
        masses = np.asarray(ion_masses_kg, dtype=float).reshape(-1)
        charges = np.asarray(ion_charges_e, dtype=int).reshape(-1)
        if not (len(ni) == len(ti) == len(masses) == len(charges)):
            raise ValueError("all ion arrays must have the same length")
        return cls(
            B=B,
            electron_density_m3=float(electron_density_m3),
            electron_temperature_ev=float(electron_temperature_ev),
            ion_densities_m3=ni,
            ion_temperatures_ev=ti,
            kpa_kpe=kpa_kpe,
            kpe_vec=kpe_vec,
            ion_masses_kg=masses,
            ion_charges_e=charges,
            collision_temperature=float(collision_temperature),
        )


@dataclass
class Toric3DProfile:
    """MFEM-coefficient-backed local plasma profile."""

    B: Provider
    electron_density_m3: Provider
    electron_temperature_ev: Provider
    ion_densities_m3: Provider
    ion_temperatures_ev: Provider
    kpa_kpe: Provider
    kpe_vec: Provider
    ion_masses_kg: Array
    ion_charges_e: Array
    collision_temperature: Provider = 0.0

    def sample(self, trans=None, ip=None, point=None) -> Toric3DPoint:
        point = _physical_point(trans, ip, point)
        return Toric3DPoint.from_values(
            B=_array_value(self.B, point, trans, ip),
            electron_density_m3=_provider_value(
                self.electron_density_m3, point, trans, ip
            ),
            electron_temperature_ev=_provider_value(
                self.electron_temperature_ev, point, trans, ip
            ),
            ion_densities_m3=_array_value(
                self.ion_densities_m3, point, trans, ip
            ),
            ion_temperatures_ev=_array_value(
                self.ion_temperatures_ev, point, trans, ip
            ),
            kpa_kpe=_array_value(self.kpa_kpe, point, trans, ip),
            kpe_vec=_array_value(self.kpe_vec, point, trans, ip),
            ion_masses_kg=self.ion_masses_kg,
            ion_charges_e=self.ion_charges_e,
            collision_temperature=_provider_value(
                self.collision_temperature, point, trans, ip
            ),
        )


def profile_from_vtable(values, ind_vars, local_ns, global_ns) -> Toric3DProfile:
    """Create a Toric3DProfile from rf_dispersion_lkplasma data."""

    (
        B,
        dens_e,
        temperature_e,
        dens_i,
        temperatures_i,
        temperatures_c,
        masses,
        charges,
        kpa_kpe,
        kpe_vec,
    ) = values

    from petram.phys.coefficient import SCoeff, VCoeff

    B_coeff = VCoeff(
        3, [B], ind_vars, local_ns, global_ns,
        return_complex=False, return_mfem_constant=True,
    )
    ne_coeff = SCoeff(
        [dens_e], ind_vars, local_ns, global_ns,
        return_complex=False, return_mfem_constant=True,
    )
    te_coeff = SCoeff(
        [temperature_e], ind_vars, local_ns, global_ns,
        return_complex=False, return_mfem_constant=True,
    )
    tc_coeff = SCoeff(
        [temperatures_c], ind_vars, local_ns, global_ns,
        return_complex=False, return_mfem_constant=True,
    )
    ni_coeff = VCoeff(
        len(charges), [dens_i], ind_vars, local_ns, global_ns,
        return_complex=False, return_mfem_constant=True,
    )
    ti_coeff = VCoeff(
        len(charges), [temperatures_i], ind_vars, local_ns, global_ns,
        return_complex=False, return_mfem_constant=True,
    )
    kpa_kpe_coeff = VCoeff(
        2, kpa_kpe, ind_vars, local_ns, global_ns,
        # Petra-M's VCoeff deliberately disallows the combination
        # return_complex=True/return_mfem_constant=True.  Keep this field as
        # a runtime coefficient so both real and complex expressions are
        # accepted; Toric3DProfile.sample already handles NumbaCoefficient.
        return_complex=True, return_mfem_constant=False,
    )
    kpe_vec_coeff = VCoeff(
        3, kpe_vec, ind_vars, local_ns, global_ns,
        return_complex=False, return_mfem_constant=True,
    )

    masses = np.asarray(masses, dtype=float).reshape(-1) * Da
    charges = np.asarray(charges, dtype=int).reshape(-1)
    return Toric3DProfile(
        B=B_coeff,
        electron_density_m3=ne_coeff,
        electron_temperature_ev=te_coeff,
        ion_densities_m3=ni_coeff,
        ion_temperatures_ev=ti_coeff,
        kpa_kpe=kpa_kpe_coeff,
        kpe_vec=kpe_vec_coeff,
        ion_masses_kg=masses,
        ion_charges_e=charges,
        collision_temperature=tc_coeff,
    )


def _normal_perpendicular(B: Array, direction: Array) -> Array:
    B = np.asarray(B, dtype=float)
    direction = np.asarray(direction, dtype=float)
    bnorm = np.linalg.norm(B)
    if bnorm <= 0.0:
        raise ValueError("B must be nonzero")
    b = B / bnorm
    direction = direction - np.dot(direction, b) * b
    if np.linalg.norm(direction) <= 1.0e-14:
        reference = np.array([1.0, 0.0, 0.0])
        if abs(np.dot(reference, b)) > 0.9:
            reference = np.array([0.0, 1.0, 0.0])
        direction = reference - np.dot(reference, b) * b
    return direction / np.linalg.norm(direction)


class _PMLDirectionalProvider:
    """Apply the diagonal PML coordinate map to a FLR direction.

    The linear PML used by Petra-M has ``d/d\\tilde{x}=S^{-1}d/dx``.
    Therefore a physical directional derivative
    ``a . grad_tilde`` is represented in the computational coordinates by
    ``(S^{-T} a) . grad``.  Petra-M's S is diagonal, but the transpose is
    kept in the formula so the convention remains explicit.
    """

    def __init__(self, direction, pml):
        self.direction = direction
        self.stretch = complex(getattr(pml, "stretch"))
        self.stretch_dir = np.asarray(
            getattr(pml, "stretch_dir"), dtype=bool
        ).reshape(3)
        self.ref_point = np.asarray(
            getattr(pml, "ref_point_coord"), dtype=float
        ).reshape(3)
        self.pml_width = np.asarray(
            getattr(pml, "pml_width"), dtype=float
        ).reshape(3)
        self.order = float(getattr(pml, "s_order"))

    @staticmethod
    def _base_value(value, point):
        if callable(value):
            return value(point)
        if hasattr(value, "EvalValue"):
            return value.EvalValue(point)
        if hasattr(value, "value"):
            return value.value
        return value

    def __call__(self, point):
        point = np.asarray(point, dtype=float).reshape(3)
        base = np.asarray(
            self._base_value(self.direction, point), dtype=np.complex128
        ).reshape(3)
        s = np.ones(3, dtype=np.complex128)
        for axis in range(3):
            if not self.stretch_dir[axis]:
                continue
            width = self.pml_width[axis]
            if abs(width) <= np.finfo(float).tiny:
                raise ZeroDivisionError(
                    "PML direction has zero width on a stretched axis"
                )
            s[axis] = 1.0 + self.stretch * (
                (point[axis] - self.ref_point[axis]) / width
            ) ** self.order
        return np.linalg.solve(np.diag(s).T, base)


def pml_transform_direction(direction: Provider, pml) -> Provider:
    """Return ``S^{-T} direction`` for a Petra-M linear PML object.

    The returned provider is pointwise and can be consumed by both the
    explicit FLR adapter and the MFEM auxiliary-variable integrators.  A PML
    object must already have run ``preprocess_params`` so its reference point
    and widths are available.
    """

    required = ("stretch", "stretch_dir", "ref_point_coord", "pml_width", "s_order")
    missing = [name for name in required if not hasattr(pml, name)]
    if missing:
        raise RuntimeError(
            "PML direction mapping requires initialized fields: "
            + ", ".join(missing)
        )
    return _PMLDirectionalProvider(direction, pml)


class _PMLDivergenceProvider:
    """Divergence of ``S^{-T} direction`` for a diagonal linear PML."""

    def __init__(self, direction, pml, direction_jacobian=None):
        self.direction = direction
        self.stretch = complex(getattr(pml, "stretch"))
        self.stretch_dir = np.asarray(
            getattr(pml, "stretch_dir"), dtype=bool
        ).reshape(3)
        self.ref_point = np.asarray(
            getattr(pml, "ref_point_coord"), dtype=float
        ).reshape(3)
        self.pml_width = np.asarray(
            getattr(pml, "pml_width"), dtype=float
        ).reshape(3)
        self.order = float(getattr(pml, "s_order"))
        self.direction_jacobian = direction_jacobian
        if direction_jacobian is None and (
            callable(direction)
            or hasattr(direction, "EvalValue")
            or hasattr(direction, "eval")
        ):
            raise RuntimeError(
                "a spatially varying PML FLR direction requires "
                "direction_jacobian or pml_div_grad_*"
            )

    def _factors(self, point):
        point = np.asarray(point, dtype=float).reshape(3)
        s = np.ones(3, dtype=np.complex128)
        ds = np.zeros(3, dtype=np.complex128)
        for axis in range(3):
            if not self.stretch_dir[axis]:
                continue
            width = self.pml_width[axis]
            if abs(width) <= np.finfo(float).tiny:
                raise ZeroDivisionError(
                    "PML direction has zero width on a stretched axis"
                )
            t = (point[axis] - self.ref_point[axis]) / width
            s[axis] = 1.0 + self.stretch * t ** self.order
            if self.order != 0.0:
                ds[axis] = (
                    self.stretch * self.order * t ** (self.order - 1.0)
                    / width
                )
        return s, ds

    def __call__(self, point):
        point = np.asarray(point, dtype=float).reshape(3)
        base = np.asarray(
            _PMLDirectionalProvider._base_value(self.direction, point),
            dtype=np.complex128,
        ).reshape(3)
        if self.direction_jacobian is None:
            jacobian = np.zeros((3, 3), dtype=np.complex128)
        else:
            jacobian = np.asarray(
                _PMLDirectionalProvider._base_value(
                    self.direction_jacobian, point
                ),
                dtype=np.complex128,
            ).reshape(3, 3)
        s, ds = self._factors(point)
        # Only diagonal derivatives enter div(S^{-T} a):
        # d_i(a_i/s_i) = (d_i a_i)/s_i - a_i s'_i/s_i^2.
        return np.sum(jacobian.diagonal() / s - base * ds / (s * s))


def pml_transform_divergence(
    direction: Provider, pml, *, direction_jacobian: Provider | None = None
) -> Provider:
    """Return a pointwise provider for ``div(S^{-T} direction)``.

    Constant directions are handled exactly.  For a spatially varying
    direction, ``direction_jacobian`` must provide ``d direction_i / d x_j``;
    otherwise the function refuses to fabricate a zero divergence.
    """

    return _PMLDivergenceProvider(direction, pml, direction_jacobian)


@dataclass(frozen=True)
class Toric3DFLRBackend:
    """TORIC IFLR=1 local response plus approximate FLR roots."""

    jobflr: int = 1

    def __call__(self, omega: float, data: Toric3DPoint):
        n_parallel = LIGHT_SPEED * complex(data.kpa_kpe[0]) / omega
        coeffs, response = evaluate_toric_dieltn_response(
            omega=omega,
            B=data.B,
            n_parallel=n_parallel,
            electron_temperature_ev=data.electron_temperature_ev,
            electron_density_m3=data.electron_density_m3,
            ion_temperatures_ev=data.ion_temperatures_ev,
            ion_densities_m3=data.ion_densities_m3,
            ion_masses_kg=data.ion_masses_kg,
            ion_charges_e=data.ion_charges_e,
            kperp_direction=data.kpe_vec,
        )
        roots = approximate_flr_roots(
            n_parallel * n_parallel,
            coeffs.R,
            coeffs.L,
            coeffs.S,
            coeffs.P,
            coeffs.flr.rho,
            coeffs.flr.lambda_i,
            lambda_e=coeffs.flr.lambda_e,
            xi_e=coeffs.flr.xi_e,
            jobflr=self.jobflr,
            hydrogen_plasma_ratio=(data.electron_density_m3 * 1.602176634e-19**2
                                  / (8.8541878128e-12 * 1.67262192369e-27 * omega**2)),
        )
        nperp_pairs = {
            name: paired_wave_numbers(value)
            for name, value in roots.items()
        }
        return response.K_physical, {
            "model": "TORIC-FLR",
            "n_parallel": complex(n_parallel),
            "nperp2": roots["fw"],
            "roots": roots,
            "R": coeffs.R,
            "L": coeffs.L,
            "S": coeffs.S,
            "D": coeffs.D,
            "P": coeffs.P,
            "flr": coeffs.flr,
            # The FLR polynomial returns N_perp^2.  Keep its two spatial
            # roots explicit instead of letting downstream code choose a
            # different complex-square-root branch for each wave.
            "nperp_wave_pairs": {
                name: {
                    "forward": pair.k_forward,
                    "backward": pair.k_backward,
                    "squared_residual": pair.k_forward ** 2 - roots[name],
                }
                for name, pair in nperp_pairs.items()
            },
            "kperp_wave_pairs": {
                name: {
                    "forward": omega * pair.k_forward / LIGHT_SPEED,
                    "backward": omega * pair.k_backward / LIGHT_SPEED,
                }
                for name, pair in nperp_pairs.items()
            },
        }


@dataclass(frozen=True)
class Toric3DSSFWBackend:
    """TORIC IFLR=0 fast-wave-only local response.

    For a real ``N_parallel`` this follows the production TORIC ordering:
    ``t4_dieltn`` supplies the hot ``R/L/S`` closure, the FW root is formed
    from those coefficients, and ``Re(N_perp**2)`` is used when evaluating
    the all-harmonic local response in ``hdielt``.  A genuinely complex
    ``N_parallel`` has no direct counterpart in the real-valued TORIC
    ``t4_dieltn`` path, so the same API uses the explicitly marked analytic
    complex continuation instead of silently calling it strict TORIC.

    This remains the local SSFW response.  TORIC's TTMP and mixed-electron
    derivative terms are separate weak-form blocks and are not folded into
    this 3x3 coefficient.
    """

    n_harmonics: int = 41
    collision_model: int = 0
    complex_response: bool = True
    sqrt_branch: str = "outgoing"
    strict_toric: bool = True

    def __call__(self, omega: float, data: Toric3DPoint):
        from petram.phys.common.rf_dispersion_coldplasma_numba import (
            epsilonr_pl_cold_std,
        )
        from petram.phys.common.rf_dispersion_lkplasma_numba import epsilonr_pl_hot_std

        n_parallel = LIGHT_SPEED * complex(data.kpa_kpe[0]) / omega
        if self.strict_toric and self.collision_model != 0:
            raise ValueError(
                "strict TORIC SSFW currently supports the collisionless "
                "t4_dieltn path only; use strict_toric=False for the "
                "collision-model fallback"
            )

        # TORIC t4_dieltn uses anpar=max(abs(tnpar)) on its real-k path.
        # Keep the signed complex value only for the explicitly non-TORIC
        # analytic continuation used when N_parallel itself is complex.
        real_toric_path = abs(n_parallel.imag) <= 1.0e-14
        if not real_toric_path and not self.complex_response:
            raise ValueError(
                "complex N_parallel/N_perp requires complex_response=True; "
                "the real response path would discard the evanescent part"
            )
        n_parallel_toric = (
            complex(abs(n_parallel.real), 0.0)
            if real_toric_path and self.strict_toric
            else n_parallel
        )
        toric_coeffs = toric_dieltn_coefficients(
            omega=omega,
            B=np.asarray(data.B, dtype=float),
            n_parallel=n_parallel_toric,
            electron_temperature_ev=data.electron_temperature_ev,
            electron_density_m3=data.electron_density_m3,
            ion_temperatures_ev=data.ion_temperatures_ev,
            ion_densities_m3=data.ion_densities_m3,
            ion_masses_kg=data.ion_masses_kg,
            ion_charges_e=data.ion_charges_e,
        )
        cold = epsilonr_pl_cold_std(
            omega,
            np.asarray(data.B, dtype=float),
            np.asarray(data.ion_densities_m3, dtype=float),
            np.asarray(data.ion_masses_kg, dtype=float),
            np.asarray(data.ion_charges_e, dtype=np.int32),
            data.collision_temperature or data.electron_temperature_ev,
            data.electron_density_m3,
            self.collision_model,
        )
        if self.strict_toric:
            S = toric_coeffs.S
            D = toric_coeffs.D
        else:
            S = cold[0, 0]
            D = 1j * cold[0, 1]
        denominator = n_parallel_toric * n_parallel_toric - S
        if abs(denominator) <= 1.0e-30:
            raise ZeroDivisionError("SSFW fast-wave root is singular at N_parallel^2=S")
        nperp2 = (D * D - denominator * denominator) / denominator
        if self.sqrt_branch != "outgoing":
            raise ValueError("Toric3DSSFWBackend currently supports sqrt_branch='outgoing'")
        if self.strict_toric and real_toric_path:
            # t4_direl_hot passes cmplx(real(cnsqfw),0) to hdielt when
            # isol=1 and iflr=0.  Preserve that projection exactly.
            nperp2_used = complex(nperp2.real, 0.0)
            n_parallel_used = n_parallel_toric
            closure = "toric_real_fw_root_projection"
        else:
            nperp2_used = complex(nperp2)
            n_parallel_used = n_parallel
            closure = "analytic_complex_extension"
        nperp = outgoing_sqrt(nperp2_used)
        kpe = _normal_perpendicular(data.B, data.kpe_vec)
        terms = np.ones(
            (len(data.ion_masses_kg) + 1, 8),
            dtype=np.int32,
        )
        # The SciPy path is also needed on the real axis: the legacy Numba
        # path has different Bessel limits and no verified negative-k sheet.
        use_complex = self.complex_response
        if self.strict_toric and real_toric_path:
            hot = epsilonr_toric_hdielt(
                omega,
                np.asarray(data.B, dtype=float),
                np.asarray(data.ion_temperatures_ev, dtype=float),
                np.asarray(data.ion_densities_m3, dtype=float),
                np.asarray(data.ion_masses_kg, dtype=float),
                np.asarray(data.ion_charges_e, dtype=np.int32),
                data.electron_temperature_ev,
                data.electron_density_m3,
                n_parallel_used,
                nperp2_used,
                self.n_harmonics,
                use_eye3=True,
            )
        elif use_complex:
            # This is the analytic continuation of the same all-harmonic
            # Bessel/Maxwellian formula.  The old Numba kernel accepts only
            # float64 N_parallel/N_perp and would silently discard the
            # evanescent part here.
            hot = epsilonr_pl_hot_complex(
                omega,
                np.asarray(data.B, dtype=float),
                np.asarray(data.ion_temperatures_ev, dtype=float),
                np.asarray(data.ion_densities_m3, dtype=float),
                np.asarray(data.ion_masses_kg, dtype=float),
                np.asarray(data.ion_charges_e, dtype=np.int32),
                data.electron_temperature_ev,
                data.electron_density_m3,
                n_parallel_used,
                nperp,
                self.n_harmonics,
                terms,
                True,
            )
        else:
            hot = epsilonr_pl_hot_std(
                omega,
                np.asarray(data.B, dtype=float),
                np.asarray(data.ion_temperatures_ev, dtype=float),
                np.asarray(data.ion_densities_m3, dtype=float),
                np.asarray(data.ion_masses_kg, dtype=float),
                np.asarray(data.ion_charges_e, dtype=np.int32),
                data.electron_temperature_ev,
                data.electron_density_m3,
                float(n_parallel_used.real),
                float(nperp.real),
                self.n_harmonics,
                terms,
                True,
            )
        Q = local_field_aligned_basis(
            np.asarray(data.B, dtype=float),
            kperp_direction=np.asarray(kpe, dtype=float),
        )
        physical = rotate_local_tensor(hot, Q)
        return physical, {
            "model": "TORIC-SSFW",
            "toric_equivalence": (
                "strict_local_toric_t4_dieltn_t4_direl_hot"
                if self.strict_toric and real_toric_path and self.n_harmonics == 41
                else "reduced_harmonic_local_toric_closure"
                if self.strict_toric and real_toric_path
                else "analytic_complex_extension"
            ),
            "closure": closure,
            "harmonic_count": int(self.n_harmonics),
            "reference_differences": [
                "local tensor instead of TORIC TTMP/mixed derivative terms",
            ],
            "n_parallel": complex(n_parallel),
            "nperp2": complex(nperp2),
            "nperp2_used": complex(nperp2_used),
            "nperp": complex(nperp),
            "n_parallel_used": complex(n_parallel_used),
            "n_perp_used": complex(nperp),
            "complex_response": bool(use_complex),
            "sqrt_branch": self.sqrt_branch,
            "kperp_forward": complex(omega * nperp / LIGHT_SPEED),
            "kperp_backward": complex(-omega * nperp / LIGHT_SPEED),
            "cold_tensor": cold,
            "toric_root_coefficients": {
                "R": complex(toric_coeffs.R),
                "L": complex(toric_coeffs.L),
                "S": complex(toric_coeffs.S),
                "D": complex(toric_coeffs.D),
                "P": complex(toric_coeffs.P),
            },
        }


def _backend_matrix(backend, omega, profile, trans=None, ip=None, point=None):
    data = profile.sample(trans=trans, ip=ip, point=point)
    return backend(omega, data)


try:
    # MFEM is optional for pointwise unit tests.
    from petram.mfem_config import use_parallel
    if use_parallel:
        import mfem.par as mfem
    else:
        import mfem.ser as mfem
except Exception:
    mfem = None


if mfem is not None:

    class Toric3DMatrixCoefficient(mfem.MatrixPyCoefficient):
        """MFEM real/imag view of a local TORIC tensor."""

        def __init__(
            self,
            profile: Toric3DProfile,
            backend: Callable,
            omega: float,
            *,
            scale: complex = 1.0 + 0.0j,
            mode: str = "real",
        ):
            mfem.MatrixPyCoefficient.__init__(self, 3)
            self.profile = profile
            self.backend = backend
            self.omega = float(omega)
            self.scale = complex(scale)
            self.set_realimag_mode(mode)

        def set_realimag_mode(self, mode: str) -> None:
            if mode not in ("real", "imag"):
                raise ValueError("mode must be 'real' or 'imag'")
            self._realimag = mode == "real"

        def eval(self, trans, ip) -> Array:
            matrix, _ = _backend_matrix(
                self.backend, self.omega, self.profile, trans=trans, ip=ip
            )
            return self.scale * np.asarray(matrix, dtype=np.complex128)

        def Eval(self, K, trans, ip):
            try:
                value = self.eval(trans, ip)
                K.SetSize(3, 3)
                return K.Assign(value.real if self._realimag else value.imag)
            except BaseException as exc:
                # MFEM's SWIG director normally replaces the original Python
                # exception with a generic DirectorMethodException.  Keep an
                # opt-in record for diagnosing a bad quadrature point without
                # changing the production failure behavior.
                debug_path = os.environ.get("TORIC_HOT_CALLBACK_DEBUG", "")
                if debug_path:
                    try:
                        point = _physical_point(trans=trans, ip=ip)
                        record = {
                            "mode": "real" if self._realimag else "imag",
                            "point": np.asarray(point, dtype=float).tolist(),
                            "exception_type": type(exc).__name__,
                            "exception": str(exc),
                            "traceback": traceback.format_exc(),
                        }
                        with open(debug_path, "a", encoding="ascii") as stream:
                            stream.write(json.dumps(record) + "\n")
                    except BaseException:
                        pass
                raise


    class Toric3DSpatialMatrixCoefficient(mfem.MatrixPyCoefficient):
        """MFEM real/imag view of a physical 3x3 point provider."""

        use_complex_coefficient = True

        def __init__(
            self,
            provider: Callable,
            *,
            scale: complex = 1.0 + 0.0j,
            mode: str = "real",
        ):
            if not callable(provider):
                raise TypeError("provider must be callable")
            mfem.MatrixPyCoefficient.__init__(self, 3)
            self.provider = provider
            self.scale = complex(scale)
            self.set_realimag_mode(mode)

        def set_realimag_mode(self, mode: str) -> None:
            if mode not in ("real", "imag"):
                raise ValueError("mode must be 'real' or 'imag'")
            self._realimag = mode == "real"

        def eval(self, trans, ip) -> Array:
            point = _physical_point(trans=trans, ip=ip)
            matrix = self.scale * np.asarray(
                self.provider(point), dtype=np.complex128
            )
            if matrix.shape != (3, 3):
                raise ValueError(
                    "the TORIC spatial tensor provider must return shape (3,3)"
                )
            if not np.isfinite(matrix).all():
                raise ValueError("the TORIC spatial tensor contains non-finite values")
            return matrix

        def Eval(self, K, trans, ip):
            value = self.eval(trans, ip)
            K.SetSize(3, 3)
            return K.Assign(value.real if self._realimag else value.imag)


    class Toric3DPMLMatrixCoefficient(mfem.MatrixPyCoefficient):
        """PML-transformed wrapper for Toric3DMatrixCoefficient."""

        def __init__(self, coeff, pml, mode="real"):
            mfem.MatrixPyCoefficient.__init__(self, 3)
            self.coeff = coeff
            self.pml = pml
            self.set_realimag_mode(mode)

        def set_realimag_mode(self, mode: str) -> None:
            if mode not in ("real", "imag"):
                raise ValueError("mode must be 'real' or 'imag'")
            self._realimag = mode == "real"
            self.coeff.set_realimag_mode(mode)

        def eval(self, trans, ip) -> Array:
            point = trans.Transform(ip)
            if hasattr(point, "GetDataArray"):
                point = np.asarray(point.GetDataArray(), dtype=float)
            inv_s = self.pml.Eval_invS(point)
            det_s = self.pml.Eval_detS(point)
            return (inv_s * det_s).dot(self.coeff.eval(trans, ip)).dot(inv_s)

        def Eval(self, K, trans, ip):
            value = self.eval(trans, ip)
            K.SetSize(3, 3)
            return K.Assign(value.real if self._realimag else value.imag)

else:

    class Toric3DMatrixCoefficient:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("Toric3DMatrixCoefficient requires PyMFEM")

    class Toric3DSpatialMatrixCoefficient(Toric3DMatrixCoefficient):
        pass

    class Toric3DPMLMatrixCoefficient(Toric3DMatrixCoefficient):
        pass


__all__ = [
    "Toric3DPoint",
    "Toric3DProfile",
    "Toric3DFLRBackend",
    "Toric3DSSFWBackend",
    "Toric3DMatrixCoefficient",
    "Toric3DSpatialMatrixCoefficient",
    "Toric3DPMLMatrixCoefficient",
    "profile_from_vtable",
    "pml_transform_direction",
    "pml_transform_divergence",
]
