"""Audited TORIC antenna source for fixed-n Petra-M models.

TORIC does not insert a volumetric antenna current.  ``antini`` Fourier
analyses the coordinate-weighted quantity

    antjy(theta) / (trhs(theta) * tntovj(theta))

with the analysis phase exp(-i*m*theta)/ntt.  ``t4_rhside`` then inserts
``i*cjafft[m]`` in the value row of local component iv=2 (eta).  This module
keeps that algebraic RHS distinct from the physical eta-directed surface
current.  A Petra-M boundary assembler must still apply its own boundary
measure and Maxwell weak-form factor exactly once.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

import numpy as np


_TWO_PI = 2.0 * np.pi
_TORIC_C_M_S = 2.9979e8


def _relative_l2(value: np.ndarray, reference: np.ndarray) -> float:
    numerator = float(np.linalg.norm(value - reference))
    denominator = max(float(np.linalg.norm(reference)), np.finfo(float).tiny)
    return numerator / denominator


def _periodic_spectral_values(
    nodes: np.ndarray, theta: Any, *, derivative_order: int = 0
) -> np.ndarray:
    """Evaluate periodic nodal data or its first theta derivative."""

    values = np.asarray(nodes)
    if values.ndim < 1 or values.shape[0] < 2:
        raise ValueError("periodic nodal data must have at least two samples")
    derivative_order = int(derivative_order)
    if derivative_order not in (0, 1):
        raise ValueError("derivative_order must be zero or one")
    angle = np.asarray(theta, dtype=float)
    count = values.shape[0]

    # For real data on an even grid, the single DFT Nyquist coefficient is
    # represented at the nodes equally well by exp(+/-i*N*theta/2).  Using
    # only one of those exponentials away from the nodes creates a spurious
    # imaginary part.  The unique real trigonometric interpolant instead
    # assigns that coefficient to cos(N*theta/2).  TORIC geometry and local
    # basis data are real, so preserve that property explicitly.
    if np.isrealobj(values):
        coefficients = np.fft.rfft(values, axis=0) / count
        flat_angle = angle.reshape(-1)
        result_shape = (flat_angle.size,) + values.shape[1:]
        if derivative_order == 0:
            result = np.broadcast_to(
                np.real(coefficients[0]), result_shape
            ).copy()
        else:
            result = np.zeros(result_shape, dtype=float)
        positive_stop = count // 2 if count % 2 == 0 else (count + 1) // 2
        positive_modes = np.arange(1, positive_stop, dtype=int)
        if positive_modes.size:
            phase = np.exp(
                1.0j
                * flat_angle.reshape(-1, 1)
                * positive_modes.reshape(1, -1)
            )
            mode_factor = (1.0j * positive_modes) ** derivative_order
            mode_factor = mode_factor.reshape(
                (positive_modes.size,) + (1,) * (values.ndim - 1)
            )
            positive = np.tensordot(
                phase,
                mode_factor * coefficients[positive_modes],
                axes=(1, 0),
            )
            result += 2.0 * np.real(positive)
        if count % 2 == 0:
            broadcast_tail = (1,) * (values.ndim - 1)
            nyquist_mode = 0.5 * count
            if derivative_order == 0:
                nyquist_phase = np.cos(nyquist_mode * flat_angle)
            else:
                nyquist_phase = -nyquist_mode * np.sin(
                    nyquist_mode * flat_angle
                )
            nyquist_phase = nyquist_phase.reshape(
                (flat_angle.size,) + broadcast_tail
            )
            result += nyquist_phase * np.real(coefficients[count // 2])
    else:
        coefficients = np.fft.fft(values, axis=0) / count
        modes = np.rint(np.fft.fftfreq(count, d=1.0 / count)).astype(int)
        mode_factor = ((1.0j * modes) ** derivative_order).reshape(
            (modes.size,) + (1,) * (values.ndim - 1)
        )
        phase = np.exp(
            1.0j * angle.reshape(-1, 1) * modes.reshape(1, -1)
        )
        result = np.tensordot(
            phase, mode_factor * coefficients, axes=(1, 0)
        )
    result = result.reshape(angle.shape + values.shape[1:])
    if angle.ndim == 0:
        return np.asarray(result).reshape(values.shape[1:])
    return result


def toric_local_basis(
    tdxt: Any,
    tdzt: Any,
    tsinq: Any,
    tcosq: Any,
) -> np.ndarray:
    """Return TORIC basis columns (psi, eta, parallel) in (R,phi,Z).

    At phi=0,

      e_theta    = (tdxt, 0, tdzt) / tntau,
      e_psi      = (tdzt, 0, -tdxt) / tntau,
      e_eta      = cos(q) e_theta - sin(q) e_phi,
      e_parallel = sin(q) e_theta + cos(q) e_phi.

    The resulting TORIC basis is orthonormal and left-handed.
    """

    tdxt, tdzt, tsinq, tcosq = np.broadcast_arrays(
        np.asarray(tdxt, dtype=float),
        np.asarray(tdzt, dtype=float),
        np.asarray(tsinq, dtype=float),
        np.asarray(tcosq, dtype=float),
    )
    tangent_norm = np.hypot(tdxt, tdzt)
    pitch_norm = np.hypot(tsinq, tcosq)
    if np.any(~np.isfinite(tangent_norm)) or np.any(tangent_norm <= 0.0):
        raise ValueError("invalid TORIC poloidal tangent")
    if np.any(~np.isfinite(pitch_norm)) or np.any(pitch_norm <= 0.0):
        raise ValueError("invalid TORIC magnetic pitch")
    tsinq = tsinq / pitch_norm
    tcosq = tcosq / pitch_norm
    zeros = np.zeros_like(tangent_norm)
    e_theta = np.stack((tdxt / tangent_norm, zeros, tdzt / tangent_norm), axis=-1)
    e_phi = np.stack((zeros, np.ones_like(zeros), zeros), axis=-1)
    e_psi = np.stack((tdzt / tangent_norm, zeros, -tdxt / tangent_norm), axis=-1)
    e_eta = tcosq[..., None] * e_theta - tsinq[..., None] * e_phi
    e_parallel = tsinq[..., None] * e_theta + tcosq[..., None] * e_phi
    basis = np.stack((e_psi, e_eta, e_parallel), axis=-1)
    gram = np.swapaxes(basis, -1, -2) @ basis
    if float(np.max(np.abs(gram - np.eye(3)))) > 2.0e-12:
        raise ValueError("TORIC local basis is not orthonormal")
    if float(np.max(np.abs(np.linalg.det(basis) + 1.0))) > 2.0e-12:
        raise ValueError("TORIC local basis does not have det(Q)=-1")
    return basis


@dataclass(frozen=True)
class ToricAntennaSource:
    """Case-specific retained TORIC antenna spectrum and geometry."""

    theta_nodes: np.ndarray
    metric_factor_nodes: np.ndarray
    local_basis_nodes: np.ndarray
    full_modes: np.ndarray
    full_coefficients: np.ndarray
    retained_modes: np.ndarray
    retained_coefficients: np.ndarray
    retained_rhs: np.ndarray
    retained_im: np.ndarray
    retained_rhs_indices_1based: np.ndarray
    antenna_rz_nodes: np.ndarray | None = None
    nvrb: int = 3
    normalization_ampere_per_metre: float = 1.0
    fourier_phase: str = "exp(+i*m*theta+i*n*phi-i*omega*t)"

    def __post_init__(self) -> None:
        theta = np.asarray(self.theta_nodes, dtype=float)
        metric = np.asarray(self.metric_factor_nodes, dtype=float)
        basis = np.asarray(self.local_basis_nodes, dtype=float)
        full_modes = np.asarray(self.full_modes, dtype=int)
        full_coefficients = np.asarray(self.full_coefficients, dtype=np.complex128)
        modes = np.asarray(self.retained_modes, dtype=int)
        coefficients = np.asarray(self.retained_coefficients, dtype=np.complex128)
        rhs = np.asarray(self.retained_rhs, dtype=np.complex128)
        im_values = np.asarray(self.retained_im, dtype=int)
        rhs_indices = np.asarray(self.retained_rhs_indices_1based, dtype=int)
        antenna_rz = (
            None
            if self.antenna_rz_nodes is None
            else np.asarray(self.antenna_rz_nodes, dtype=float)
        )
        count = theta.size
        if theta.shape != (count,) or metric.shape != (count,):
            raise ValueError("theta and metric arrays must be one-dimensional")
        if basis.shape != (count, 3, 3):
            raise ValueError("local basis must have shape (ntt,3,3)")
        if antenna_rz is not None:
            if antenna_rz.shape != (count, 2) or not np.isfinite(
                antenna_rz
            ).all():
                raise ValueError("antenna_rz_nodes must have shape (ntt,2)")
            segments = np.roll(antenna_rz, -1, axis=0) - antenna_rz
            if np.any(np.linalg.norm(segments, axis=1) <= 0.0):
                raise ValueError("antenna trace contains a zero-length segment")
        if full_modes.shape != (count,) or full_coefficients.shape != (count,):
            raise ValueError("full Fourier arrays must have ntt entries")
        retained_count = modes.size
        for array in (coefficients, rhs, im_values, rhs_indices):
            if array.shape != (retained_count,):
                raise ValueError("retained source arrays have inconsistent sizes")
        if count % 2 != 0 or retained_count < 1 or int(self.nvrb) < 1:
            raise ValueError("invalid TORIC source dimensions")
        expected_theta = _TWO_PI * np.arange(count) / count
        if np.max(np.abs(theta - expected_theta)) > 2.0e-13:
            raise ValueError("TORIC antenna theta grid is not uniform")
        if np.any(metric <= 0.0) or not np.isfinite(metric).all():
            raise ValueError("TORIC antenna metric factor must be positive")
        if not np.array_equal(modes, np.arange(modes[0], modes[-1] + 1)):
            raise ValueError("retained TORIC modes must be contiguous")
        if not np.array_equal(im_values, np.arange(1, retained_count + 1)):
            raise ValueError("retained TORIC im values must be 1..nmod")
        expected_indices = 1 + 2 * (1 + (im_values - 1) * int(self.nvrb))
        if not np.array_equal(rhs_indices, expected_indices):
            raise ValueError("TORIC RHS indices do not target iv=2 value rows")
        if _relative_l2(rhs, 1.0j * coefficients) > 2.0e-13:
            raise ValueError("TORIC retained RHS is not i*cjafft")
        if not all(
            np.isfinite(array).all()
            for array in (basis, full_coefficients, coefficients, rhs)
        ):
            raise ValueError("TORIC antenna source contains non-finite values")
        for name, value in (
            ("theta_nodes", theta),
            ("metric_factor_nodes", metric),
            ("local_basis_nodes", basis),
            ("full_modes", full_modes),
            ("full_coefficients", full_coefficients),
            ("retained_modes", modes),
            ("retained_coefficients", coefficients),
            ("retained_rhs", rhs),
            ("retained_im", im_values),
            ("retained_rhs_indices_1based", rhs_indices),
        ):
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        if antenna_rz is not None:
            antenna_rz.setflags(write=False)
            object.__setattr__(self, "antenna_rz_nodes", antenna_rz)

    @classmethod
    def from_audit_files(
        cls,
        modal_csv: str | Path,
        theta_dump: str | Path,
        *,
        nvrb: int = 3,
    ) -> "ToricAntennaSource":
        modal_path = Path(modal_csv)
        theta_path = Path(theta_dump)
        table = np.genfromtxt(modal_path, delimiter=",", names=True, dtype=None,
                              encoding="utf-8")
        theta_table = np.loadtxt(theta_path, comments="#", dtype=float)
        with theta_path.open("r", encoding="ascii") as stream:
            header = "".join(
                line for line in stream if line.lstrip().startswith("#")
            )
        ulengt_match = re.search(
            r"\bulengt\s*=\s*([-+0-9.Ee]+)", header, flags=re.IGNORECASE
        )
        if ulengt_match is None:
            raise ValueError("the TORIC antenna dump does not define ulengt")
        ulengt_cm = float(ulengt_match.group(1))
        if table.ndim == 0:
            table = table.reshape(1)
        if theta_table.ndim != 2 or theta_table.shape[1] != 14:
            raise ValueError("the TORIC antenna geometry-v2 dump needs 14 columns")
        required = {
            "m", "retained", "im", "rhs_index_1based",
            "cjafft_real", "cjafft_imag", "rhs_real", "rhs_imag",
        }
        if table.dtype.names is None or not required.issubset(table.dtype.names):
            raise ValueError("the TORIC antenna modal CSV schema is incomplete")
        keep = np.asarray(table["retained"], dtype=int) == 1
        full_modes = np.asarray(table["m"], dtype=int)
        full_coefficients = (
            np.asarray(table["cjafft_real"], dtype=float)
            + 1.0j * np.asarray(table["cjafft_imag"], dtype=float)
        )
        retained_rhs = (
            np.asarray(table["rhs_real"], dtype=float)[keep]
            + 1.0j * np.asarray(table["rhs_imag"], dtype=float)[keep]
        )
        basis = toric_local_basis(
            theta_table[:, 10], theta_table[:, 11],
            theta_table[:, 12], theta_table[:, 13],
        )
        source = cls(
            theta_nodes=theta_table[:, 1],
            metric_factor_nodes=theta_table[:, 5] * theta_table[:, 6],
            local_basis_nodes=basis,
            full_modes=full_modes,
            full_coefficients=full_coefficients,
            retained_modes=full_modes[keep],
            retained_coefficients=full_coefficients[keep],
            retained_rhs=retained_rhs,
            retained_im=np.asarray(table["im"], dtype=int)[keep],
            retained_rhs_indices_1based=np.asarray(
                table["rhs_index_1based"], dtype=int
            )[keep],
            antenna_rz_nodes=0.01
            * ulengt_cm
            * np.column_stack((theta_table[:, 5], theta_table[:, 9])),
            nvrb=int(nvrb),
        )
        weighted_nodes = theta_table[:, 4]
        if _relative_l2(source.weighted_current(source.theta_nodes, retained=False),
                        weighted_nodes) > 2.0e-13:
            raise ValueError("full TORIC spectrum does not reconstruct the dump")
        return source

    def weighted_current(self, theta: Any, *, retained: bool = True) -> np.ndarray:
        """Return antjy/(trhs*tntovj) using TORIC synthesis convention."""

        modes = self.retained_modes if retained else self.full_modes
        coefficients = (
            self.retained_coefficients if retained else self.full_coefficients
        )
        angle = np.asarray(theta, dtype=float)
        phase = np.exp(1.0j * angle.reshape(-1, 1) * modes.reshape(1, -1))
        values = phase @ coefficients
        values = values.reshape(angle.shape)
        return values.item() if angle.ndim == 0 else values

    def metric_factor(self, theta: Any) -> np.ndarray:
        """Return trhs*tntovj by periodic spectral interpolation."""

        values = _periodic_spectral_values(self.metric_factor_nodes, theta)
        imaginary = float(np.max(np.abs(np.imag(values))))
        scale = max(float(np.max(np.abs(np.real(values)))), 1.0)
        if imaginary > 2.0e-12 * scale:
            raise ValueError("interpolated TORIC metric acquired an imaginary part")
        return np.asarray(np.real(values), dtype=float)

    def eta_current(self, theta: Any, *, retained: bool = True) -> np.ndarray:
        """Return the 1 A/m eta-current envelope represented by the spectrum."""

        return (
            float(self.normalization_ampere_per_metre)
            * self.metric_factor(theta)
            * self.weighted_current(theta, retained=retained)
        )

    def polygon_line_jacobian(self, theta: Any) -> np.ndarray:
        """Return ``ds/dtheta`` on the audited TORIC antenna polygon.

        The strict source-driven benchmark uses the same ``ntt`` vertices as
        the TORIC antenna dump.  On every straight segment its parameter is
        linear in theta, so this quantity cancels MFEM's physical line
        measure without approximating a spectral tangent.
        """

        if self.antenna_rz_nodes is None:
            raise RuntimeError("this TORIC source has no physical antenna trace")
        angle = np.mod(np.asarray(theta, dtype=float), _TWO_PI)
        count = self.antenna_rz_nodes.shape[0]
        dtheta = _TWO_PI / count
        segment = np.floor(angle / dtheta).astype(int) % count
        delta = (
            np.roll(self.antenna_rz_nodes, -1, axis=0)
            - self.antenna_rz_nodes
        )
        values = np.linalg.norm(delta[segment], axis=-1) / dtheta
        if np.any(~np.isfinite(values)) or np.any(values <= 0.0):
            raise RuntimeError("invalid TORIC antenna polygon line Jacobian")
        return values

    def toric_equivalent_eta_current(
        self,
        theta: Any,
        radius_m: Any,
        omega_rad_s: float,
        operator_jacobian_scale: float,
        *,
        retained: bool = True,
        light_speed_m_s: float = _TORIC_C_M_S,
    ) -> np.ndarray:
        """Return the sheet current exactly equivalent to TORIC's modal RHS.

        TORIC inserts ``i*cjafft[m]`` after Fourier analysing
        ``antjy/(trhs*tntovj)``.  The physical Petra-M operator equals the
        normalized TORIC operator multiplied by

        ``epsilon0*omega**2*2*pi/jacobian_scale``

        and TORIC's raw electric unknown converts to V/m with
        ``mu0*omega``.  Therefore the physical fixed-n boundary functional
        is reproduced when

        ``K_eta = (k0**2/jacobian_scale) * weighted_current / (R*ds/dtheta)``.

        This is the algebraically equivalent strict-benchmark source.  It is
        intentionally distinct from :meth:`eta_current`, which interprets
        ``antjy`` directly as a physical current envelope.
        """

        angle = np.asarray(theta, dtype=float)
        radius = np.asarray(radius_m, dtype=float)
        angle, radius = np.broadcast_arrays(angle, radius)
        omega = float(omega_rad_s)
        jacobian_scale = float(operator_jacobian_scale)
        light_speed = float(light_speed_m_s)
        if (
            not np.isfinite(omega)
            or omega <= 0.0
            or not np.isfinite(jacobian_scale)
            or jacobian_scale <= 0.0
            or not np.isfinite(light_speed)
            or light_speed <= 0.0
            or np.any(~np.isfinite(radius))
            or np.any(radius <= 0.0)
        ):
            raise ValueError("invalid TORIC-equivalent source normalization")
        weighted = self.weighted_current(angle, retained=retained)
        line_jacobian = self.polygon_line_jacobian(angle)
        k0 = omega / light_speed
        return (
            float(self.normalization_ampere_per_metre)
            * (k0 * k0 / jacobian_scale)
            * weighted
            / (radius * line_jacobian)
        )

    def local_basis(self, theta: Any) -> np.ndarray:
        """Interpolate Q and re-orthogonalize it to the TORIC orientation."""

        raw = np.real_if_close(
            _periodic_spectral_values(self.local_basis_nodes, theta), tol=1000
        ).astype(float)
        flat = raw.reshape(-1, 3, 3)
        result = np.empty_like(flat)
        for index, matrix in enumerate(flat):
            e_psi = matrix[:, 0] / np.linalg.norm(matrix[:, 0])
            eta_trial = matrix[:, 1] - e_psi * np.dot(e_psi, matrix[:, 1])
            e_eta = eta_trial / np.linalg.norm(eta_trial)
            e_parallel = -np.cross(e_psi, e_eta)
            result[index] = np.column_stack((e_psi, e_eta, e_parallel))
        return result.reshape(raw.shape)

    def antenna_rz(self, theta: Any) -> np.ndarray:
        """Return the real spectral antenna curve in physical ``(R,Z)``."""

        if self.antenna_rz_nodes is None:
            raise RuntimeError("this TORIC source has no physical antenna trace")
        return np.asarray(
            _periodic_spectral_values(self.antenna_rz_nodes, theta),
            dtype=float,
        )

    def theta_from_polygon_rz(self, point_rz: Any) -> np.ndarray:
        """Return the exact piecewise-linear parameter of the antenna mesh.

        The strict benchmark mesh joins the ``ntt`` TORIC antenna nodes with
        straight segments.  This inverse therefore uses the same affine
        parameter on each segment.  Together with
        :meth:`polygon_line_jacobian`, it makes the physical MFEM line
        measure cancel analytically in the mapped modal source.
        """
        if self.antenna_rz_nodes is None:
            raise RuntimeError("this TORIC source has no physical antenna trace")
        points = np.asarray(point_rz, dtype=float)
        if points.shape[-1:] != (2,) or not np.isfinite(points).all():
            raise ValueError("point_rz must end in two finite coordinates")
        shape = points.shape[:-1]
        flat = points.reshape(-1, 2)
        trace = self.antenna_rz_nodes
        delta = np.roll(trace, -1, axis=0) - trace
        length2 = np.sum(delta * delta, axis=1)
        result = np.empty(flat.shape[0], dtype=float)
        dtheta = _TWO_PI / trace.shape[0]
        for point_index, point in enumerate(flat):
            relative = point[None, :] - trace
            fraction = np.clip(
                np.sum(relative * delta, axis=1) / length2, 0.0, 1.0
            )
            projected = trace + fraction[:, None] * delta
            segment = int(np.argmin(np.sum((projected - point) ** 2, axis=1)))
            result[point_index] = (segment + fraction[segment]) * dtheta
        result = np.mod(result.reshape(shape), _TWO_PI)
        return result.item() if result.ndim == 0 else result

    def theta_from_rz(self, point_rz: Any) -> np.ndarray:
        """Project physical ``(R,Z)`` points onto the smooth Fourier trace.

        The polygonal inverse supplies a robust initial guess.  A subsequent
        closest-point refinement is useful when a higher-resolution curved
        boundary represents the real Fourier antenna curve.  The strict
        64-segment TORIC-equivalent source deliberately calls
        :meth:`theta_from_polygon_rz` instead, because its line-Jacobian
        cancellation is defined on that exact polygon.
        """

        if self.antenna_rz_nodes is None:
            raise RuntimeError("this TORIC source has no physical antenna trace")
        points = np.asarray(point_rz, dtype=float)
        if points.shape[-1:] != (2,) or not np.isfinite(points).all():
            raise ValueError("point_rz must end in two finite coordinates")
        shape = points.shape[:-1]
        flat = points.reshape(-1, 2)
        trace = self.antenna_rz_nodes
        dtheta = _TWO_PI / trace.shape[0]
        result = np.asarray(
            self.theta_from_polygon_rz(points), dtype=float
        ).reshape(-1)
        # Refine the polygonal initial guess against the real Fourier curve.
        # A Gauss-Newton closest-point update is exact to first order for
        # points on that curve and avoids a mode-dependent phase error when
        # a higher-resolution MFEM antenna trace is used.
        for _ in range(8):
            curve = np.asarray(
                _periodic_spectral_values(trace, result), dtype=float
            ).reshape(-1, 2)
            tangent = np.asarray(
                _periodic_spectral_values(
                    trace, result, derivative_order=1
                ),
                dtype=float,
            ).reshape(-1, 2)
            denominator = np.sum(tangent * tangent, axis=1)
            if np.any(denominator <= np.finfo(float).tiny):
                raise RuntimeError("antenna spectral tangent vanished")
            step = np.sum((curve - flat) * tangent, axis=1) / denominator
            result = np.mod(
                result - np.clip(step, -0.5 * dtheta, 0.5 * dtheta),
                _TWO_PI,
            )
        result = result.reshape(shape)
        return result.item() if result.ndim == 0 else result

    def current_rphiz(
        self,
        theta: Any,
        *,
        retained: bool = True,
        local_basis: Any | None = None,
    ) -> np.ndarray:
        """Return eta-directed surface current in cylindrical components."""

        angle = np.asarray(theta, dtype=float)
        basis = self.local_basis(angle) if local_basis is None else np.asarray(
            local_basis, dtype=float
        )
        expected = angle.shape + (3, 3)
        if basis.shape != expected:
            raise ValueError(f"local_basis must have shape {expected}")
        eta = basis[..., :, 1]
        return self.eta_current(angle, retained=retained)[..., None] * eta

    def reduced_current(
        self,
        theta: Any,
        radius_m: Any,
        *,
        retained: bool = True,
        local_basis: Any | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the two Petra-M 2.5-D surface-current coefficients.

        ``EM2Da`` represents the physical electric field by

        ``Et=(E_R,E_Z)`` in H(curl) and ``rEf=R*E_phi`` in H1.

        After the toroidal factor has been integrated analytically, the
        physical sheet-current work per radian is therefore

        ``integral_Gamma [conj(Et).(R*J_RZ) + conj(rEf)*J_phi] ds``.

        The returned pair is ``(R*J_RZ, J_phi)``.  The line measure ``ds``
        and the Maxwell factor ``+i*omega`` for ``exp(-i*omega*t)`` are not
        included, so an assembler cannot accidentally apply either twice.
        """

        angle = np.asarray(theta, dtype=float)
        radius = np.asarray(radius_m, dtype=float)
        angle, radius = np.broadcast_arrays(angle, radius)
        if np.any(~np.isfinite(radius)) or np.any(radius <= 0.0):
            raise ValueError("cylindrical radius must be finite and positive")
        current = self.current_rphiz(
            angle, retained=retained, local_basis=local_basis
        )
        poloidal = radius[..., None] * current[..., (0, 2)]
        toroidal = current[..., 1]
        return poloidal, toroidal

    def reduced_weak_source(
        self,
        theta: Any,
        radius_m: Any,
        omega_rad_s: float,
        *,
        retained: bool = True,
        local_basis: Any | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the EM2Da RHS density for an internal current sheet.

        With the convention ``exp(-i*omega*t)``, a physical electric-current
        density enters

        ``curl(mu^-1 curl(E)) - omega^2 epsilon E = +i*omega*J``.

        This method is specifically the *interior delta-sheet* source.  It
        must not be confused with an exterior-boundary ``n cross H`` load,
        whose sign depends on the selected outward normal.
        """

        omega = float(omega_rad_s)
        if not np.isfinite(omega) or omega <= 0.0:
            raise ValueError("omega_rad_s must be finite and positive")
        poloidal, toroidal = self.reduced_current(
            theta,
            radius_m,
            retained=retained,
            local_basis=local_basis,
        )
        factor = 1.0j * omega
        return factor * poloidal, factor * toroidal

    def reduced_toric_weak_source(
        self,
        theta: Any,
        radius_m: Any,
        omega_rad_s: float,
        operator_jacobian_scale: float,
        *,
        retained: bool = True,
        local_basis: Any | None = None,
        light_speed_m_s: float = _TORIC_C_M_S,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the exact physical weak density for TORIC's modal RHS."""

        angle = np.asarray(theta, dtype=float)
        radius = np.asarray(radius_m, dtype=float)
        angle, radius = np.broadcast_arrays(angle, radius)
        basis = self.local_basis(angle) if local_basis is None else np.asarray(
            local_basis, dtype=float
        )
        expected = angle.shape + (3, 3)
        if basis.shape != expected:
            raise ValueError(f"local_basis must have shape {expected}")
        envelope = self.toric_equivalent_eta_current(
            angle,
            radius,
            omega_rad_s,
            operator_jacobian_scale,
            retained=retained,
            light_speed_m_s=light_speed_m_s,
        )
        # ``weighted_current`` intentionally returns a Python scalar for a
        # scalar theta.  Convert it back to a zero-dimensional ndarray so
        # the same broadcasting expression serves MFEM's pointwise scalar
        # coefficient path and vectorized audit paths.
        envelope = np.asarray(envelope, dtype=np.complex128)
        current = envelope[..., None] * basis[..., :, 1]
        poloidal = radius[..., None] * current[..., (0, 2)]
        toroidal = current[..., 1]
        factor = 1.0j * float(omega_rad_s)
        return factor * poloidal, factor * toroidal

    def modal_rhs_vector(self, *, scale: complex = 1.0 + 0.0j) -> np.ndarray:
        """Build the exact TORIC block-row RHS for all retained modes."""

        size = 2 * int(self.nvrb) * self.retained_modes.size
        result = np.zeros(size, dtype=np.complex128)
        result[self.retained_rhs_indices_1based - 1] = complex(scale) * self.retained_rhs
        return result

    @staticmethod
    def power_scale(reference_power: float, target_power: float) -> float:
        """Field/current amplitude scale for a requested positive power."""

        reference = float(reference_power)
        target = float(target_power)
        if not np.isfinite(reference) or not np.isfinite(target):
            raise ValueError("power values must be finite")
        if reference <= 0.0 or target < 0.0:
            raise ValueError("reference power must be positive and target nonnegative")
        return float(np.sqrt(target / reference))


def time_average_source_power_density(
    electric_rphiz: Any,
    current_rphiz: Any,
) -> np.ndarray:
    """Return 0.5*Re(conj(E) dot J) for the exp(-i*omega*t) convention."""

    electric = np.asarray(electric_rphiz, dtype=np.complex128)
    current = np.asarray(current_rphiz, dtype=np.complex128)
    if electric.shape != current.shape or electric.shape[-1] != 3:
        raise ValueError("electric and current arrays must have matching (...,3) shape")
    return 0.5 * np.real(np.sum(np.conjugate(electric) * current, axis=-1))

