"""Poloidal pseudo-spectral dielectric operator used by TORIC.

For ``ibpol=1`` TORIC evaluates the hot dielectric separately for every
trial poloidal Fourier mode.  The resulting response is not multiplication
by one pointwise tensor.  In the local ``(psi, eta, parallel)`` basis it is

    J(theta) = sum_m epsilon(theta, m) E_m exp(i m theta).

This module implements that operation without depending on TORIC or MFEM.
It is the reference numerical kernel for a later matrix-free Petra-M bridge.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _complex_column(data: np.ndarray, real: int, imag: int) -> np.ndarray:
    return np.asarray(data[:, real] + 1.0j * data[:, imag], dtype=np.complex128)


@dataclass(frozen=True)
class ToricPoloidalSpectralKernel:
    """Mode-dependent rectangular operator on one periodic ring.

    ``local_matrices`` has shape ``(nmodes, ntheta, nout, nin)``.  The
    trial-mode index is deliberately the first index: TORIC recomputes the
    material response for every trial poloidal mode before doing its theta
    FFT.  Input and output channel counts may differ.
    """

    theta: np.ndarray
    modes: np.ndarray
    local_matrices: np.ndarray

    def __post_init__(self) -> None:
        theta = np.asarray(self.theta, dtype=float)
        modes = np.asarray(self.modes, dtype=int)
        matrices = np.asarray(self.local_matrices, dtype=np.complex128)
        if theta.ndim != 1 or modes.ndim != 1:
            raise ValueError("theta and modes must be one-dimensional")
        if matrices.ndim != 4 or matrices.shape[:2] != (modes.size, theta.size):
            raise ValueError(
                "local_matrices must have shape "
                f"({modes.size},{theta.size},nout,nin)"
            )
        if matrices.shape[2] < 1 or matrices.shape[3] < 1:
            raise ValueError("spectral kernels need at least one input/output channel")
        if theta.size < 2 or not np.allclose(
            np.diff(theta), 2.0 * np.pi / theta.size, rtol=0.0, atol=2.0e-12
        ):
            raise ValueError("theta must be a uniform periodic grid")
        if abs(theta[0]) > 2.0e-12:
            raise ValueError("theta grid must start at zero")
        if len(set(int(value) for value in modes)) != modes.size:
            raise ValueError("modes must be unique")
        if np.max(abs(modes[:, None] - modes[None, :])) >= theta.size // 2:
            raise ValueError(
                "theta grid cannot represent every retained test-trial mode difference"
            )
        if not np.isfinite(theta).all() or not np.isfinite(matrices).all():
            raise ValueError("spectral kernel data must be finite")
        object.__setattr__(self, "theta", theta)
        object.__setattr__(self, "modes", modes)
        object.__setattr__(self, "local_matrices", matrices)

    @property
    def output_size(self) -> int:
        return int(self.local_matrices.shape[2])

    @property
    def input_size(self) -> int:
        return int(self.local_matrices.shape[3])

    def apply_modal_to_theta(self, modal_field: np.ndarray) -> np.ndarray:
        """Apply every trial-mode matrix and synthesize its theta response."""

        modal_field = np.asarray(modal_field, dtype=np.complex128)
        expected = (self.modes.size, self.input_size)
        if modal_field.shape != expected:
            raise ValueError(f"modal_field must have shape {expected}")
        phase = np.exp(1.0j * np.outer(self.modes, self.theta))
        return np.einsum(
            "mtoi,mi,mt->to", self.local_matrices, modal_field, phase
        )

    def galerkin_matrix(
        self, measure: np.ndarray | float = 1.0, *, toric_sign: bool = False
    ) -> np.ndarray:
        """Return ``(test_mode,out,trial_mode,in)`` Galerkin coefficients."""

        measure_array = np.asarray(measure, dtype=np.complex128)
        if measure_array.ndim == 0:
            measure_array = np.full(self.theta.size, measure_array)
        if measure_array.shape != (self.theta.size,):
            raise ValueError(f"measure must have shape {(self.theta.size,)}")
        if not np.isfinite(measure_array).all():
            raise ValueError("measure must be finite")
        weighted = self.local_matrices * measure_array[None, :, None, None]
        fourier = np.fft.fft(weighted, axis=1) / self.theta.size
        matrix = np.empty(
            (
                self.modes.size,
                self.output_size,
                self.modes.size,
                self.input_size,
            ),
            dtype=np.complex128,
        )
        for test_index, test_mode in enumerate(self.modes):
            for trial_index, trial_mode in enumerate(self.modes):
                harmonic = int(test_mode - trial_mode) % self.theta.size
                matrix[test_index, :, trial_index, :] = fourier[
                    trial_index, harmonic
                ]
        return -matrix if toric_sign else matrix

    def fixed_trial_mode(self, mode: int = 0) -> "ToricPoloidalSpectralKernel":
        """Repeat one trial-mode material response across all trial modes."""

        selected = np.flatnonzero(self.modes == int(mode))
        if selected.size != 1:
            raise ValueError(f"fixed-mode audit requires retained mode {int(mode)}")
        index = int(selected[0])
        matrices = np.repeat(
            self.local_matrices[index:index + 1], self.modes.size, axis=0
        )
        return ToricPoloidalSpectralKernel(self.theta, self.modes, matrices)


@dataclass(frozen=True)
class ToricPoloidalModalKernel:
    """General ring operator already assembled in test/trial modal space.

    ``modal_matrix`` has shape ``(ntest,nout,ntrial,nin)``.  This is needed
    for TORIC's FLR weak form, whose test/trial derivative contraction cannot
    be represented by a pointwise matrix indexed by the trial mode alone.
    """

    theta: np.ndarray
    modes: np.ndarray
    modal_matrix: np.ndarray

    def __post_init__(self) -> None:
        theta = np.asarray(self.theta, dtype=float)
        modes = np.asarray(self.modes, dtype=int)
        matrix = np.asarray(self.modal_matrix, dtype=np.complex128)
        if matrix.ndim != 4 or matrix.shape[0] != modes.size or matrix.shape[2] != modes.size:
            raise ValueError(
                "modal_matrix must have shape (nmodes,nout,nmodes,nin)"
            )
        # Reuse all periodic-grid, aliasing, and finite-data validation.
        ToricPoloidalSpectralKernel(
            theta,
            modes,
            np.zeros(
                (modes.size, theta.size, matrix.shape[1], matrix.shape[3]),
                dtype=np.complex128,
            ),
        )
        if not np.isfinite(matrix).all():
            raise ValueError("modal_matrix contains non-finite values")
        object.__setattr__(self, "theta", theta)
        object.__setattr__(self, "modes", modes)
        object.__setattr__(self, "modal_matrix", matrix)

    @property
    def output_size(self) -> int:
        return int(self.modal_matrix.shape[1])

    @property
    def input_size(self) -> int:
        return int(self.modal_matrix.shape[3])

    def apply_modal(self, modal_field: np.ndarray) -> np.ndarray:
        modal_field = np.asarray(modal_field, dtype=np.complex128)
        expected = (self.modes.size, self.input_size)
        if modal_field.shape != expected:
            raise ValueError(f"modal_field must have shape {expected}")
        return np.einsum("aobj,bj->ao", self.modal_matrix, modal_field)

    def apply_modal_to_theta(self, modal_field: np.ndarray) -> np.ndarray:
        response = self.apply_modal(modal_field)
        phase = np.exp(1.0j * np.outer(self.modes, self.theta))
        return np.einsum("mo,mt->to", response, phase)


@dataclass(frozen=True)
class ToricPoloidalSpectralDielectric:
    """Discrete TORIC dielectric on one flux surface.

    ``epsilon_R/L/P`` have shape ``(nmodes, ntheta)``.  ``theta`` must be a
    uniform grid covering ``[0, 2*pi)`` without a repeated endpoint.  The
    retained trial/test modes must fit without convolution aliasing.
    """

    theta: np.ndarray
    modes: np.ndarray
    epsilon_R: np.ndarray
    epsilon_L: np.ndarray
    epsilon_P: np.ndarray

    def __post_init__(self) -> None:
        theta = np.asarray(self.theta, dtype=float)
        modes = np.asarray(self.modes, dtype=int)
        arrays = tuple(
            np.asarray(value, dtype=np.complex128)
            for value in (self.epsilon_R, self.epsilon_L, self.epsilon_P)
        )
        expected = (modes.size, theta.size)
        if any(value.shape != expected for value in arrays):
            raise ValueError(f"dielectric arrays must have shape {expected}")
        validated = ToricPoloidalSpectralKernel(
            theta,
            modes,
            np.zeros((modes.size, theta.size, 1, 1), dtype=np.complex128),
        )
        if not all(np.isfinite(value).all() for value in arrays):
            raise ValueError("spectral dielectric data must be finite")
        object.__setattr__(self, "theta", validated.theta)
        object.__setattr__(self, "modes", validated.modes)
        object.__setattr__(self, "epsilon_R", arrays[0])
        object.__setattr__(self, "epsilon_L", arrays[1])
        object.__setattr__(self, "epsilon_P", arrays[2])

    @classmethod
    def from_amp_scan(
        cls, root: str | Path, psi: float, modes: np.ndarray | list[int]
    ) -> "ToricPoloidalSpectralDielectric":
        root = Path(root)
        psi_tag = f"{float(psi):.2f}".replace(".", "p")
        mode_array = np.asarray(modes, dtype=int)
        theta = None
        epsilon = {"R": [], "L": [], "P": []}
        for mode in mode_array:
            mode_tag = f"m{-mode}" if mode < 0 else f"p{mode}"
            path = root / f"psi_{psi_tag}_amp_{mode_tag}" / "toric_dieltn_dump.dat"
            data = np.loadtxt(path)
            if data.ndim != 2 or data.shape[1] < 10:
                raise RuntimeError(f"unexpected dielectric dump shape in {path}")
            if theta is None:
                theta = np.asarray(data[:, 1], dtype=float)
            elif not np.allclose(theta, data[:, 1], rtol=0.0, atol=2.0e-13):
                raise RuntimeError(f"inconsistent theta grid in {path}")
            epsilon["R"].append(_complex_column(data, 2, 3))
            epsilon["L"].append(_complex_column(data, 4, 5))
            epsilon["P"].append(_complex_column(data, 6, 7))
        return cls(
            theta=theta,
            modes=mode_array,
            epsilon_R=np.stack(epsilon["R"]),
            epsilon_L=np.stack(epsilon["L"]),
            epsilon_P=np.stack(epsilon["P"]),
        )

    def local_tensors(self) -> np.ndarray:
        """Return ``epsilon(theta,m)`` with shape ``(m,theta,3,3)``."""

        epsilon_s = 0.5 * (self.epsilon_R + self.epsilon_L)
        epsilon_d = 0.5 * (self.epsilon_R - self.epsilon_L)
        result = np.zeros(
            (self.modes.size, self.theta.size, 3, 3), dtype=np.complex128
        )
        result[:, :, 0, 0] = epsilon_s
        result[:, :, 0, 1] = -1.0j * epsilon_d
        result[:, :, 1, 0] = 1.0j * epsilon_d
        result[:, :, 1, 1] = epsilon_s
        result[:, :, 2, 2] = self.epsilon_P
        return result

    @property
    def input_size(self) -> int:
        return 3

    @property
    def output_size(self) -> int:
        return 3

    def as_kernel(self) -> ToricPoloidalSpectralKernel:
        return ToricPoloidalSpectralKernel(
            self.theta, self.modes, self.local_tensors()
        )

    def apply_modal_to_theta(self, modal_field: np.ndarray) -> np.ndarray:
        """Apply the mode-dependent dielectric and synthesize in theta."""

        return self.as_kernel().apply_modal_to_theta(modal_field)

    def galerkin_matrix(
        self, measure: np.ndarray | float = 1.0, *, toric_sign: bool = False
    ) -> np.ndarray:
        """Return the modal Galerkin matrix ``(test,comp,trial,comp)``.

        ``measure`` is TORIC's ``trjac`` when reproducing ``t4_operev``.
        Set ``toric_sign`` for the minus sign with which the dielectric block
        is inserted into TORIC's ``COOP`` matrix.
        """

        return self.as_kernel().galerkin_matrix(
            measure, toric_sign=toric_sign
        )

    def fixed_m0_galerkin_matrix(
        self, measure: np.ndarray | float = 1.0, *, toric_sign: bool = False
    ) -> np.ndarray:
        """Return the incorrect fixed-``m=0`` approximation for auditing."""

        zero = np.flatnonzero(self.modes == 0)
        if zero.size != 1:
            raise ValueError("fixed-m0 audit requires mode zero")
        index = int(zero[0])
        surrogate = ToricPoloidalSpectralDielectric(
            self.theta,
            self.modes,
            np.repeat(self.epsilon_R[index:index + 1], self.modes.size, axis=0),
            np.repeat(self.epsilon_L[index:index + 1], self.modes.size, axis=0),
            np.repeat(self.epsilon_P[index:index + 1], self.modes.size, axis=0),
        )
        return surrogate.galerkin_matrix(measure, toric_sign=toric_sign)


class ToricPoloidalSpectralGalerkinBridge:
    """Matrix-free weak operator for sampled H(curl) trial/test functions.

    Each ring sample array has shape ``(ntheta, 3, ndof)`` and maps global
    finite-element coefficients to local ``(psi, eta, parallel)`` field
    values.  ``weights`` contains the physical quadrature measure, so the
    dielectric kernels passed here must not contain TORIC's ``trjac``.
    """

    def __init__(
        self,
        operators: list[
            ToricPoloidalSpectralKernel
            | ToricPoloidalModalKernel
            | ToricPoloidalSpectralDielectric
        ]
        | tuple[
            ToricPoloidalSpectralKernel
            | ToricPoloidalModalKernel
            | ToricPoloidalSpectralDielectric,
            ...,
        ],
        trial_samples: list[np.ndarray] | tuple[np.ndarray, ...],
        weights: list[np.ndarray] | tuple[np.ndarray, ...],
        *,
        test_samples: list[np.ndarray] | tuple[np.ndarray, ...] | None = None,
        sign: complex = -1.0,
    ) -> None:
        self.operators = tuple(operators)
        self.trial_samples = tuple(
            np.asarray(value, dtype=np.complex128) for value in trial_samples
        )
        self.test_samples = tuple(
            np.asarray(value, dtype=np.complex128)
            for value in (
                trial_samples if test_samples is None else test_samples
            )
        )
        self.weights = tuple(np.asarray(value, dtype=float) for value in weights)
        self.sign = complex(sign)
        count = len(self.operators)
        if not (
            len(self.trial_samples) == len(self.test_samples) == len(self.weights) == count
        ):
            raise ValueError("operators, sample matrices, and weights must have equal length")
        self.trial_size = None
        self.test_size = None
        for operator, trial, test, weight in zip(
            self.operators, self.trial_samples, self.test_samples, self.weights
        ):
            if trial.ndim != 3 or trial.shape[:2] != (
                operator.theta.size, operator.input_size
            ):
                raise ValueError(
                    "trial sample matrix must have shape "
                    "(ntheta,operator.input_size,ndof)"
                )
            if test.ndim != 3 or test.shape[:2] != (
                operator.theta.size, operator.output_size
            ):
                raise ValueError(
                    "test sample matrix must have shape "
                    "(ntheta,operator.output_size,ndof)"
                )
            if weight.shape != (operator.theta.size,):
                raise ValueError("ring weights must have shape (ntheta,)")
            if np.any(weight <= 0.0) or not np.isfinite(weight).all():
                raise ValueError("ring weights must be finite and positive")
            if self.trial_size is None:
                self.trial_size = trial.shape[2]
                self.test_size = test.shape[2]
            elif trial.shape[2] != self.trial_size or test.shape[2] != self.test_size:
                raise ValueError("all rings must use the same global trial/test sizes")
        if count == 0:
            raise ValueError("at least one sampled ring is required")

    @staticmethod
    def _selected_spectrum(
        field_theta: np.ndarray, modes: np.ndarray
    ) -> np.ndarray:
        spectrum = np.fft.fft(field_theta, axis=0) / field_theta.shape[0]
        return np.stack([spectrum[int(mode) % field_theta.shape[0]] for mode in modes])

    def matvec(self, vector: np.ndarray) -> np.ndarray:
        vector = np.asarray(vector, dtype=np.complex128)
        if vector.shape != (self.trial_size,):
            raise ValueError(f"vector must have shape {(self.trial_size,)}")
        result = np.zeros(self.test_size, dtype=np.complex128)
        for operator, trial, test, weight in zip(
            self.operators, self.trial_samples, self.test_samples, self.weights
        ):
            field_theta = np.einsum("tcd,d->tc", trial, vector)
            modal_field = self._selected_spectrum(field_theta, operator.modes)
            response_theta = operator.apply_modal_to_theta(modal_field)
            result += self.sign * np.einsum(
                "tcd,tc,t->d", np.conjugate(test), response_theta, weight
            )
        return result

    def explicit_matrix(self) -> np.ndarray:
        """Materialize the bridge for small verification problems only."""

        # Build the modal trial map once per ring.  The previous reference
        # implementation applied ``matvec`` once per column, which is useful
        # for a tiny unit test but needlessly expensive for a coarse 3-D
        # audit.  This contraction is algebraically the same B^H K B map.
        result = np.zeros((self.test_size, self.trial_size), dtype=np.complex128)
        for operator, trial, test, weight in zip(
            self.operators, self.trial_samples, self.test_samples, self.weights
        ):
            theta = operator.theta
            analysis = np.exp(-1.0j * np.outer(operator.modes, theta)) / theta.size
            modal_trial = np.einsum("mt,tcd->mcd", analysis, trial)
            synthesis = np.exp(1.0j * np.outer(operator.modes, theta))
            if isinstance(operator, ToricPoloidalModalKernel):
                modal_response = np.einsum(
                    "aobi,bid->aod", operator.modal_matrix, modal_trial
                )
                response_theta = np.einsum(
                    "at,aod->tod", synthesis, modal_response
                )
            else:
                # The dielectric facade exposes the same pointwise operator
                # through ``as_kernel()`` but intentionally does not duplicate
                # the kernel's ``local_matrices`` storage.  Keep the fast
                # contraction available for both public operator types.
                local_matrices = (
                    operator.local_matrices
                    if isinstance(operator, ToricPoloidalSpectralKernel)
                    else operator.as_kernel().local_matrices
                )
                mode_response = np.einsum(
                    "mtoi,mid->mtod", local_matrices, modal_trial
                )
                response_theta = np.einsum(
                    "mt,mtod->tod", synthesis, mode_response
                )
            scatter_weights = weight
            # The FE trace at one ring point has a small local support.  Do
            # not contract the zero columns of the materialized sample map.
            # This keeps the explicit reference assembly useful on a coarse
            # 3-D mesh while preserving the same conjugate-transpose scatter.
            for sample_index in range(theta.size):
                active = np.flatnonzero(
                    np.any(np.abs(test[sample_index]) > 1.0e-14, axis=0)
                )
                if active.size == 0:
                    continue
                result[active, :] += self.sign * scatter_weights[sample_index] * (
                    np.conjugate(test[sample_index, :, active])
                    @ response_theta[sample_index]
                )
        return result


__all__ = [
    "ToricPoloidalSpectralKernel",
    "ToricPoloidalModalKernel",
    "ToricPoloidalSpectralDielectric",
    "ToricPoloidalSpectralGalerkinBridge",
]
