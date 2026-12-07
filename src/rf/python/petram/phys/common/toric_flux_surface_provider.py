"""Spatial provider for TORIC flux-surface operator dumps.

The provider turns a set of axisymmetric ``(psi, theta)`` diagnostics into
callables consumed by Petra-M's mixed 3-D FLR assembly.  It does not call
TORIC at quadrature points.  TORIC remains an external oracle that supplies
the tabulated local operator for one fixed toroidal Fourier mode.

The legacy Petra-M keys ``grad_eta`` and ``grad_psi`` are coordinate tangent
vectors ``dx/dtheta`` and ``dx/dpsi``.  Their divergence follows the exact
coordinate identity ``div(dx/dq) = d_q log(J)``.  TORIC's local vector basis
is reconstructed as ``(e_psi, e_eta, e_parallel)`` with

``e_eta = cos(q) e_theta - sin(q) e_phi`` and
``e_parallel = sin(q) e_theta + cos(q) e_phi``.

Only ``psi_min <= psi <= psi_max`` is supported.  In particular, no axis
extension is invented from the first dumped surface.

The raw TORIC energy blocks contain its coordinate integration Jacobian
``trjac``.  This provider removes that factor before returning spatial
coefficient callables because MFEM supplies the physical volume measure.
The returned energy coefficients retain TORIC's dimensionless ``c/omega``
normalization; the EM3D production domain multiplies them by
``+epsilon0*omega**2`` exactly once.  Keeping ``trjac`` here would integrate
the geometry twice.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re
from typing import Any

import numpy as np

from .toric_ttmp_weak_form import (
    toric_mixed_electron_blocks,
    toric_ttmp_blocks,
)


_TWO_PI = 2.0 * np.pi


def _fortran_float(token: str) -> float:
    try:
        return float(token.replace("D", "E").replace("d", "e"))
    except ValueError:
        match = re.fullmatch(
            r"([+-]?(?:\d+(?:\.\d*)?|\.\d+))([+-]\d+)", token
        )
        if match is None:
            raise
        return float(match.group(1) + "e" + match.group(2))


def _data_rows(path: Path) -> np.ndarray:
    rows = []
    with path.open("r", encoding="ascii") as stream:
        for raw in stream:
            if not raw.strip() or raw.lstrip().startswith("#"):
                continue
            rows.append([_fortran_float(token) for token in raw.split()])
    if not rows:
        raise RuntimeError(f"no numeric data in {path}")
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise RuntimeError(f"inconsistent numeric row width in {path}")
    return np.asarray(rows, dtype=float)


def _header_integer(path: Path, name: str) -> int:
    pattern = re.compile(rf"\b{re.escape(name)}\s*=\s*(\d+)")
    with path.open("r", encoding="ascii") as stream:
        for raw in stream:
            match = pattern.search(raw)
            if match:
                return int(match.group(1))
    raise RuntimeError(f"missing {name}=... header in {path}")


def _complex_value(row: np.ndarray) -> complex:
    return complex(float(row[-2]), float(row[-1]))


def _gram_coefficient(
    matrix: np.ndarray, vector: np.ndarray, trjac: float
) -> complex:
    gram = 0.5 * float(trjac) * np.outer(np.conjugate(vector), vector)
    denominator = np.vdot(gram, gram)
    if abs(denominator) <= 1.0e-30:
        raise RuntimeError("cannot recover a coefficient from a zero FLR Gram matrix")
    return complex(np.vdot(gram, matrix) / denominator)


class _RadialFourierInterpolator:
    """Natural cubic interpolation in psi and spectral interpolation in theta."""

    def __init__(self, psi: np.ndarray, theta: np.ndarray, values: np.ndarray):
        self.psi = np.asarray(psi, dtype=float)
        self.theta = np.asarray(theta, dtype=float)
        values = np.asarray(values, dtype=np.complex128)
        if values.shape[:2] != (self.psi.size, self.theta.size):
            raise ValueError("interpolated values must start with (npsi, ntheta)")
        if self.psi.size < 3 or np.any(np.diff(self.psi) <= 0.0):
            raise ValueError("psi nodes must contain at least three increasing values")
        spacing = _TWO_PI / self.theta.size
        expected = self.theta[0] + spacing * np.arange(self.theta.size)
        if np.max(np.abs(self.theta - expected)) > 2.0e-12:
            raise ValueError("theta nodes must be a uniform periodic grid")

        self.theta0 = float(self.theta[0])
        self.modes = np.fft.fftfreq(self.theta.size, d=1.0 / self.theta.size)
        self.coefficients = np.fft.fft(values, axis=1) / self.theta.size
        self.second = self._natural_second_derivatives(self.coefficients)

    def _natural_second_derivatives(self, values: np.ndarray) -> np.ndarray:
        npsi = self.psi.size
        result = np.zeros_like(values)
        h = np.diff(self.psi)
        # The natural-cubic system is tridiagonal.  The previous dense solve
        # was harmless for small diagnostic archives, but its O(npsi**3)
        # factorization became the dominant cost for the 1424-surface,
        # NTT=256 strict benchmark.  A vectorized Thomas solve is algebraically
        # identical and keeps all trailing value dimensions as simultaneous
        # right-hand sides.
        diagonal = 2.0 * (h[:-1] + h[1:])
        reshape = (npsi - 2,) + (1,) * (values.ndim - 1)
        h_left = h[:-1].reshape(reshape)
        h_right = h[1:].reshape(reshape)
        rhs = 6.0 * (
            (values[2:] - values[1:-1]) / h_right
            - (values[1:-1] - values[:-2]) / h_left
        )
        unknowns = npsi - 2
        diagonal = diagonal.copy()
        upper = h[1:-1].copy()
        lower = h[1:-1]
        reduced = rhs.reshape(unknowns, -1).copy()
        for row in range(1, unknowns):
            factor = lower[row - 1] / diagonal[row - 1]
            diagonal[row] -= factor * upper[row - 1]
            reduced[row] -= factor * reduced[row - 1]
        solved = np.empty_like(reduced)
        solved[-1] = reduced[-1] / diagonal[-1]
        for row in range(unknowns - 2, -1, -1):
            solved[row] = (
                reduced[row] - upper[row] * solved[row + 1]
            ) / diagonal[row]
        result[1:-1] = solved.reshape(rhs.shape)
        return result

    def _radial_value(self, psi: float, derivative: int) -> np.ndarray:
        tolerance = 64.0 * np.finfo(float).eps
        if psi < self.psi[0] - tolerance or psi > self.psi[-1] + tolerance:
            raise ValueError(
                f"psi={psi:.16g} lies outside [{self.psi[0]}, {self.psi[-1]}]"
            )
        psi = float(np.clip(psi, self.psi[0], self.psi[-1]))
        index = int(np.searchsorted(self.psi, psi, side="right") - 1)
        index = min(max(index, 0), self.psi.size - 2)
        left = self.psi[index]
        right = self.psi[index + 1]
        h = right - left
        a = (right - psi) / h
        b = (psi - left) / h
        y0 = self.coefficients[index]
        y1 = self.coefficients[index + 1]
        m0 = self.second[index]
        m1 = self.second[index + 1]
        if derivative == 0:
            return (
                a * y0
                + b * y1
                + (h * h / 6.0)
                * ((a**3 - a) * m0 + (b**3 - b) * m1)
            )
        if derivative == 1:
            return (
                (y1 - y0) / h
                + (h / 6.0)
                * ((1.0 - 3.0 * a * a) * m0 + (3.0 * b * b - 1.0) * m1)
            )
        raise ValueError("only first psi derivatives are supported")

    def __call__(
        self, psi: float, theta: float, *, dpsi: int = 0, dtheta: int = 0
    ) -> np.ndarray:
        if dtheta not in (0, 1, 2):
            raise ValueError("only theta derivatives 0, 1, and 2 are supported")
        radial = self._radial_value(float(psi), dpsi)
        phase = np.exp(1.0j * self.modes * (float(theta) - self.theta0))
        if dtheta:
            phase *= (1.0j * self.modes) ** dtheta
        return np.tensordot(phase, radial, axes=(0, 0))


class _RadialHermiteFourierInterpolator(_RadialFourierInterpolator):
    """Quintic Hermite radial interpolation with two endpoint derivatives."""

    def __init__(
        self,
        psi: np.ndarray,
        theta: np.ndarray,
        values: np.ndarray,
        psi_derivatives: np.ndarray,
        psi_second_derivatives: np.ndarray,
    ):
        super().__init__(psi, theta, values)
        derivatives = np.asarray(psi_derivatives, dtype=np.complex128)
        second_derivatives = np.asarray(
            psi_second_derivatives, dtype=np.complex128
        )
        if (
            derivatives.shape != np.asarray(values).shape
            or second_derivatives.shape != derivatives.shape
        ):
            raise ValueError("Hermite derivative data must match the value shape")
        self.psi_derivative_coefficients = (
            np.fft.fft(derivatives, axis=1) / self.theta.size
        )
        self.psi_second_derivative_coefficients = (
            np.fft.fft(second_derivatives, axis=1) / self.theta.size
        )
        endpoint_matrix = np.asarray(
            [[1.0, 1.0, 1.0], [3.0, 4.0, 5.0], [6.0, 12.0, 20.0]]
        )
        polynomials = []
        for index, h in enumerate(np.diff(self.psi)):
            c0 = self.coefficients[index]
            c1 = h * self.psi_derivative_coefficients[index]
            c2 = 0.5 * h * h * self.psi_second_derivative_coefficients[index]
            right_value = self.coefficients[index + 1]
            right_first = h * self.psi_derivative_coefficients[index + 1]
            right_second = h * h * self.psi_second_derivative_coefficients[index + 1]
            rhs = np.stack(
                (
                    right_value - c0 - c1 - c2,
                    right_first - c1 - 2.0 * c2,
                    right_second - 2.0 * c2,
                ),
                axis=0,
            )
            tail = np.linalg.solve(endpoint_matrix, rhs.reshape(3, -1)).reshape(
                rhs.shape
            )
            polynomials.append(np.stack((c0, c1, c2, *tail), axis=0))
        self.polynomials = np.stack(polynomials, axis=0)

    def _radial_value(self, psi: float, derivative: int) -> np.ndarray:
        tolerance = 64.0 * np.finfo(float).eps
        if psi < self.psi[0] - tolerance or psi > self.psi[-1] + tolerance:
            raise ValueError(
                f"psi={psi:.16g} lies outside [{self.psi[0]}, {self.psi[-1]}]"
            )
        psi = float(np.clip(psi, self.psi[0], self.psi[-1]))
        index = int(np.searchsorted(self.psi, psi, side="right") - 1)
        index = min(max(index, 0), self.psi.size - 2)
        h = self.psi[index + 1] - self.psi[index]
        t = (psi - self.psi[index]) / h
        coefficients = self.polynomials[index]
        if derivative in (0, 1, 2):
            result = np.zeros_like(coefficients[0])
            for power in range(derivative, 6):
                factor = 1.0
                for offset in range(derivative):
                    factor *= power - offset
                result += (
                    factor
                    * coefficients[power]
                    * t ** (power - derivative)
                    / h**derivative
                )
            return result
        raise ValueError("only psi derivatives 0, 1, and 2 are supported")


class TORICFluxSurfaceProvider:
    """Interpolate TORIC ITER2T dumps and expose Petra-M operator callables."""

    required_files = (
        "toric_rotdiv_dump.dat",
        "toric_dieltn_dump.dat",
        "toric_flr_dump.dat",
        "toric_ttmp_raw_dump.dat",
        "toric_mixed_raw_dump.dat",
        "torica.inp",
    )

    def __init__(self, run_root: str | Path):
        self.run_root = Path(run_root).resolve()
        self.psi_nodes, directories = self._read_surface_index()
        surfaces = [self._load_surface(self.run_root / name) for name in directories]
        self.theta_nodes = surfaces[0].pop("theta")
        for surface in surfaces[1:]:
            theta = surface.pop("theta")
            if not np.allclose(theta, self.theta_nodes, rtol=0.0, atol=2.0e-13):
                raise RuntimeError("TORIC surfaces do not share one theta grid")
        names = tuple(surfaces[0])
        if any(tuple(surface) != names for surface in surfaces):
            raise RuntimeError("TORIC surfaces do not contain the same arrays")
        self.node_arrays = {
            name: np.stack([surface[name] for surface in surfaces], axis=0)
            for name in names
        }
        self._interpolators = {
            name: _RadialFourierInterpolator(
                self.psi_nodes, self.theta_nodes, values
            )
            for name, values in self.node_arrays.items()
        }
        self._interpolators["R"] = _RadialHermiteFourierInterpolator(
            self.psi_nodes,
            self.theta_nodes,
            self.node_arrays["R"],
            self.node_arrays["Rpsi"],
            self.node_arrays["Rpsipsi"],
        )
        self._interpolators["Z"] = _RadialHermiteFourierInterpolator(
            self.psi_nodes,
            self.theta_nodes,
            self.node_arrays["Z"],
            self.node_arrays["Zpsi"],
            self.node_arrays["Zpsipsi"],
        )
        r = self.node_arrays["R"]
        j_rz = (
            self.node_arrays["Rpsi"] * self.node_arrays["Ztheta"]
            - self.node_arrays["Zpsi"] * self.node_arrays["Rtheta"]
        )
        geometric_jacobian = r * j_rz
        ratio = self.node_arrays["trjac"] / geometric_jacobian
        self.jacobian_scale = float(np.median(ratio))
        scale_error = np.max(np.abs(ratio / self.jacobian_scale - 1.0))
        if scale_error > 2.0e-12:
            raise RuntimeError(
                "TORIC trjac is inconsistent with the dumped physical geometry: "
                f"relative spread={scale_error}"
            )
        self.toroidal_mode = self._read_toroidal_mode(
            self.run_root / directories[0] / "torica.inp"
        )
        for directory in directories[1:]:
            mode = self._read_toroidal_mode(self.run_root / directory / "torica.inp")
            if mode != self.toroidal_mode:
                raise RuntimeError("TORIC surfaces use inconsistent nphi values")

    @property
    def psi_min(self) -> float:
        return float(self.psi_nodes[0])

    @property
    def psi_max(self) -> float:
        return float(self.psi_nodes[-1])

    def _read_surface_index(self) -> tuple[np.ndarray, list[str]]:
        path = self.run_root / "surfaces.tsv"
        rows = []
        with path.open("r", encoding="ascii") as stream:
            header = next(stream, "").strip().split("\t")
            if header[:2] != ["psi", "directory"]:
                raise RuntimeError(f"unexpected surface index header in {path}")
            for raw in stream:
                if raw.strip():
                    fields = raw.rstrip().split("\t")
                    rows.append((float(fields[0]), fields[1]))
        if len(rows) < 3:
            raise RuntimeError("at least three TORIC surfaces are required")
        psi = np.asarray([row[0] for row in rows], dtype=float)
        if np.any(np.diff(psi) <= 0.0):
            raise RuntimeError("surfaces.tsv must be ordered by increasing psi")
        return psi, [row[1] for row in rows]

    @staticmethod
    def _read_toroidal_mode(path: Path) -> int:
        pattern = re.compile(r"\bnphi\s*=\s*([-+]?\d+)", re.IGNORECASE)
        with path.open("r", encoding="ascii") as stream:
            for raw in stream:
                match = pattern.search(raw)
                if match:
                    return int(match.group(1))
        raise RuntimeError(f"missing nphi in {path}")

    def _load_surface(self, directory: Path) -> dict[str, np.ndarray]:
        missing = [name for name in self.required_files if not (directory / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"missing files in {directory}: " + ", ".join(missing)
            )
        rot_path = directory / "toric_rotdiv_dump.dat"
        ntheta = _header_integer(rot_path, "ntt")
        corote = np.zeros((ntheta, 3, 3, 3), dtype=np.complex128)
        ctjflr = np.zeros((ntheta, 2, 3), dtype=np.complex128)
        scalars = np.zeros((ntheta, 24), dtype=float)
        maximum_scalar = 0
        for row in _data_rows(rot_path):
            block, it, a, b, c = (int(value) for value in row[:5])
            value = _complex_value(row)
            if block == 1:
                corote[it - 1, a - 1, b - 1, c - 1] = value
            elif block == 3:
                ctjflr[it - 1, a - 1, b - 1] = value
            elif block == 4:
                maximum_scalar = max(maximum_scalar, a)
                scalars[it - 1, a - 1] = value.real
        if maximum_scalar < 24:
            raise RuntimeError(
                f"{rot_path} lacks the v5 metric derivatives (scalar 13..24)"
            )

        celdbw = np.zeros(ntheta, dtype=np.complex128)
        clb = np.zeros((ntheta, 3, 3), dtype=np.complex128)
        crh = np.zeros_like(clb)
        for row in _data_rows(directory / "toric_flr_dump.dat"):
            block, it, ir, jr = (int(value) for value in row[:4])
            value = _complex_value(row)
            if block == 1:
                celdbw[it - 1] = value
            elif block == 2:
                clb[it - 1, ir - 1, jr - 1] = value
            elif block == 3:
                crh[it - 1, ir - 1, jr - 1] = value

        epsilon_r = np.zeros(ntheta, dtype=np.complex128)
        epsilon_l = np.zeros(ntheta, dtype=np.complex128)
        epsilon_p = np.zeros(ntheta, dtype=np.complex128)
        rho = np.zeros(ntheta, dtype=np.complex128)
        dieltn = _data_rows(directory / "toric_dieltn_dump.dat")
        if dieltn.shape[0] != ntheta or dieltn.shape[1] < 10:
            raise RuntimeError(f"unexpected dielectric dump shape {dieltn.shape}")
        for row in dieltn:
            index = int(row[0]) - 1
            epsilon_r[index] = complex(row[2], row[3])
            epsilon_l[index] = complex(row[4], row[5])
            epsilon_p[index] = complex(row[6], row[7])
            rho[index] = complex(row[8], row[9])

        lambda_i = np.zeros(ntheta, dtype=np.complex128)
        rho_gram = np.zeros(ntheta, dtype=np.complex128)
        for it in range(ntheta):
            lambda_i[it] = (
                _gram_coefficient(clb[it], ctjflr[it, 0], scalars[it, 0])
                - celdbw[it]
            )
            rho_gram[it] = (
                _gram_coefficient(crh[it], ctjflr[it, 1], scalars[it, 0])
                - celdbw[it]
            )
        rho_error = np.max(
            np.abs(rho_gram - rho) / np.maximum(np.abs(rho), 1.0e-30)
        )
        if rho_error > 2.0e-10:
            raise RuntimeError(f"rho Gram recovery failed in {directory}: {rho_error}")

        clbe = np.zeros(ntheta, dtype=np.complex128)
        for row in _data_rows(directory / "toric_ttmp_raw_dump.dat"):
            if int(row[0]) == 1:
                clbe[int(row[1]) - 1] = _complex_value(row)
        cxie = np.zeros(ntheta, dtype=np.complex128)
        for row in _data_rows(directory / "toric_mixed_raw_dump.dat"):
            if int(row[0]) == 1:
                cxie[int(row[1]) - 1] = _complex_value(row)

        arrays = {
            "corote": corote,
            "ctjflr": ctjflr,
            "trjac": scalars[:, 0],
            "tntovj": scalars[:, 1],
            "tgnsq": scalars[:, 2],
            "aketam": scalars[:, 3],
            "aketan": scalars[:, 4],
            "akparm": scalars[:, 5],
            "akparn": scalars[:, 6],
            "tsinq": scalars[:, 7],
            "tcosq": scalars[:, 8],
            "R": scalars[:, 9],
            "Z": scalars[:, 10],
            "theta": scalars[:, 11],
            "Rpsi": scalars[:, 12],
            "Zpsi": scalars[:, 13],
            "Rtheta": scalars[:, 14],
            "Ztheta": scalars[:, 15],
            "div_dx_dpsi": scalars[:, 16],
            "div_dx_dtheta": scalars[:, 17],
            "Rpsipsi": scalars[:, 18],
            "Zpsipsi": scalars[:, 19],
            "Rpsitheta": scalars[:, 20],
            "Zpsitheta": scalars[:, 21],
            "Rthetatheta": scalars[:, 22],
            "Zthetatheta": scalars[:, 23],
            "celdbw": celdbw,
            "epsilon_R": epsilon_r,
            "epsilon_L": epsilon_l,
            "epsilon_P": epsilon_p,
            "lambda_i": lambda_i,
            "rho": rho,
            "clbe": clbe,
            "cxie": cxie,
        }
        if not all(np.isfinite(value).all() for value in arrays.values()):
            raise RuntimeError(f"non-finite TORIC data in {directory}")
        if np.min(arrays["trjac"]) <= 0.0:
            raise RuntimeError(f"non-positive TORIC Jacobian in {directory}")
        return arrays

    def value(
        self,
        name: str,
        psi: float,
        theta: float,
        *,
        dpsi: int = 0,
        dtheta: int = 0,
    ) -> np.ndarray:
        try:
            interpolator = self._interpolators[name]
        except KeyError as exc:
            raise KeyError(f"unknown TORIC field {name!r}") from exc
        return interpolator(psi, theta, dpsi=dpsi, dtheta=dtheta)

    def cylindrical_to_flux(
        self,
        radius: float,
        z: float,
        *,
        initial: tuple[float, float] | None = None,
        tolerance: float = 2.0e-12,
        max_iterations: int = 24,
    ) -> tuple[float, float, float, int]:
        """Return ``(psi, theta, residual_m, iterations)`` by Newton inversion."""

        target = np.asarray([radius, z], dtype=float)
        if initial is None:
            rnodes = self.node_arrays["R"]
            znodes = self.node_arrays["Z"]
            index = np.unravel_index(
                np.argmin((rnodes - radius) ** 2 + (znodes - z) ** 2),
                rnodes.shape,
            )
            psi = float(self.psi_nodes[index[0]])
            theta = float(self.theta_nodes[index[1]])
        else:
            psi, theta = (float(initial[0]), float(initial[1]))
        theta %= _TWO_PI

        for iteration in range(max_iterations + 1):
            current = np.asarray(
                [
                    self.value("R", psi, theta).real,
                    self.value("Z", psi, theta).real,
                ]
            )
            residual_vector = current - target
            residual = float(np.linalg.norm(residual_vector))
            if residual <= tolerance:
                return psi, theta, residual, iteration
            if iteration == max_iterations:
                break
            jacobian = np.asarray(
                [
                    [
                        self.value("R", psi, theta, dpsi=1).real,
                        self.value("R", psi, theta, dtheta=1).real,
                    ],
                    [
                        self.value("Z", psi, theta, dpsi=1).real,
                        self.value("Z", psi, theta, dtheta=1).real,
                    ],
                ]
            )
            if abs(np.linalg.det(jacobian)) <= 1.0e-14:
                raise RuntimeError("singular R-Z to (psi,theta) Newton Jacobian")
            step = np.linalg.solve(jacobian, residual_vector)
            accepted = False
            damping = 1.0
            for _ in range(14):
                trial_psi = float(np.clip(psi - damping * step[0], self.psi_min, self.psi_max))
                trial_theta = float((theta - damping * step[1]) % _TWO_PI)
                trial = np.asarray(
                    [
                        self.value("R", trial_psi, trial_theta).real,
                        self.value("Z", trial_psi, trial_theta).real,
                    ]
                )
                if np.linalg.norm(trial - target) < residual:
                    psi, theta = trial_psi, trial_theta
                    accepted = True
                    break
                damping *= 0.5
            if not accepted:
                break
        raise ValueError(
            f"point (R={radius:.8g}, Z={z:.8g}) is outside the mapped annulus "
            f"or Newton inversion stalled; residual={residual:.3e} m"
        )

    def flux_coordinates(self, point: Any) -> tuple[float, float, float]:
        x, y, z = np.asarray(point, dtype=float).reshape(3)
        radius = float(np.hypot(x, y))
        psi, theta, _, _ = self.cylindrical_to_flux(radius, z)
        return psi, theta, float(np.arctan2(y, x))

    def geometry_at_flux(self, psi: float, theta: float, phi: float) -> dict[str, np.ndarray | float]:
        cosine = float(np.cos(phi))
        sine = float(np.sin(phi))
        radius = float(self.value("R", psi, theta).real)
        r_psi = float(self.value("R", psi, theta, dpsi=1).real)
        z_psi = float(self.value("Z", psi, theta, dpsi=1).real)
        r_theta = float(self.value("R", psi, theta, dtheta=1).real)
        z_theta = float(self.value("Z", psi, theta, dtheta=1).real)
        r_psipsi = float(self.value("R", psi, theta, dpsi=2).real)
        z_psipsi = float(self.value("Z", psi, theta, dpsi=2).real)
        r_psitheta = float(
            self.value("R", psi, theta, dpsi=1, dtheta=1).real
        )
        z_psitheta = float(
            self.value("Z", psi, theta, dpsi=1, dtheta=1).real
        )
        r_thetatheta = float(self.value("R", psi, theta, dtheta=2).real)
        z_thetatheta = float(self.value("Z", psi, theta, dtheta=2).real)
        tangent_theta = np.asarray(
            [r_theta * cosine, r_theta * sine, z_theta], dtype=float
        )
        tangent_psi = np.asarray(
            [r_psi * cosine, r_psi * sine, z_psi], dtype=float
        )
        norm_theta = float(np.hypot(r_theta, z_theta))
        jacobian_rz = r_psi * z_theta - z_psi * r_theta
        if norm_theta <= 1.0e-14 or jacobian_rz <= 0.0:
            raise RuntimeError("invalid interpolated flux-surface orientation")
        e_theta = tangent_theta / norm_theta
        e_psi = np.asarray(
            [z_theta * cosine, z_theta * sine, -r_theta], dtype=float
        ) / norm_theta
        e_phi = np.asarray([-sine, cosine, 0.0], dtype=float)
        sin_q = float(self.value("tsinq", psi, theta).real)
        cos_q = float(self.value("tcosq", psi, theta).real)
        pitch_norm = float(np.hypot(sin_q, cos_q))
        if pitch_norm <= 1.0e-14:
            raise RuntimeError("invalid interpolated magnetic pitch")
        sin_q /= pitch_norm
        cos_q /= pitch_norm
        e_eta = cos_q * e_theta - sin_q * e_phi
        e_parallel = sin_q * e_theta + cos_q * e_phi
        Q = np.column_stack((e_psi, e_eta, e_parallel))
        if np.linalg.norm(Q.T @ Q - np.eye(3)) > 2.0e-10:
            raise RuntimeError("reconstructed TORIC local basis is not orthonormal")
        jacobian_rz_psi = (
            r_psipsi * z_theta
            + r_psi * z_psitheta
            - z_psipsi * r_theta
            - z_psi * r_psitheta
        )
        jacobian_rz_theta = (
            r_psitheta * z_theta
            + r_psi * z_thetatheta
            - z_psitheta * r_theta
            - z_psi * r_thetatheta
        )
        trjac = self.jacobian_scale * radius * jacobian_rz
        if trjac <= 0.0:
            raise RuntimeError("interpolated TORIC Jacobian is not positive")
        return {
            "dx_deta": tangent_theta,
            "dx_dpsi": tangent_psi,
            "div_dx_deta": float(
                r_theta / radius + jacobian_rz_theta / jacobian_rz
            ),
            "div_dx_dpsi": float(
                r_psi / radius + jacobian_rz_psi / jacobian_rz
            ),
            "Q": Q,
            "e_theta": e_theta,
            "e_phi": e_phi,
            "e_parallel": e_parallel,
            "jacobian_rz": float(jacobian_rz),
            "trjac": trjac,
        }

    @staticmethod
    def _mapped_ctj(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Map circular components after removing TORIC's weak-form measure."""

        circular = (
            np.asarray([1.0, 1.0j, 0.0], dtype=np.complex128),
            np.asarray([1.0, -1.0j, 0.0], dtype=np.complex128),
        )
        result = []
        for polarization in range(2):
            mapped = np.zeros((3, 3, 3), dtype=np.complex128)
            for channel in range(3):
                mapped[0, :, channel] = (
                    raw[polarization, channel] * circular[polarization]
                )
            result.append(mapped)
        return result[0], result[1]

    def operator_state_at_flux(self, psi: float, theta: float, phi: float) -> dict[str, Any]:
        geometry = self.geometry_at_flux(psi, theta, phi)
        trjac = float(geometry["trjac"])
        Q = np.asarray(geometry["Q"])
        raw_ctj = np.asarray(self.value("ctjflr", psi, theta))
        ctj_plus, ctj_minus = self._mapped_ctj(raw_ctj)
        corote = np.asarray(self.value("corote", psi, theta))[2, :2, :]
        clbe = complex(self.value("clbe", psi, theta))
        cxie = complex(self.value("cxie", psi, theta))
        akparn = complex(self.value("akparn", psi, theta))
        akparm = complex(self.value("akparm", psi, theta))
        epsilon_r = complex(self.value("epsilon_R", psi, theta))
        epsilon_l = complex(self.value("epsilon_L", psi, theta))
        epsilon_p = complex(self.value("epsilon_P", psi, theta))
        epsilon_s = 0.5 * (epsilon_r + epsilon_l)
        epsilon_d = 0.5 * (epsilon_r - epsilon_l)
        local_dielectric = np.asarray(
            [
                [epsilon_s, -1.0j * epsilon_d, 0.0j],
                [1.0j * epsilon_d, epsilon_s, 0.0j],
                [0.0j, 0.0j, epsilon_p],
            ],
            dtype=np.complex128,
        )
        physical_dielectric = Q @ local_dielectric @ Q.T
        return {
            **geometry,
            "psi": float(psi),
            "theta": float(theta % _TWO_PI),
            "phi": float(phi),
            "raw_ctjflr": raw_ctj,
            "corote_parallel": corote,
            "ctj_plus": ctj_plus,
            "ctj_minus": ctj_minus,
            "rho": complex(self.value("rho", psi, theta)),
            "lambda_i": complex(self.value("lambda_i", psi, theta)),
            "celdbw": complex(self.value("celdbw", psi, theta)),
            "clbe": clbe,
            "cxie": cxie,
            "akparn": akparn,
            "akparm": akparm,
            "epsilon_R": epsilon_r,
            "epsilon_L": epsilon_l,
            "epsilon_S": epsilon_s,
            "epsilon_D": epsilon_d,
            "epsilon_P": epsilon_p,
            "local_dielectric": local_dielectric,
            "physical_dielectric": physical_dielectric,
            # The helper mirrors the literal TORIC coordinate weak form.
            # Passing one removes its explicit trjac because MFEM integrates
            # these returned physical coefficients with dV.
            "ttmp_blocks": toric_ttmp_blocks(corote, clbe, 1.0, Q=Q),
            "mixed_electron_blocks": toric_mixed_electron_blocks(
                corote, cxie, akparn, akparm, 1.0, Q=Q
            ),
        }

    @lru_cache(maxsize=131072)
    def _geometry_state_xyz(self, x: float, y: float, z: float) -> dict[str, Any]:
        """Return cached geometry without constructing any hot coefficients."""

        psi, theta, phi = self.flux_coordinates((x, y, z))
        return {
            **self.geometry_at_flux(psi, theta, phi),
            "psi": float(psi),
            "theta": float(theta % _TWO_PI),
            "phi": float(phi),
        }

    def geometry_state(self, point: Any) -> dict[str, Any]:
        """Return the cached flux coordinates, metric, and local basis."""

        x, y, z = (float(value) for value in np.asarray(point).reshape(3))
        return self._geometry_state_xyz(x, y, z)

    @lru_cache(maxsize=32768)
    def _operator_state_xyz(self, x: float, y: float, z: float) -> dict[str, Any]:
        psi, theta, phi = self.flux_coordinates((x, y, z))
        return self.operator_state_at_flux(psi, theta, phi)

    def operator_state(self, point: Any) -> dict[str, Any]:
        x, y, z = (float(value) for value in np.asarray(point).reshape(3))
        return self._operator_state_xyz(x, y, z)

    def make_mixed_operator(self, *, toroidal_mode: int) -> dict[str, Any]:
        """Return callables accepted by ``set_toric_flr_operator``.

        The dump contains the fixed TORIC ``nphi`` contribution in
        ``corote``, ``ctjflr`` and ``akparn``.  Requiring the caller to name
        that mode prevents accidental use as an arbitrary-phi 3-D material.
        """

        if int(toroidal_mode) != self.toroidal_mode:
            raise ValueError(
                f"dump is specific to nphi={self.toroidal_mode}, not {toroidal_mode}"
            )

        def field(name: str):
            return lambda point: self.operator_state(point)[name]

        def geometry_field(name: str):
            return lambda point: self.geometry_state(point)[name]

        ttmp_blocks = {
            (i, j): (lambda point, i=i, j=j: self.operator_state(point)["ttmp_blocks"][(i, j)])
            for i in range(7)
            for j in range(7)
        }
        mixed_blocks = {
            (i, j): (
                lambda point, i=i, j=j: self.operator_state(point)[
                    "mixed_electron_blocks"
                ][(i, j)]
            )
            for i in range(7)
            for j in range(7)
        }
        return {
            "ctj_plus": field("ctj_plus"),
            "ctj_minus": field("ctj_minus"),
            "Q": geometry_field("Q"),
            "grad_eta": geometry_field("dx_deta"),
            "grad_psi": geometry_field("dx_dpsi"),
            "div_grad_eta": geometry_field("div_dx_deta"),
            "div_grad_psi": geometry_field("div_dx_dpsi"),
            "rho": field("rho"),
            "lambda_i": field("lambda_i"),
            "celdbw": field("celdbw"),
            "ttmp_blocks": ttmp_blocks,
            "mixed_electron_blocks": mixed_blocks,
            "auxiliary_basis": geometry_field("Q"),
            "differentiate_projected_field": True,
            "eta_derivative_factor": -1.0j,
            "cylindrical_measure": False,
        }

    def make_local_tensor_provider(self, *, toroidal_mode: int):
        """Return the spatial zero-order TORIC dielectric for one dump mode."""

        if int(toroidal_mode) != self.toroidal_mode:
            raise ValueError(
                f"dump is specific to nphi={self.toroidal_mode}, not {toroidal_mode}"
            )
        return lambda point: self.operator_state(point)["physical_dielectric"]


__all__ = ["TORICFluxSurfaceProvider"]
