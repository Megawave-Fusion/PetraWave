"""Exact cubic-Hermite TORIC field degrees of freedom.

The standard TORIC ``fort.21`` file contains field values on radial nodes but
does not contain the independent radial-derivative degrees of freedom used by
TORIC's cubic-Hermite discretization.  A strict field-equation benchmark must
not reconstruct those derivatives with an unrelated spline.  This module
reads the opt-in diagnostic dump produced by the benchmark-only TORIC build
and evaluates the exact TORIC finite-element field inside every radial cell.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
from typing import Any

import numpy as np


_HEADER = re.compile(
    r"nptpsi=\s*(?P<nptpsi>\d+)\s+nmod=\s*(?P<nmod>\d+)\s+"
    r"nvrb=\s*(?P<nvrb>\d+)\s+zenorm=\s*(?P<zenorm>[-+0-9.Ee]+)"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_toric_field_dof_dump(path: str | Path) -> dict[str, Any]:
    """Read and validate a ``toric_field_dofs_dump.dat`` file."""

    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="ascii") as stream:
        header_lines = [next(stream).rstrip("\n") for _ in range(4)]
    match = _HEADER.search(header_lines[1])
    if match is None:
        raise ValueError(f"invalid TORIC field-DOF header in {path}")
    npsi = int(match.group("nptpsi"))
    nmodes = int(match.group("nmod"))
    ncomponents = int(match.group("nvrb"))
    zenorm = float(match.group("zenorm"))
    rows = np.loadtxt(path, comments="#", dtype=float)
    expected_rows = npsi * nmodes * ncomponents
    if rows.shape != (expected_rows, 13):
        raise ValueError(
            f"field-DOF table has shape {rows.shape}, expected "
            f"({expected_rows}, 13)"
        )
    table = rows.reshape(npsi, nmodes, ncomponents, 13)
    ipsi = table[:, :, :, 0].astype(int)
    imode = table[:, :, :, 1].astype(int)
    modes = table[0, :, 0, 2].astype(int)
    components = table[:, :, :, 3].astype(int)
    if not np.all(ipsi == np.arange(1, npsi + 1)[:, None, None]):
        raise ValueError("noncanonical radial-index ordering in field-DOF dump")
    if not np.all(imode == np.arange(1, nmodes + 1)[None, :, None]):
        raise ValueError("noncanonical mode-index ordering in field-DOF dump")
    if not np.all(
        components == np.arange(1, ncomponents + 1)[None, None, :]
    ):
        raise ValueError("noncanonical component ordering in field-DOF dump")
    if not np.array_equal(modes, np.arange(modes[0], modes[0] + nmodes)):
        raise ValueError("TORIC field modes are not contiguous")

    psi_table = table[:, :, :, 4]
    psi = psi_table[:, 0, 0]
    # TORIC deliberately duplicates the antenna interface so that the field
    # may jump across the current sheet.  The mesh is therefore
    # nondecreasing, not globally strictly increasing.
    if np.any(np.diff(psi) < 0.0) or not np.allclose(
        psi_table, psi[:, None, None], rtol=0.0, atol=2.0e-15
    ):
        raise ValueError("invalid or inconsistent radial mesh in field-DOF dump")

    raw_value = table[:, :, :, 5] + 1.0j * table[:, :, :, 6]
    raw_derivative = table[:, :, :, 7] + 1.0j * table[:, :, :, 8]
    value = table[:, :, :, 9] + 1.0j * table[:, :, :, 10]
    derivative = table[:, :, :, 11] + 1.0j * table[:, :, :, 12]
    value_scale_error = np.linalg.norm(value - zenorm * raw_value) / max(
        np.linalg.norm(value), np.finfo(float).tiny
    )
    derivative_scale_error = np.linalg.norm(
        derivative - zenorm * raw_derivative
    ) / max(np.linalg.norm(derivative), np.finfo(float).tiny)
    if value_scale_error > 5.0e-15 or derivative_scale_error > 5.0e-15:
        raise ValueError("normalized field columns do not equal zenorm times raw DOFs")
    if not all(
        np.isfinite(array).all()
        for array in (psi, raw_value, raw_derivative, value, derivative)
    ):
        raise ValueError("field-DOF dump contains non-finite values")
    return {
        "path": path,
        "sha256": _sha256(path),
        "zenorm": zenorm,
        "psi": psi,
        "modes": modes,
        "raw_value": raw_value,
        "raw_derivative": raw_derivative,
        "value": value,
        "derivative": derivative,
        "normalization_value_relative_error": float(value_scale_error),
        "normalization_derivative_relative_error": float(
            derivative_scale_error
        ),
    }


class TORICFieldDOFProvider:
    """Evaluate TORIC's solved cubic-Hermite modal field exactly."""

    def __init__(
        self,
        path: str | Path,
        geometry: Any,
        *,
        complex_scale: complex = 1.0,
        use_full_radial_span: bool = False,
    ) -> None:
        data = read_toric_field_dof_dump(path)
        self.path = data["path"]
        self.sha256 = data["sha256"]
        self.zenorm = data["zenorm"]
        self.full_psi_nodes = data["psi"]
        self.modes = data["modes"]
        self.full_modal_node_values = data["value"]
        self.full_modal_node_derivatives = data["derivative"]
        self.normalization_value_relative_error = data[
            "normalization_value_relative_error"
        ]
        self.normalization_derivative_relative_error = data[
            "normalization_derivative_relative_error"
        ]
        self.geometry = geometry
        self.frequency_hz = float(geometry.frequency_hz)
        self.toroidal_mode = int(geometry.toroidal_mode)
        self.complex_scale = complex(complex_scale)
        self.use_full_radial_span = bool(use_full_radial_span)
        tolerance = 64.0 * np.finfo(float).eps
        if self.use_full_radial_span:
            first = 0
            stop = int(self.full_psi_nodes.size)
        else:
            first = int(
                np.searchsorted(
                    self.full_psi_nodes, geometry.psi_min, side="left"
                )
            )
            if first >= self.full_psi_nodes.size or not np.isclose(
                self.full_psi_nodes[first],
                geometry.psi_min,
                rtol=0.0,
                atol=tolerance * max(1.0, abs(geometry.psi_min)),
            ):
                first = max(first - 1, 0)
            stop = int(
                np.searchsorted(
                    self.full_psi_nodes, geometry.psi_max, side="left"
                )
            ) + 1
        self.reference_indices = np.arange(first, stop, dtype=int)
        self.psi_nodes = self.full_psi_nodes[self.reference_indices]
        self.modal_node_values = self.full_modal_node_values[
            self.reference_indices
        ]
        self.modal_node_derivatives = self.full_modal_node_derivatives[
            self.reference_indices
        ]
        differences = np.diff(self.psi_nodes)
        invalid_radial_span = (
            np.any(differences < 0.0)
            if self.use_full_radial_span
            else np.any(differences <= 0.0)
        )
        if self.psi_nodes.size < 2 or invalid_radial_span:
            raise ValueError(
                "no valid TORIC field-DOF span covers the requested domain"
            )
        if not np.array_equal(self.modes, np.asarray(geometry.modes, dtype=int)):
            raise ValueError("field-DOF and hot-operator modal bands differ")
        if (
            geometry.psi_min < self.psi_nodes[0] - tolerance
            or geometry.psi_max > self.psi_nodes[-1] + tolerance
        ):
            raise ValueError("field-DOF dump does not cover the operator annulus")

    @property
    def psi_min(self) -> float:
        if self.use_full_radial_span:
            return float(self.psi_nodes[0])
        return max(float(self.psi_nodes[0]), float(self.geometry.psi_min))

    @property
    def psi_max(self) -> float:
        if self.use_full_radial_span:
            return float(self.psi_nodes[-1])
        return min(float(self.psi_nodes[-1]), float(self.geometry.psi_max))

    def modal_field_at_psi(
        self, psi: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return modal ``(E, dE/dpsi)`` using TORIC's Hermite basis."""

        psi = float(psi)
        tolerance = 64.0 * np.finfo(float).eps
        if psi < self.psi_min - tolerance or psi > self.psi_max + tolerance:
            raise ValueError(
                f"psi={psi:.16g} lies outside [{self.psi_min}, {self.psi_max}]"
            )
        psi = float(np.clip(psi, self.psi_nodes[0], self.psi_nodes[-1]))
        cell = int(np.searchsorted(self.psi_nodes, psi, side="right") - 1)
        cell = int(np.clip(cell, 0, self.psi_nodes.size - 2))
        left = float(self.psi_nodes[cell])
        right = float(self.psi_nodes[cell + 1])
        width = right - left
        t = (psi - left) / width
        t2 = t * t
        t3 = t2 * t
        h00 = 2.0 * t3 - 3.0 * t2 + 1.0
        h10 = t3 - 2.0 * t2 + t
        h01 = -2.0 * t3 + 3.0 * t2
        h11 = t3 - t2
        dh00 = (6.0 * t2 - 6.0 * t) / width
        dh10 = 3.0 * t2 - 4.0 * t + 1.0
        dh01 = (-6.0 * t2 + 6.0 * t) / width
        dh11 = 3.0 * t2 - 2.0 * t
        value_left = self.modal_node_values[cell]
        value_right = self.modal_node_values[cell + 1]
        derivative_left = self.modal_node_derivatives[cell]
        derivative_right = self.modal_node_derivatives[cell + 1]
        value = (
            h00 * value_left
            + width * h10 * derivative_left
            + h01 * value_right
            + width * h11 * derivative_right
        )
        derivative = (
            dh00 * value_left
            + dh10 * derivative_left
            + dh01 * value_right
            + dh11 * derivative_right
        )
        return self.complex_scale * value, self.complex_scale * derivative

    def local_field_at_flux(self, psi: float, theta: float) -> np.ndarray:
        value, _ = self.modal_field_at_psi(psi)
        phase = np.exp(1.0j * self.modes * float(theta))
        return np.einsum("m,mc->c", phase, value)

    def local_radial_derivative_at_flux(
        self, psi: float, theta: float
    ) -> np.ndarray:
        _, derivative = self.modal_field_at_psi(psi)
        phase = np.exp(1.0j * self.modes * float(theta))
        return np.einsum("m,mc->c", phase, derivative)

    def field_at_flux(
        self, psi: float, theta: float, phi: float = 0.0
    ) -> np.ndarray:
        """Return the cylindrical Cartesian field at one flux coordinate.

        The stored Hermite degrees of freedom are local
        ``(E_psi,E_eta,E_parallel)`` components at ``phi=0``.  The geometry
        provider supplies the audited local-to-Cartesian basis, while the
        fixed toroidal harmonic supplies the ``exp(+i*n_phi*phi)`` phase.
        """

        local = self.local_field_at_flux(psi, theta)
        basis = np.asarray(
            self.geometry.geometry_at_flux(psi, theta, phi)["Q"], dtype=float
        )
        phase = np.exp(1.0j * self.toroidal_mode * float(phi))
        return phase * (basis @ local)

    def field(self, point: Any) -> np.ndarray:
        """Return the complex cylindrical Cartesian field at ``(x,y,z)``."""

        x, y, z = (float(value) for value in np.asarray(point).reshape(3))
        radius = float(np.hypot(x, y))
        phi = float(np.arctan2(y, x))
        tolerance = float(
            getattr(self.geometry, "mesh_geometry_tolerance", 2.0e-12)
        )
        psi, theta, _, _ = self.geometry.cylindrical_to_flux(
            radius, z, tolerance=tolerance
        )
        return self.field_at_flux(psi, theta, phi)

    def component_functions(self):
        """Return scalar callbacks compatible with Petra-M coefficients."""

        def component(index: int):
            return lambda x, y, z: complex(self.field((x, y, z))[index])

        return tuple(component(index) for index in range(3))

    def provenance(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "sha256": self.sha256,
            "zenorm": self.zenorm,
            "radial_nodes": int(self.psi_nodes.size),
            "full_radial_nodes_including_interfaces": int(
                self.full_psi_nodes.size
            ),
            "modes": self.modes.tolist(),
            "representation": (
                "exact TORIC cubic-Hermite field and dE/dpsi DOFs"
            ),
            "normalization_value_relative_error": (
                self.normalization_value_relative_error
            ),
            "normalization_derivative_relative_error": (
                self.normalization_derivative_relative_error
            ),
        }


__all__ = ["TORICFieldDOFProvider", "read_toric_field_dof_dump"]
