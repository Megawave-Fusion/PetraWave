"""TORIC complex electric-field traces for a fixed toroidal Fourier mode.

The TORIC 2-D field is tabulated in ``(psi, theta)`` and in the local
``(e_psi, e_eta, e_parallel)`` basis.  This provider interpolates that field,
rotates it with the same flux-surface geometry used by the Petra-M hot
operator, and applies the fixed ``exp(+i*nphi*phi)`` toroidal phase.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from .toric_flux_surface_provider import (
    TORICFluxSurfaceProvider,
    _RadialFourierInterpolator,
)


_TWO_PI = 2.0 * np.pi
_SQRT_TWO = np.sqrt(2.0)
_ARCHIVE_VERSION = 1


def _scalar(dataset: Any, name: str) -> float:
    return float(np.asarray(dataset.variables[name][:]).squeeze())


def _array(dataset: Any, name: str) -> np.ndarray:
    return np.asarray(dataset.variables[name][:], dtype=float)


def _complex_field(dataset: Any, real_name: str, imag_name: str) -> np.ndarray:
    return _array(dataset, real_name) + 1.0j * _array(dataset, imag_name)


def read_toric_field_reference(run_root: str | Path) -> dict[str, Any]:
    """Read the field arrays directly from a completed TORIC NetCDF run."""

    run_root = Path(run_root)
    fort9 = run_root / "fort.9"
    fort21 = run_root / "fort.21"
    missing = [str(path) for path in (fort9, fort21) if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing TORIC field files: " + ", ".join(missing))
    try:
        import netCDF4
    except ImportError as exc:
        raise RuntimeError(
            "netCDF4 is required to read a TORIC run; export a trace NPZ first"
        ) from exc

    with netCDF4.Dataset(fort9) as dataset9, netCDF4.Dataset(fort21) as dataset21:
        result = {
            "frequency_hz": _scalar(dataset9, "frequency"),
            "toroidal_mode": int(round(_scalar(dataset9, "toroidal_number"))),
            "psi": _array(dataset9, "psi_mesh"),
            "Eplus": _complex_field(dataset21, "Re2Eplus", "Im2Eplus"),
            "Eminus": _complex_field(dataset21, "Re2Eminus", "Im2Eminus"),
            "Eparallel": _complex_field(dataset21, "Re2Ezeta", "Im2Ezeta"),
        }
    return _validated_reference(result)


def _validated_reference(reference: dict[str, Any]) -> dict[str, Any]:
    psi = np.asarray(reference["psi"], dtype=float)
    fields = {
        name: np.asarray(reference[name], dtype=np.complex128)
        for name in ("Eplus", "Eminus", "Eparallel")
    }
    if psi.ndim != 1 or psi.size < 3 or np.any(np.diff(psi) < 0.0):
        raise ValueError(
            "TORIC psi_mesh must be a one-dimensional nondecreasing grid"
        )
    shape = fields["Eplus"].shape
    if len(shape) != 2 or shape[1] != psi.size:
        raise ValueError(
            "TORIC fields must have shape (ntheta, len(psi_mesh)); "
            f"received {shape} and {psi.shape}"
        )
    if any(value.shape != shape for value in fields.values()):
        raise ValueError("TORIC field components do not share one grid")
    if shape[0] % 2 or shape[0] < 4:
        raise ValueError("TORIC theta grid must contain an even number of points")
    if not np.isfinite(psi).all() or not all(
        np.isfinite(value).all() for value in fields.values()
    ):
        raise ValueError("TORIC trace reference contains non-finite values")
    return {
        "frequency_hz": float(reference["frequency_hz"]),
        "toroidal_mode": int(reference["toroidal_mode"]),
        "psi": psi,
        **fields,
    }


def write_toric_field_archive(run_root: str | Path, output: str | Path) -> Path:
    """Export the minimal immutable field reference needed on a solver host."""

    reference = read_toric_field_reference(run_root)
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing archive: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        format_version=np.asarray(_ARCHIVE_VERSION, dtype=np.int64),
        frequency_hz=np.asarray(reference["frequency_hz"], dtype=float),
        toroidal_mode=np.asarray(reference["toroidal_mode"], dtype=np.int64),
        psi=reference["psi"],
        Eplus=reference["Eplus"],
        Eminus=reference["Eminus"],
        Eparallel=reference["Eparallel"],
    )
    return output


def read_toric_field_archive(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        version = int(np.asarray(archive["format_version"]).squeeze())
        if version != _ARCHIVE_VERSION:
            raise ValueError(
                f"unsupported TORIC trace archive version {version}; "
                f"expected {_ARCHIVE_VERSION}"
            )
        reference = {
            "frequency_hz": float(np.asarray(archive["frequency_hz"]).squeeze()),
            "toroidal_mode": int(np.asarray(archive["toroidal_mode"]).squeeze()),
            "psi": archive["psi"],
            "Eplus": archive["Eplus"],
            "Eminus": archive["Eminus"],
            "Eparallel": archive["Eparallel"],
        }
    return _validated_reference(reference)


class TORICFieldTraceProvider:
    """Interpolate one TORIC ``nphi`` field and return Cartesian complex E."""

    def __init__(
        self,
        reference_path: str | Path,
        geometry: TORICFluxSurfaceProvider,
        *,
        complex_scale: complex = 1.0,
    ):
        self.reference_path = Path(reference_path)
        self.geometry = geometry
        self.complex_scale = complex(complex_scale)
        if self.reference_path.is_dir():
            reference = read_toric_field_reference(self.reference_path)
        elif self.reference_path.suffix.lower() == ".npz":
            reference = read_toric_field_archive(self.reference_path)
        else:
            raise ValueError("reference_path must be a TORIC run directory or .npz")

        self.frequency_hz = reference["frequency_hz"]
        self.toroidal_mode = reference["toroidal_mode"]
        self.reference_psi_nodes = reference["psi"]
        self.theta_nodes = (
            _TWO_PI
            * np.arange(reference["Eplus"].shape[0], dtype=float)
            / reference["Eplus"].shape[0]
        )
        if self.toroidal_mode != geometry.toroidal_mode:
            raise ValueError(
                "field and hot-operator references use different toroidal modes: "
                f"{self.toroidal_mode} and {geometry.toroidal_mode}"
            )
        tolerance = 64.0 * np.finfo(float).eps
        if (
            geometry.psi_min < self.reference_psi_nodes[0] - tolerance
            or geometry.psi_max > self.reference_psi_nodes[-1] + tolerance
        ):
            raise ValueError("the field reference does not cover the geometry annulus")

        # TORIC may place two nearly coincident radial nodes on opposite sides
        # of the plasma/vacuum (or antenna) interface.  The field is allowed
        # to jump there.  A cubic spline that includes the first node on the
        # other side turns that O(1) jump over an O(1e-6) psi interval into an
        # enormous second derivative and contaminates the whole outer plasma.
        #
        # Select the *minimal* strictly increasing span which brackets the hot
        # operator annulus.  If an annulus endpoint is already an archived
        # node, keep that node as the spline endpoint and do not add a point
        # from the other side of the interface.  If it lies between nodes,
        # keep the two bracketing nodes as usual.
        def lower_bracket(value: float) -> int:
            index = int(np.searchsorted(self.reference_psi_nodes, value, side="left"))
            if index < self.reference_psi_nodes.size and np.isclose(
                self.reference_psi_nodes[index],
                value,
                rtol=0.0,
                atol=tolerance * max(1.0, abs(value)),
            ):
                return index
            return max(index - 1, 0)

        def upper_bracket_stop(value: float) -> int:
            index = int(np.searchsorted(self.reference_psi_nodes, value, side="left"))
            if index >= self.reference_psi_nodes.size:
                return self.reference_psi_nodes.size
            # In both the exact-node and between-node cases, ``index`` is the
            # last required node and Python's exclusive stop is index+1.
            return index + 1

        first = lower_bracket(geometry.psi_min)
        stop = upper_bracket_stop(geometry.psi_max)
        self.reference_indices = np.arange(first, stop, dtype=int)
        self.psi_nodes = self.reference_psi_nodes[self.reference_indices]
        if self.psi_nodes.size < 3 or np.any(np.diff(self.psi_nodes) <= 0.0):
            raise ValueError(
                "no strictly increasing TORIC field span covers the geometry annulus"
            )

        eplus = reference["Eplus"][:, self.reference_indices]
        eminus = reference["Eminus"][:, self.reference_indices]
        eparallel = reference["Eparallel"][:, self.reference_indices]
        e_psi = (eplus + eminus) / _SQRT_TWO
        e_eta = -1.0j * (eplus - eminus) / _SQRT_TWO
        local = np.stack((e_psi, e_eta, eparallel), axis=-1)
        # TORIC stores (theta, psi, component); the shared interpolator expects
        # (psi, theta, component).
        self.local_node_values = np.transpose(local, (1, 0, 2))
        self._local_interpolator = _RadialFourierInterpolator(
            self.psi_nodes, self.theta_nodes, self.local_node_values
        )

    @property
    def psi_min(self) -> float:
        return max(float(self.psi_nodes[0]), self.geometry.psi_min)

    @property
    def psi_max(self) -> float:
        return min(float(self.psi_nodes[-1]), self.geometry.psi_max)

    def local_field_at_flux(self, psi: float, theta: float) -> np.ndarray:
        """Return ``(E_psi, E_eta, E_parallel)`` at the ``phi=0`` section."""

        if psi < self.psi_min or psi > self.psi_max:
            raise ValueError(
                f"psi={psi:.16g} lies outside [{self.psi_min}, {self.psi_max}]"
            )
        return self.complex_scale * np.asarray(
            self._local_interpolator(psi, theta), dtype=np.complex128
        )

    def local_radial_derivative_at_flux(
        self, psi: float, theta: float
    ) -> np.ndarray:
        """Return the radial derivative of the legacy value-only spline."""

        return self.complex_scale * np.asarray(
            self._local_interpolator(psi, theta, dpsi=1),
            dtype=np.complex128,
        )

    def field_at_flux(self, psi: float, theta: float, phi: float) -> np.ndarray:
        local = self.local_field_at_flux(psi, theta)
        basis = np.asarray(self.geometry.geometry_at_flux(psi, theta, phi)["Q"])
        phase = np.exp(1.0j * self.toroidal_mode * float(phi))
        return phase * (basis @ local)

    @lru_cache(maxsize=32768)
    def _field_xyz(self, x: float, y: float, z: float) -> tuple[complex, ...]:
        psi, theta, phi = self.geometry.flux_coordinates((x, y, z))
        return tuple(self.field_at_flux(psi, theta, phi))

    def field(self, point: Any) -> np.ndarray:
        x, y, z = (float(value) for value in np.asarray(point).reshape(3))
        values = self._field_xyz(x, y, z)
        return np.asarray(values, dtype=np.complex128)

    def curl(self, point: Any, *, step: float = 1.0e-5) -> np.ndarray:
        """Return a Cartesian curl of the interpolated TORIC field.

        The archive contains E but not H.  This finite-difference helper is
        intentionally restricted to the boundary-source audit; it is not
        used by the production hot operator.  One-sided differences are used
        when a central stencil would leave the tabulated annulus.  The
        resulting truncation error is reported by the boundary-source
        benchmark instead of being silently treated as an exact TORIC H.
        """

        x = np.asarray(point, dtype=float).reshape(3)
        h = float(step)
        if not np.isfinite(h) or h <= 0.0:
            raise ValueError("curl step must be a positive finite length")

        def value(location):
            return self.field(location)

        derivatives = np.empty((3, 3), dtype=np.complex128)
        for direction in range(3):
            delta = np.zeros(3, dtype=float)
            delta[direction] = h
            try:
                plus = value(x + delta)
                minus = value(x - delta)
                derivatives[:, direction] = (plus - minus) / (2.0 * h)
            except (ValueError, RuntimeError):
                try:
                    center = value(x)
                    plus = value(x + delta)
                    derivatives[:, direction] = (plus - center) / h
                except (ValueError, RuntimeError):
                    center = value(x)
                    minus = value(x - delta)
                    derivatives[:, direction] = (center - minus) / h

        return np.asarray(
            [
                derivatives[2, 1] - derivatives[1, 2],
                derivatives[0, 2] - derivatives[2, 0],
                derivatives[1, 0] - derivatives[0, 1],
            ],
            dtype=np.complex128,
        )

    def component_functions(self):
        def component(index: int):
            return lambda x, y, z: complex(self.field((x, y, z))[index])

        return tuple(component(index) for index in range(3))


__all__ = [
    "TORICFieldTraceProvider",
    "read_toric_field_archive",
    "read_toric_field_reference",
    "write_toric_field_archive",
]
