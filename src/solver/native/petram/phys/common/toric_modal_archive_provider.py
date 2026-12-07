"""Strict fixed-``n_phi`` TORIC modal archive provider for EM2Da.

The ordinary :mod:`toric_flux_surface_provider` exposes one pointwise tensor
at each physical point.  That representation is insufficient for the TORIC
``ibpol=1`` operator because its coefficients depend on the *trial poloidal
mode*.  This provider keeps the complete ``(test m,channel,trial m,channel)``
matrix while reusing the independently audited flux-geometry interpolation.

The archive is diagnostic/reference data, not executable TORIC code.  No
TORIC routine is called from Petra-M.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .toric_flux_surface_provider import (
    TORICFluxSurfaceProvider,
    _RadialFourierInterpolator,
    _RadialHermiteFourierInterpolator,
)
from .toric_poloidal_spectral import ToricPoloidalModalKernel
from .toric_poloidal_hot import (
    build_toric_poloidal_hot_banded_modal_kernel,
    build_toric_poloidal_hot_modal_kernel,
)


GEOMETRY_SCALAR_NAMES = (
    "trjac",
    "tntovj",
    "tgnsq",
    "aketam",
    "aketan",
    "akparm",
    "akparn",
    "tsinq",
    "tcosq",
    "R",
    "Z",
    "theta",
    "Rpsi",
    "Zpsi",
    "Rtheta",
    "Ztheta",
    "div_dx_dpsi",
    "div_dx_dtheta",
    "Rpsipsi",
    "Zpsipsi",
    "Rpsitheta",
    "Zpsitheta",
    "Rthetatheta",
    "Zthetatheta",
)

# The diagnostic dump labels dimensional geometry columns explicitly.  The
# runtime provider keeps the shorter names used by TORICFluxSurfaceProvider.
GEOMETRY_ARCHIVE_NAMES = (
    "trjac",
    "tntovj",
    "tgnsq",
    "aketam",
    "aketan",
    "akparm",
    "akparn",
    "tsinq",
    "tcosq",
    "R_m",
    "Z_m",
    "theta",
    "Rpsi_m",
    "Zpsi_m",
    "Rtheta_m",
    "Ztheta_m",
    "div_dx_dpsi",
    "div_dx_dtheta",
    "Rpsipsi_m",
    "Zpsipsi_m",
    "Rpsitheta_m",
    "Zpsitheta_m",
    "Rthetatheta_m",
    "Zthetatheta_m",
)

COMPONENT_NAMES = (
    "zero_order",
    "flr",
    "ttmp",
    "mixed_electron",
)

HOT_COEFFICIENT_NAMES = (
    "epsilon_R",
    "epsilon_L",
    "epsilon_P",
    "rho",
    "lambda_i",
    "celdbw",
    "clbe",
    "cxie",
    "tnpar",
    "akparn",
    "akparm",
    "ezvacf",
)

RECONSTRUCTION_COEFFICIENT_NAMES = tuple(
    name for name in HOT_COEFFICIENT_NAMES if name != "tnpar"
)

STAGE_COMPONENTS = {
    "local": ("zero_order",),
    "flr": ("zero_order", "flr"),
    "ttmp": ("zero_order", "flr", "ttmp"),
    "mixed": COMPONENT_NAMES,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class TORICModalArchiveProvider(TORICFluxSurfaceProvider):
    """Geometry plus the exact per-trial-``m`` TORIC six-channel operator."""

    def __init__(
        self,
        archive_path: str | Path,
        manifest_path: str | Path | None = None,
        *,
        verify_hash: bool = True,
    ) -> None:
        self.archive_path = Path(archive_path).resolve()
        if manifest_path is None:
            manifest_path = self.archive_path.with_name(
                self.archive_path.stem + "_manifest.json"
            )
        self.manifest_path = Path(manifest_path).resolve()
        if not self.archive_path.is_file():
            raise FileNotFoundError(self.archive_path)
        if not self.manifest_path.is_file():
            raise FileNotFoundError(self.manifest_path)
        self.manifest = json.loads(
            self.manifest_path.read_text(encoding="utf-8")
        )
        expected_hash = self.manifest.get("archive", {}).get("sha256")
        self.archive_sha256 = _sha256(self.archive_path)
        if verify_hash and expected_hash != self.archive_sha256:
            raise RuntimeError(
                "modal archive SHA256 does not match its manifest: "
                f"{self.archive_sha256} != {expected_hash}"
            )

        with np.load(self.archive_path, allow_pickle=False) as archive:
            self.psi_nodes = np.asarray(archive["psi"], dtype=float).copy()
            self.theta_nodes = np.asarray(archive["theta"], dtype=float).copy()
            self.modes = np.asarray(archive["modes"], dtype=int).copy()
            geometry = np.asarray(
                archive["geometry_scalars"], dtype=float
            ).copy()
            self.corote_nodes = np.asarray(
                archive["corote"], dtype=np.complex128
            ).copy()
            self.ctjflr_nodes = np.asarray(
                archive["ctjflr"], dtype=np.complex128
            ).copy()
            self.hot_coefficient_nodes = {
                name: np.asarray(archive[name], dtype=np.complex128).copy()
                for name in HOT_COEFFICIENT_NAMES
                if name in archive
            }
            direct_names = {
                name for name in COMPONENT_NAMES if "direct_" + name in archive
            }
            if direct_names and direct_names != set(COMPONENT_NAMES):
                raise ValueError(
                    "modal archive contains only a partial set of direct "
                    f"operator arrays: {sorted(direct_names)}"
                )
            self.modal_components = {
                name: np.asarray(
                    archive["direct_" + name], dtype=np.complex128
                ).copy()
                for name in COMPONENT_NAMES
                if name in direct_names
            }
            self.has_direct_modal_components = bool(self.modal_components)

        expected_geometry_shape = (
            self.psi_nodes.size,
            self.theta_nodes.size,
            len(GEOMETRY_SCALAR_NAMES),
        )
        if geometry.shape != expected_geometry_shape:
            raise ValueError(
                "geometry_scalars has shape "
                f"{geometry.shape}, expected {expected_geometry_shape}"
            )
        if np.any(np.diff(self.psi_nodes) <= 0.0):
            raise ValueError("modal archive psi nodes must be strictly increasing")
        theta_reference = (
            2.0 * np.pi * np.arange(self.theta_nodes.size)
            / self.theta_nodes.size
        )
        if not np.allclose(
            self.theta_nodes, theta_reference, rtol=0.0, atol=2.0e-12
        ):
            raise ValueError("modal archive theta grid is not uniform from zero")
        if len(set(int(mode) for mode in self.modes)) != self.modes.size:
            raise ValueError("modal archive contains duplicate poloidal modes")
        if not np.isfinite(geometry).all() or not all(
            np.isfinite(value).all()
            for value in self.modal_components.values()
        ):
            raise ValueError("modal archive contains non-finite values")

        manifest_names = tuple(self.manifest.get("geometry_scalar_names", ()))
        if manifest_names != GEOMETRY_ARCHIVE_NAMES:
            raise RuntimeError(
                "modal archive geometry scalar ordering differs from the provider"
            )
        manifest_psi = np.asarray(self.manifest.get("psi_nodes"), dtype=float)
        manifest_modes = np.asarray(self.manifest.get("modes"), dtype=int)
        if not np.array_equal(manifest_modes, self.modes) or not np.allclose(
            manifest_psi, self.psi_nodes, rtol=0.0, atol=2.0e-15
        ):
            raise RuntimeError("modal archive axes differ from its manifest")

        self.frequency_hz = float(self.manifest["frequency_hz"])
        self.toroidal_mode = int(self.manifest["toroidal_mode"])
        self.fourier_phase = str(self.manifest["fourier_phase"])
        if "exp(+i*n_phi*phi" not in self.fourier_phase:
            raise ValueError("the archive does not use Petra-M's +n_phi phase")

        self.node_arrays = {
            name: geometry[:, :, index]
            for index, name in enumerate(GEOMETRY_SCALAR_NAMES)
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
        radius = self.node_arrays["R"]
        jacobian_rz = (
            self.node_arrays["Rpsi"] * self.node_arrays["Ztheta"]
            - self.node_arrays["Zpsi"] * self.node_arrays["Rtheta"]
        )
        ratio = self.node_arrays["trjac"] / (radius * jacobian_rz)
        self.jacobian_scale = float(np.median(ratio))
        self.jacobian_scale_relative_spread = float(
            np.max(np.abs(ratio / self.jacobian_scale - 1.0))
        )
        if self.jacobian_scale_relative_spread > 2.0e-12:
            raise RuntimeError(
                "TORIC trjac is inconsistent with archived physical geometry: "
                f"relative spread={self.jacobian_scale_relative_spread}"
            )

        expected_modal_shape = (
            self.psi_nodes.size,
            self.modes.size,
            6,
            self.modes.size,
            6,
        )
        for name, value in self.modal_components.items():
            if value.shape != expected_modal_shape:
                raise ValueError(
                    f"{name} modal matrix has shape {value.shape}, "
                    f"expected {expected_modal_shape}"
                )

        expected_coefficient_shape = (
            self.psi_nodes.size,
            self.modes.size,
            self.theta_nodes.size,
        )
        for name, value in self.hot_coefficient_nodes.items():
            if value.shape != expected_coefficient_shape:
                raise ValueError(
                    f"{name} coefficient array has shape {value.shape}, "
                    f"expected {expected_coefficient_shape}"
                )
            if not np.isfinite(value).all():
                raise ValueError(
                    f"modal archive coefficient {name!r} contains non-finite values"
                )
        self.has_reconstruction_coefficients = all(
            name in self.hot_coefficient_nodes
            for name in RECONSTRUCTION_COEFFICIENT_NAMES
        )

    def operator_state_at_flux(self, *args, **kwargs):  # pragma: no cover
        raise RuntimeError(
            "a strict modal archive has no unique pointwise hot tensor; "
            "use modal_kernel_at_psi"
        )

    def make_mixed_operator(self, *args, **kwargs):  # pragma: no cover
        raise RuntimeError(
            "the pointwise mixed-operator API would freeze the trial m; "
            "use the strict modal bridge"
        )

    def _radial_matrix(self, values: np.ndarray, psi: float) -> np.ndarray:
        psi = float(psi)
        tolerance = 64.0 * np.finfo(float).eps
        if psi < self.psi_min - tolerance or psi > self.psi_max + tolerance:
            raise ValueError(
                f"psi={psi:.16g} is outside [{self.psi_min}, {self.psi_max}]"
            )
        psi = float(np.clip(psi, self.psi_min, self.psi_max))
        upper = int(np.searchsorted(self.psi_nodes, psi, side="left"))
        if upper < self.psi_nodes.size and abs(
            psi - self.psi_nodes[upper]
        ) <= tolerance:
            return values[upper].copy()
        if upper == 0:
            return values[0].copy()
        if upper == self.psi_nodes.size:
            return values[-1].copy()
        lower = upper - 1
        fraction = (
            (psi - self.psi_nodes[lower])
            / (self.psi_nodes[upper] - self.psi_nodes[lower])
        )
        return (
            (1.0 - fraction) * values[lower] + fraction * values[upper]
        )

    def _local_cubic_radial_matrix(
        self, values: np.ndarray, psi: float
    ) -> np.ndarray:
        """Interpolate one radial array with four local Lagrange samples.

        Exact archive nodes are returned directly.  This is important for
        the reconstruction audit: a coefficient-rebuilt operator must first
        reproduce every stored TORIC surface before interpolation between
        surfaces can be trusted.
        """

        psi = float(psi)
        tolerance = 64.0 * np.finfo(float).eps * max(1.0, abs(psi))
        if psi < self.psi_min - tolerance or psi > self.psi_max + tolerance:
            raise ValueError(
                f"psi={psi:.16g} is outside [{self.psi_min}, {self.psi_max}]"
            )
        psi = float(np.clip(psi, self.psi_min, self.psi_max))
        nearest = int(np.argmin(np.abs(self.psi_nodes - psi)))
        if abs(float(self.psi_nodes[nearest]) - psi) <= tolerance:
            return np.asarray(values[nearest]).copy()
        if self.psi_nodes.size < 4:
            return self._radial_matrix(values, psi)

        upper = int(np.searchsorted(self.psi_nodes, psi, side="right"))
        start = int(np.clip(upper - 2, 0, self.psi_nodes.size - 4))
        nodes = self.psi_nodes[start : start + 4]
        weights = np.ones(4, dtype=float)
        for index in range(4):
            for other in range(4):
                if other != index:
                    weights[index] *= (psi - nodes[other]) / (
                        nodes[index] - nodes[other]
                    )
        return np.tensordot(
            weights, np.asarray(values[start : start + 4]), axes=(0, 0)
        )

    def _exact_radial_matrix(
        self, values: np.ndarray, psi: float
    ) -> np.ndarray:
        """Return one archived radial surface without interpolation."""

        psi = float(psi)
        nearest = int(np.argmin(np.abs(self.psi_nodes - psi)))
        tolerance = 64.0 * np.finfo(float).eps * max(1.0, abs(psi))
        error = abs(float(self.psi_nodes[nearest]) - psi)
        if error > tolerance:
            raise ValueError(
                f"psi={psi:.17g} is not an archived surface; "
                f"nearest error={error:.3e} exceeds {tolerance:.3e}"
            )
        return np.asarray(values[nearest]).copy()

    def radial_array_at_psi(
        self, values: np.ndarray, psi: float, *, method: str = "linear"
    ) -> np.ndarray:
        """Return a radial archive array under an explicit interpolation rule."""

        method = str(method).lower()
        if method == "exact":
            return self._exact_radial_matrix(values, psi)
        if method == "linear":
            return self._radial_matrix(values, psi)
        if method in ("cubic", "local_cubic"):
            return self._local_cubic_radial_matrix(values, psi)
        raise ValueError(f"unknown radial interpolation method {method!r}")

    def modal_components_from_coefficients_at_psi(
        self, psi: float, *, method: str = "local_cubic"
    ) -> dict[str, np.ndarray]:
        """Rebuild the signed TORIC modal blocks from physical coefficients.

        This path does not interpolate a completed dense operator.  It first
        interpolates TORIC's geometry and local hot-response coefficients in
        ``psi`` and then reruns the independently tested poloidal spectral
        contraction.  Consequently the trial-mode dependence, FLR derivative
        structure, TTMP/mixed signs, and Fourier convolution are reconstructed
        together at the requested surface.
        """

        inputs = self._modal_reconstruction_inputs_at_psi(psi, method=method)
        _, components = build_toric_poloidal_hot_modal_kernel(
            self.theta_nodes,
            self.modes,
            **inputs,
            ibw_landau_enabled=True,
            return_components=True,
        )
        return {
            name: np.asarray(components[name], dtype=np.complex128)
            for name in COMPONENT_NAMES
        }

    def _modal_reconstruction_inputs_at_psi(
        self, psi: float, *, method: str = "local_cubic"
    ) -> dict[str, np.ndarray]:
        """Interpolate the physical arrays needed by either modal builder."""

        if not self.has_reconstruction_coefficients:
            missing = sorted(
                set(RECONSTRUCTION_COEFFICIENT_NAMES)
                - set(self.hot_coefficient_nodes)
            )
            raise RuntimeError(
                "modal archive lacks coefficient-reconstruction arrays: "
                + ", ".join(missing)
            )

        interpolate = lambda value: self.radial_array_at_psi(
            value, psi, method=method
        )
        coefficient = {
            name: np.asarray(interpolate(self.hot_coefficient_nodes[name]))
            for name in RECONSTRUCTION_COEFFICIENT_NAMES
        }
        raw_ctj = np.asarray(interpolate(self.ctjflr_nodes))
        corote = np.asarray(interpolate(self.corote_nodes))[:, 2, :2, :]
        trjac = np.asarray(
            interpolate(self.node_arrays["trjac"]), dtype=float
        )
        return dict(
            raw_ctj=raw_ctj,
            corote=corote,
            lambda_i=coefficient["lambda_i"],
            rho=coefficient["rho"],
            clbe=coefficient["clbe"],
            cxie=coefficient["cxie"],
            akparn=coefficient["akparn"],
            akparm=coefficient["akparm"],
            epsilon_R=coefficient["epsilon_R"],
            epsilon_L=coefficient["epsilon_L"],
            epsilon_P=(coefficient["epsilon_P"] + coefficient["ezvacf"]),
            celdbw=coefficient["celdbw"],
            coefficient_measure=trjac,
        )

    def banded_modal_component_from_coefficients_at_psi(
        self,
        psi: float,
        *,
        component: str,
        bandwidth: int,
        method: str = "local_cubic",
    ):
        """Rebuild one component without allocating omitted modal pairs."""

        if component not in COMPONENT_NAMES and component != "total":
            raise ValueError(f"unknown TORIC component {component!r}")
        inputs = self._modal_reconstruction_inputs_at_psi(psi, method=method)
        return build_toric_poloidal_hot_banded_modal_kernel(
            self.theta_nodes,
            self.modes,
            bandwidth=int(bandwidth),
            component=component,
            **inputs,
            ibw_landau_enabled=True,
        )

    def modal_matrix_at_psi(
        self,
        psi: float,
        *,
        stage: str = "mixed",
        component: str | None = None,
    ) -> np.ndarray:
        """Return one signed six-channel TORIC modal weak matrix.

        ``stage`` implements the cumulative benchmark sequence
        ``local -> FLR -> TTMP -> mixed``.  Supplying ``component`` returns
        exactly one non-cumulative term and is used by the power audit.
        Linear radial interpolation is explicit and reproduces every archive
        surface bit-for-bit.
        """

        if not self.has_direct_modal_components:
            raise RuntimeError(
                "this coefficient-only modal archive has no completed direct "
                "matrices; use modal_components_from_coefficients_at_psi"
            )

        if component is not None:
            if component not in COMPONENT_NAMES:
                raise ValueError(f"unknown TORIC component {component!r}")
            names = (component,)
        else:
            try:
                names = STAGE_COMPONENTS[str(stage).lower()]
            except KeyError as exc:
                raise ValueError(f"unknown TORIC stage {stage!r}") from exc
        return sum(
            (
                self._radial_matrix(self.modal_components[name], psi)
                for name in names
            ),
            np.zeros_like(self.modal_components["zero_order"][0]),
        )

    def modal_kernel_at_psi(
        self, psi: float, *, stage: str = "mixed"
    ) -> ToricPoloidalModalKernel:
        return ToricPoloidalModalKernel(
            self.theta_nodes,
            self.modes,
            self.modal_matrix_at_psi(psi, stage=stage),
        )

    def ring_geometry(self, psi: float, *, phi: float = 0.0) -> dict[str, Any]:
        """Return physical points and local bases on the archive theta grid."""

        points = np.empty((self.theta_nodes.size, 2), dtype=float)
        bases = np.empty((self.theta_nodes.size, 3, 3), dtype=float)
        directions = np.empty((self.theta_nodes.size, 3), dtype=float)
        divergences = np.empty(self.theta_nodes.size, dtype=float)
        trjac = np.empty(self.theta_nodes.size, dtype=float)
        for index, theta in enumerate(self.theta_nodes):
            state = self.geometry_at_flux(float(psi), float(theta), float(phi))
            points[index] = (
                float(self.value("R", psi, theta).real),
                float(self.value("Z", psi, theta).real),
            )
            basis = np.asarray(state["Q"], dtype=float)
            # At phi=0 Cartesian (x,y,z) equals cylindrical (R,phi,Z).
            bases[index] = basis
            directions[index] = np.asarray(state["dx_dpsi"], dtype=float)
            divergences[index] = float(state["div_dx_dpsi"])
            trjac[index] = float(state["trjac"])
        return {
            "psi": float(psi),
            "theta": self.theta_nodes.copy(),
            "points_rz": points,
            "Q_cylindrical": bases,
            "dx_dpsi": directions,
            "div_dx_dpsi": divergences,
            "trjac": trjac,
        }

    def provenance(self) -> dict[str, Any]:
        return {
            "archive": str(self.archive_path),
            "archive_sha256": self.archive_sha256,
            "manifest": str(self.manifest_path),
            "case": self.manifest.get("case"),
            "frequency_hz": self.frequency_hz,
            "toroidal_mode": self.toroidal_mode,
            "fourier_phase": self.fourier_phase,
            "npsi": int(self.psi_nodes.size),
            "ntheta": int(self.theta_nodes.size),
            "nmodes": int(self.modes.size),
            "hot_coefficient_names": sorted(self.hot_coefficient_nodes),
            "has_reconstruction_coefficients": bool(
                self.has_reconstruction_coefficients
            ),
            "has_direct_modal_components": bool(
                self.has_direct_modal_components
            ),
        }


__all__ = [
    "COMPONENT_NAMES",
    "GEOMETRY_ARCHIVE_NAMES",
    "GEOMETRY_SCALAR_NAMES",
    "HOT_COEFFICIENT_NAMES",
    "RECONSTRUCTION_COEFFICIENT_NAMES",
    "STAGE_COMPONENTS",
    "TORICModalArchiveProvider",
]
