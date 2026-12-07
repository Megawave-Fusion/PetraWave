"""Production routines selected from independent_analytic_hot_provider.py for the standalone distribution."""

from __future__ import annotations

from dataclasses import dataclass

import hashlib

import json

import math

from pathlib import Path

from typing import Any, Iterable

import numpy as np

from independent_analytic_input import AnalyticCaseInput, TORIC_LIGHT_SPEED_M_S, parse_simple_namelist

from petram.phys.common.toric_dieltn import TORIC_ELCHAR_STATC, TORIC_ELMASS_G, TORIC_PTMASS_G, TORIC_VLIGHT_CM_S, toric_tbroic_x0, toric_dieltn_coefficients

from petram.phys.common.toric_ibw_eld import toric_ibw_eld_surface

from petram.phys.common.toric_poloidal_hot import build_toric_poloidal_hot_banded_modal_kernel, build_toric_poloidal_hot_modal_kernel

from petram.phys.common.toric_poloidal_spectral import ToricPoloidalModalKernel

from petram.phys.common.toric_rotdiv import ToricRotDivMetric, toric_corote, toric_ctjflr

TWO_PI = 2.0 * np.pi


PROTON_MASS_KG = 1.6726e-27


STAGE_COMPONENTS = {
    "local": ("zero_order",),
    "flr": ("zero_order", "flr"),
    "ttmp": ("zero_order", "flr", "ttmp"),
    "mixed": ("zero_order", "flr", "ttmp", "mixed_electron"),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class _ToricUniformSpline:
    """Literal translation of t4_cubspl/t4_valspl on a uniform grid."""

    def __init__(self, values: np.ndarray, step: float, *, zero_axis_slope: bool):
        values = np.asarray(values, dtype=float)
        if values.ndim != 1 or values.size < 4:
            raise ValueError("uniform spline values must be one-dimensional")
        self.step = float(step)
        if self.step <= 0.0:
            raise ValueError("spline step must be positive")
        nsp = values.size
        b = np.zeros((nsp + 3, 4), dtype=float)
        b[:nsp, 0] = values
        b[nsp, 0] = b[nsp - 3, 0] - 3.0 * b[nsp - 2, 0] + 3.0 * b[nsp - 1, 0]
        b[nsp + 1, 0] = (
            3.0 * b[nsp - 3, 0] - 8.0 * b[nsp - 2, 0] + 6.0 * b[nsp - 1, 0]
        )
        b[nsp + 2, 0] = (
            6.0 * b[nsp - 3, 0] - 15.0 * b[nsp - 2, 0] + 10.0 * b[nsp - 1, 0]
        )

        start = 1 if zero_axis_slope else 0
        if zero_axis_slope:
            b[0, 3] = 0.0
        for index in range(start, nsp + 2):
            b[index, 3] = (b[index + 1, 0] - b[index, 0]) / self.step

        b[0, 1] = 0.0
        difference = b[1, 3] - b[0, 3]
        b[0, 2] = b[0, 3] - 0.5 * difference
        for index in range(1, nsp + 2):
            b[index, 1] = -1.0 / (4.0 + b[index - 1, 1])
            b[index, 2] = (
                b[index - 1, 2] - 3.0 * (b[index - 1, 3] + b[index, 3])
            ) * b[index, 1]

        b[nsp + 2, 1] = b[nsp + 1, 3]
        b[nsp + 2, 2:] = 0.0
        for offset in range(1, nsp + 2):
            index = nsp + 2 - offset
            b[index, 1] = b[index, 1] * b[index + 1, 1] + b[index, 2]
            zh4 = (
                b[index, 1] + b[index + 1, 1] - 2.0 * b[index, 3]
            ) / self.step
            b[index, 2] = 2.0 * (
                (b[index, 3] - b[index, 1]) / self.step - zh4
            )
            b[index, 3] = 6.0 * zh4 / self.step
        if zero_axis_slope:
            b[0, 1] = 0.0
        self.coefficients = b[:nsp].copy()

    def __call__(self, x: float, derivative: int = 0) -> float:
        x = float(x)
        last = self.coefficients.shape[0] - 1
        index = int(np.clip(math.floor(x / self.step), 0, last))
        h = x - index * self.step
        a = self.coefficients[index]
        if derivative == 0:
            return float(a[0] + h * (a[1] + 0.5 * h * (a[2] + h * a[3] / 3.0)))
        if derivative == 1:
            return float(a[1] + h * (a[2] + 0.5 * h * a[3]))
        if derivative == 2:
            return float(a[2] + h * a[3])
        if derivative == 3:
            return float(a[3])
        raise ValueError("derivative must be 0, 1, 2, or 3")


@dataclass(frozen=True)
class AnalyticHotProfiles:
    electron_density_m3: float
    electron_temperature_ev: float
    ion_temperatures_ev: np.ndarray
    ion_densities_m3: np.ndarray
    ion_masses_kg: np.ndarray
    ion_charges_e: np.ndarray


class IndependentAnalyticHotProvider:
    """Independent spectral hot operator for the analytic circular cases."""

    def __init__(
        self,
        *,
        case: str,
        input_path: str | Path,
        modes: Iterable[int] = range(-15, 16),
        ntheta: int = 64,
        equilibrium_points: int = 201,
        psi_min: float = 1.0e-8,
        permit_missing_ibw_eld: bool = False,
    ) -> None:
        self.case = str(case)
        self.input_path = Path(input_path).resolve()
        self.input_sha256 = _sha256(self.input_path)
        self.physical = AnalyticCaseInput.from_torica_input(
            self.case, self.input_path
        )
        self.values = parse_simple_namelist(self.input_path)
        if int(self.values["idprof"]) != 0:
            raise ValueError("only analytic idprof=0 is supported")
        if int(self.values["iqtor"]) != 1:
            raise ValueError("the strict 2.5D path requires iqtor=1")
        if int(self.values["icoll"]) != 0:
            raise ValueError("the independent v1 provider is collisionless")
        if int(self.values["iflr"]) == 0:
            raise ValueError("these benchmark cases require iflr != 0")

        self.frequency_hz = self.physical.frequency_hz
        self.omega = TWO_PI * self.frequency_hz
        self.toroidal_mode = self.physical.toroidal_mode
        self.fourier_phase = "exp(+i*n_phi*phi-i*omega*t)"
        self.length_unit_m = TORIC_LIGHT_SPEED_M_S / self.omega
        self.major_radius_norm = self.physical.major_radius_m / self.length_unit_m
        self.minor_radius_norm = self.physical.plasma_radius_m / self.length_unit_m
        self.jacobian_scale = self.length_unit_m ** -3
        self.modes = np.asarray(tuple(int(mode) for mode in modes), dtype=int)
        if self.modes.ndim != 1 or self.modes.size == 0:
            raise ValueError("modes must be a nonempty one-dimensional sequence")
        if np.unique(self.modes).size != self.modes.size:
            raise ValueError("modes contain duplicates")
        self.theta_nodes = TWO_PI * np.arange(int(ntheta), dtype=float) / int(ntheta)
        if self.theta_nodes.size < 2 * self.modes.size:
            raise ValueError("ntheta must be at least twice the retained mode count")
        self.equilibrium_points = int(equilibrium_points)
        if self.equilibrium_points < 9:
            raise ValueError("equilibrium_points must be at least 9")
        requested_psi_min = float(psi_min)
        if not (0.0 < requested_psi_min < 1.0):
            raise ValueError("psi_min must lie strictly between zero and one")
        self.psi_nodes = np.linspace(
            requested_psi_min, 1.0, self.equilibrium_points, dtype=float
        )
        self.psi_min = float(self.psi_nodes[0])
        self.psi_max = float(self.psi_nodes[-1])
        # A curved finite-element boundary is polynomial, whereas the
        # analytic equilibrium surface need not be.  The production runner
        # may raise this tolerance only after auditing the actual curved-face
        # quadrature overshoot.  It is used solely to project a selected
        # plasma-element point back onto psi=1; genuine vacuum points remain
        # invalid for the hot provider.
        self.mesh_geometry_tolerance = 2.0e-12
        self.permit_missing_ibw_eld = bool(permit_missing_ibw_eld)
        self.ibw_eld_requested = int(self.values.get("ibweld", 0)) != 0
        self.ibw_eld_implemented = True
        # A matrix-free bridge asks for the cumulative matrix once per radial
        # quadrature ring.  Mechanism-resolved audits subsequently request
        # zero-order/FLR/TTMP/mixed-electron matrices at the *same* psi values.
        # Reconstructing the kinetic coefficients and all four dense modal
        # blocks for every request is algebraically redundant and becomes the
        # dominant cost at NMOD127.  Cache the immutable component dictionaries
        # by the exact quadrature coordinate.  This changes neither arithmetic
        # nor coefficients; callers receive the same arrays that were used to
        # build the production cumulative matrix.
        self._modal_components_cache: dict[
            float, dict[str, np.ndarray]
        ] = {}
        self._modal_components_cache_hits = 0
        self._modal_components_cache_misses = 0
        self._build_equilibrium_splines()
        self._build_profile_splines()
        self._build_cyclotron_resonance_radii()

    def _build_equilibrium_splines(self) -> None:
        count = self.equilibrium_points
        step = 1.0 / (count - 1)
        psi = np.arange(count, dtype=float) * step
        theta = TWO_PI * np.arange(65, dtype=float) / 64.0
        weights = np.ones(65, dtype=float)
        weights[1:-1:2] = 4.0
        weights[2:-1:2] = 2.0
        simpson = (TWO_PI / 64.0) / 3.0
        a = self.minor_radius_norm
        r0 = self.major_radius_norm
        surface = np.zeros(count, dtype=float)
        lamb = np.zeros(count, dtype=float)
        qnumerator = np.zeros(count, dtype=float)
        for index in range(1, count - 1):
            radial = psi[index]
            radius = r0 + a * radial * np.cos(theta)
            jacobian = a * a * radial
            surface[index] = simpson * np.sum(weights * jacobian)
            lamb[index] = (
                simpson * np.sum(weights * (a * radial) ** 2 / radius**2)
                / TWO_PI
            )
            qnumerator[index] = (
                simpson * np.sum(weights * jacobian / radius) / TWO_PI
            )
        for array in (surface, lamb, qnumerator):
            array[-1] = 2.0 * array[-2] - array[-3]

        ppjti = float(self.values["ppjti"])
        ppjte = float(self.values["ppjte"])
        current_shape = (1.0 - psi**ppjti) ** ppjte
        integrated = np.zeros(count, dtype=float)
        for index in range(1, count):
            integrated[index] = integrated[index - 1] + 0.5 * (
                surface[index - 1] * current_shape[index - 1]
                + surface[index] * current_shape[index]
            )
        current_ka = (
            float(self.values["aicurr"]) * integrated / integrated[-1]
        )
        baxis = (
            float(self.values["bzero"])
            * float(self.values["rtor"])
            / (100.0 * self.physical.major_radius_m)
        )
        q = np.zeros(count, dtype=float)
        qfactor = np.zeros(count, dtype=float)
        q[1:] = (
            50.0
            * lamb[1:]
            * float(self.values["rtor"])
            * baxis
            / current_ka[1:]
        )
        qfactor[1:] = qnumerator[1:] / q[1:]
        q[0] = 2.0 * q[1] - q[2]
        qfactor[0] = 2.0 * qfactor[1] - qfactor[2]
        q_over_psi = np.empty(count, dtype=float)
        q_over_psi[1:] = qfactor[1:] / psi[1:]
        q_over_psi[0] = 2.0 * q_over_psi[1] - q_over_psi[2]
        self._qfactor_over_psi_spline = _ToricUniformSpline(
            q_over_psi, step, zero_axis_slope=False
        )
        self._q_nodes = q
        self._current_ka_nodes = current_ka

    def _effective_radius(
        self, center: float, edge: float, inner_power: float, outer_power: float
    ) -> float:
        value = 1.0 - (edge / center) ** (1.0 / outer_power)
        if value <= 0.0:
            raise ValueError("inconsistent analytic profile edge/center values")
        return 1.0 / value ** (1.0 / inner_power)

    def _build_profile_splines(self) -> None:
        count = self.equilibrium_points
        step = 1.0 / (count - 1)
        psi = np.arange(count, dtype=float) * step
        psi[0] = 0.001 * step

        ne0 = float(self.values["denec"])
        ne_edge = float(self.values["dnsepr"])
        ne_radius = self._effective_radius(
            ne0,
            ne_edge,
            float(self.values["ppnei"]),
            float(self.values["ppnee"]),
        )
        te0 = float(self.values["tempec"])
        te_edge = float(self.values["tesepr"])
        te_radius = self._effective_radius(
            te0,
            te_edge,
            float(self.values["pptei"]),
            float(self.values["pptee"]),
        )
        ne = ne0 * (
            1.0 - (psi / ne_radius) ** float(self.values["ppnei"])
        ) ** float(self.values["ppnee"])
        te = te0 * (
            1.0 - (psi / te_radius) ** float(self.values["pptei"])
        ) ** float(self.values["pptee"])

        nspec = int(self.values["nspec"])
        mainsp = int(self.values["mainsp"]) - 1
        masses = np.asarray(
            [float(self.values[f"atm({index + 1})"]) for index in range(nspec)]
        )
        charges = np.asarray(
            [float(self.values[f"azi({index + 1})"]) for index in range(nspec)]
        )
        concentration = np.zeros(nspec, dtype=float)
        for index in range(nspec):
            if index != mainsp:
                concentration[index] = float(
                    self.values[f"aconc({index + 1})"]
                )
        concentration[mainsp] = (
            1.0 - np.sum(charges * concentration)
        ) / charges[mainsp]
        if concentration[mainsp] <= 0.0:
            raise ValueError("ion concentrations violate charge neutrality")

        ion_temperature = []
        for index in range(nspec):
            center = float(self.values[f"tempic({index + 1})"])
            edge = float(self.values[f"tisepr({index + 1})"])
            inner = float(self.values[f"pptii({index + 1})"])
            outer = float(self.values[f"pptie({index + 1})"])
            radius = self._effective_radius(center, edge, inner, outer)
            ion_temperature.append(
                center * (1.0 - (psi / radius) ** inner) ** outer
            )

        self._ne_spline = _ToricUniformSpline(
            1.0e-13 * ne, step, zero_axis_slope=True
        )
        self._te_spline = _ToricUniformSpline(
            te, step, zero_axis_slope=True
        )
        self._ti_splines = tuple(
            _ToricUniformSpline(value, step, zero_axis_slope=True)
            for value in ion_temperature
        )
        self._ion_concentration = concentration
        self._ion_masses_kg = masses * PROTON_MASS_KG
        self._ion_charges_e = charges

    def profiles_at_psi(self, psi: float) -> AnalyticHotProfiles:
        psi = float(np.clip(psi, 0.0, 1.0))
        density_m3 = max(self._ne_spline(psi), 1.0e-3) * 1.0e19
        electron_temperature_ev = max(self._te_spline(psi), 0.005) * 1.0e3
        ion_temperature_ev = (
            np.asarray(
                [max(spline(psi), 0.005) for spline in self._ti_splines]
            )
            * 1.0e3
        )
        return AnalyticHotProfiles(
            electron_density_m3=float(density_m3),
            electron_temperature_ev=float(electron_temperature_ev),
            ion_temperatures_ev=ion_temperature_ev,
            ion_densities_m3=self._ion_concentration * density_m3,
            ion_masses_kg=self._ion_masses_kg.copy(),
            ion_charges_e=self._ion_charges_e.copy(),
        )

    def _cyclotron_ratio_coefficients(self) -> np.ndarray:
        """Return TORIC ``xomci`` for each ion species."""

        xomce = (
            1.0e4
            * TORIC_ELCHAR_STATC
            / (TORIC_ELMASS_G * TORIC_VLIGHT_CM_S * self.omega)
        )
        xomch = TORIC_ELMASS_G * xomce / TORIC_PTMASS_G
        atomic_mass = self._ion_masses_kg / PROTON_MASS_KG
        return self._ion_charges_e * xomch / atomic_mass

    @staticmethod
    def _bisect_root(function: Any, lower: float, upper: float) -> float:
        f_lower = float(function(lower))
        f_upper = float(function(upper))
        if f_lower == 0.0:
            return float(lower)
        if f_upper == 0.0:
            return float(upper)
        if f_lower * f_upper > 0.0:
            raise ValueError("root is not bracketed")
        for _ in range(80):
            middle = 0.5 * (lower + upper)
            f_middle = float(function(middle))
            if f_middle == 0.0 or upper - lower < 1.0e-13:
                return middle
            if f_lower * f_middle <= 0.0:
                upper = middle
                f_upper = f_middle
            else:
                lower = middle
                f_lower = f_middle
        return 0.5 * (lower + upper)

    def _resonance_radius_m(
        self, xomci: float, harmonic: int
    ) -> float:
        """Reproduce ``findres`` for the analytic circular equilibrium."""

        axis_psi = 1.0e-8
        # TORIC searches the high-field tangency first, then the low-field
        # tangency.  For the circular cases the extrema are theta=pi and 0.
        for theta, radial_sign in ((math.pi, -1.0), (0.0, 1.0)):
            residual = lambda psi: (
                harmonic * xomci * self.magnetic_field_t(psi, theta) - 1.0
            )
            if residual(axis_psi) * residual(1.0) < 0.0:
                psi_root = self._bisect_root(residual, axis_psi, 1.0)
                return (
                    self.physical.major_radius_m
                    + radial_sign * self.physical.plasma_radius_m * psi_root
                )

        # This is the same fallback used by t4_mod_rescof when the resonance
        # lies outside the plasma.
        return (
            harmonic
            * xomci
            * self.physical.magnetic_field_t
            * self.physical.major_radius_m
        )

    def _build_cyclotron_resonance_radii(self) -> None:
        xomci = self._cyclotron_ratio_coefficients()
        self._xomci = xomci
        self._resonance_radii_m = np.asarray(
            [
                [
                    self._resonance_radius_m(value, 1),
                    self._resonance_radius_m(value, 2),
                ]
                for value in xomci
            ],
            dtype=float,
        )

    def toroidal_qtorkz_at_psi(self, psi: float) -> np.ndarray:
        """Return the two TORIC ``tbroic`` broadening coefficients per ion."""

        psi = float(psi)
        if psi <= 0.0:
            return np.zeros((self._ion_masses_kg.size, 2), dtype=float)
        half_count = self.theta_nodes.size // 2 + 1
        theta = self.theta_nodes[:half_count]
        tsinq = abs(self._pitch(psi)[0])
        ukzero_per_cm = 1.0 / (100.0 * self.length_unit_m)
        left_cm = 100.0 * (
            self.physical.major_radius_m
            - self.physical.plasma_radius_m * psi
        )
        right_cm = 100.0 * (
            self.physical.major_radius_m
            + self.physical.plasma_radius_m * psi
        )
        magnetic_field = np.asarray(
            [self.magnetic_field_t(psi, value) for value in theta]
        )
        result = np.zeros((self._ion_masses_kg.size, 2), dtype=float)
        for ion_index, xomci in enumerate(self._xomci):
            normalized_cyclotron = xomci * magnetic_field
            for harmonic_index, harmonic in enumerate((1, 2)):
                radius_cm = 100.0 * self._resonance_radii_m[
                    ion_index, harmonic_index
                ]
                if left_cm < radius_cm < right_cm:
                    target = 1.0 / harmonic
                    node = int(
                        np.searchsorted(
                            normalized_cyclotron, target, side="right"
                        )
                        - 1
                    )
                    node = int(np.clip(node, 0, half_count - 1))
                    sine_theta = max(abs(math.sin(theta[node])), 0.05)
                else:
                    sine_theta = 0.05
                result[ion_index, harmonic_index] = (
                    tsinq
                    * sine_theta
                    / (2.0 * ukzero_per_cm * radius_cm)
                )
        return result

    def _pitch(self, psi: float) -> tuple[float, float, float, float]:
        psi = float(psi)
        value = self._qfactor_over_psi_spline(psi, derivative=0)
        derivative = self._qfactor_over_psi_spline(psi, derivative=1)
        bpol0 = psi * value
        bpol1 = value + psi * derivative
        tangent = bpol0 / self.minor_radius_norm
        norm = math.sqrt(1.0 + tangent * tangent)
        return tangent / norm, 1.0 / norm, bpol0, bpol1

    def _plasma_flux_value(self, psi: float) -> float:
        psi = float(psi)
        tolerance = float(self.mesh_geometry_tolerance)
        if not np.isfinite(tolerance) or tolerance <= 0.0:
            raise ValueError("mesh_geometry_tolerance must be positive")
        if psi <= 0.0 or psi > 1.0 + tolerance:
            raise ValueError(
                "analytic hot geometry requires 0 < psi <= "
                f"1 + {tolerance:.17g}; received {psi:.17g}"
            )
        return min(psi, 1.0)

    def metric_at(self, psi: float, theta: float) -> ToricRotDivMetric:
        psi = self._plasma_flux_value(psi)
        theta = float(theta)
        a = self.minor_radius_norm
        radius = self.major_radius_norm + a * psi * math.cos(theta)
        tsinq, tcosq, _, bpol1 = self._pitch(psi)
        tdxp = a * math.cos(theta)
        tdzp = a * math.sin(theta)
        tdxt = -a * psi * math.sin(theta)
        tdzt = a * psi * math.cos(theta)
        tdxtp = -a * math.sin(theta)
        tdztp = a * math.cos(theta)
        tdxtt = -a * psi * math.cos(theta)
        tdztt = -a * psi * math.sin(theta)
        tntau = a * psi
        tntovj = 1.0 / a
        tdqp = (bpol1 / a) * tcosq * tcosq
        tkntau = math.sqrt(tdzt * tdzt + (tcosq * tdxt) ** 2)
        cxtaup = complex(tdzt, -tcosq * tdxt) / tkntau
        cxtaum = complex(tdzt, tcosq * tdxt) / tkntau
        # The ITER2T inputs use IUDSYM=1.  TORIC evaluates the upper half
        # explicitly and copies CXTau+/- (without complex conjugation) to the
        # mirrored lower-half node in t4_metric.F.  Recomputing the circular
        # basis directly from the lower-half tangent gives the same physical
        # metric but the opposite polarization phase.  CTJFLR is phase
        # sensitive, so reproduce the declared TORIC basis convention here.
        theta_periodic = theta % (2.0 * math.pi)
        if math.pi < theta_periodic < 2.0 * math.pi:
            cxtaup = np.conjugate(cxtaup)
            cxtaum = np.conjugate(cxtaum)
        return ToricRotDivMetric(
            tcosq=tcosq,
            tsinq=tsinq,
            tntau=tntau,
            trhs=radius,
            tgnsq=0.0,
            tntovj=tntovj,
            tdxp=tdxp,
            tdxt=tdxt,
            tdzt=tdzt,
            tdntp=1.0 / psi,
            tdntt=0.0,
            tdgt=0.0,
            tdjt=0.0,
            tdqp=tdqp,
            tdqt=0.0,
            tdztp=tdztp,
            tdxtp=tdxtp,
            tdztt=tdztt,
            tdxtt=tdxtt,
            tkntau=tkntau,
            cxtaup=cxtaup,
            cxtaum=cxtaum,
            akparn=self.toroidal_mode * tcosq / radius,
            akparm=tsinq / tntau,
            aketan=-self.toroidal_mode * tsinq / radius,
            aketam=tcosq / tntau,
            trjac=radius * a * a * psi,
        )

    def magnetic_field_t(self, psi: float, theta: float) -> float:
        metric = self.metric_at(psi, theta)
        pitch_norm = math.sqrt(
            1.0 + (metric.tsinq / metric.tcosq) ** 2
        )
        return (
            self.major_radius_norm
            / metric.trhs
            * pitch_norm
            * self.physical.magnetic_field_t
        )

    def geometry_arrays_at_psi(self, psi: float) -> dict[str, np.ndarray]:
        metrics = [self.metric_at(psi, theta) for theta in self.theta_nodes]
        theta = self.theta_nodes
        a_m = self.physical.plasma_radius_m
        r0_m = self.physical.major_radius_m
        radius_m = r0_m + a_m * psi * np.cos(theta)
        return {
            "metrics": np.asarray(metrics, dtype=object),
            "R": radius_m,
            "Z": a_m * psi * np.sin(theta),
            "Rpsi": a_m * np.cos(theta),
            "Zpsi": a_m * np.sin(theta),
            "Rtheta": -a_m * psi * np.sin(theta),
            "Ztheta": a_m * psi * np.cos(theta),
            "Rpsipsi": np.zeros(theta.size),
            "Zpsipsi": np.zeros(theta.size),
            "Rpsitheta": -a_m * np.sin(theta),
            "Zpsitheta": a_m * np.cos(theta),
            "Rthetatheta": -a_m * psi * np.cos(theta),
            "Zthetatheta": -a_m * psi * np.sin(theta),
            "div_dx_dpsi": (
                a_m * np.cos(theta) / radius_m + 1.0 / psi
            ),
            "div_dx_dtheta": (
                -a_m * psi * np.sin(theta) / radius_m
            ),
            "trjac": np.asarray([metric.trjac for metric in metrics]),
            "tntovj": np.asarray([metric.tntovj for metric in metrics]),
            "tgnsq": np.asarray([metric.tgnsq for metric in metrics]),
            "aketam": np.asarray([metric.aketam for metric in metrics]),
            "aketan": np.asarray([metric.aketan for metric in metrics]),
            "akparm": np.asarray([metric.akparm for metric in metrics]),
            "akparn": np.asarray([metric.akparn for metric in metrics]),
            "tsinq": np.asarray([metric.tsinq for metric in metrics]),
            "tcosq": np.asarray([metric.tcosq for metric in metrics]),
        }

    def value(
        self,
        name: str,
        psi: float,
        theta: float,
        *,
        dpsi: int = 0,
        dtheta: int = 0,
    ) -> complex:
        """Return analytic geometry values used by native C0 ring sampling.

        This implements only the fields required by Petra-M's independent
        Maxwell/hot assembly.  Derivatives are analytic; no finite difference
        of either the field or an equilibrium table is introduced.
        """

        name = str(name)
        psi = float(psi)
        theta = float(theta)
        dpsi = int(dpsi)
        dtheta = int(dtheta)
        if dpsi < 0 or dtheta < 0 or dpsi > 1 or dtheta > 2:
            raise ValueError("unsupported analytic geometry derivative order")
        a = self.physical.plasma_radius_m
        r0 = self.physical.major_radius_m

        if name in ("R", "Z"):
            if dpsi == 0:
                radial = psi
                radial_prefactor = 1.0
            else:
                radial = 1.0
                radial_prefactor = 0.0
            if name == "R":
                if dtheta % 4 == 0:
                    angular = math.cos(theta)
                elif dtheta % 4 == 1:
                    angular = -math.sin(theta)
                elif dtheta % 4 == 2:
                    angular = -math.cos(theta)
                else:
                    angular = math.sin(theta)
                result = a * radial * angular
                if dpsi == 0 and dtheta == 0:
                    result += r0
                elif dpsi == 1 and dtheta == 0:
                    result += radial_prefactor * r0
                return complex(result)
            if dtheta % 4 == 0:
                angular = math.sin(theta)
            elif dtheta % 4 == 1:
                angular = math.cos(theta)
            elif dtheta % 4 == 2:
                angular = -math.sin(theta)
            else:
                angular = -math.cos(theta)
            return complex(a * radial * angular)

        if name in ("tsinq", "tcosq"):
            if dtheta > 0:
                return 0.0j
            sine, cosine, bpol0, bpol1 = self._pitch(psi)
            if dpsi == 0:
                return complex(sine if name == "tsinq" else cosine)
            tangent = bpol0 / self.minor_radius_norm
            tangent_prime = bpol1 / self.minor_radius_norm
            denominator = (1.0 + tangent * tangent) ** 1.5
            if name == "tsinq":
                return complex(tangent_prime / denominator)
            return complex(-tangent * tangent_prime / denominator)
        raise KeyError(f"unsupported independent analytic field {name!r}")

    def coefficient_arrays_at_psi(self, psi: float) -> dict[str, np.ndarray]:
        geometry = self.geometry_arrays_at_psi(psi)
        profiles = self.profiles_at_psi(psi)
        nmodes = self.modes.size
        ntheta = self.theta_nodes.size
        names = (
            "epsilon_R",
            "epsilon_L",
            "epsilon_P",
            "rho",
            "lambda_i",
            "clbe",
            "cxie",
            "tnpar",
            "akparn",
            "akparm",
            "celdbw",
            "ezvacf",
        )
        result = {
            name: np.zeros((nmodes, ntheta), dtype=np.complex128)
            for name in names
        }
        qtorkz = self.toroidal_qtorkz_at_psi(psi)
        nspecies = profiles.ion_masses_kg.size
        czi_fundamental = np.zeros(
            (nmodes, nspecies, ntheta), dtype=np.complex128
        )
        czi_second = np.zeros_like(czi_fundamental)
        for mode_index, mode in enumerate(self.modes):
            for theta_index, theta in enumerate(self.theta_nodes):
                metric = geometry["metrics"][theta_index]
                nparallel = metric.akparn + int(mode) * metric.akparm
                coefficient = toric_dieltn_coefficients(
                    omega=self.omega,
                    B=np.asarray(
                        [0.0, 0.0, self.magnetic_field_t(psi, theta)]
                    ),
                    n_parallel=nparallel,
                    electron_temperature_ev=profiles.electron_temperature_ev,
                    electron_density_m3=profiles.electron_density_m3,
                    ion_temperatures_ev=profiles.ion_temperatures_ev,
                    ion_densities_m3=profiles.ion_densities_m3,
                    ion_masses_kg=profiles.ion_masses_kg,
                    ion_charges_e=profiles.ion_charges_e,
                    include_flr=True,
                    production_constants=True,
                    toroidal_qtorkz=qtorkz,
                )
                result["epsilon_R"][mode_index, theta_index] = coefficient.R
                result["epsilon_L"][mode_index, theta_index] = coefficient.L
                result["epsilon_P"][mode_index, theta_index] = coefficient.P
                result["rho"][mode_index, theta_index] = coefficient.flr.rho
                result["lambda_i"][mode_index, theta_index] = (
                    coefficient.flr.lambda_i
                )
                result["clbe"][mode_index, theta_index] = (
                    coefficient.flr.lambda_e
                )
                result["cxie"][mode_index, theta_index] = coefficient.flr.xi_e
                result["tnpar"][mode_index, theta_index] = nparallel
                result["akparn"][mode_index, theta_index] = metric.akparn
                result["akparm"][mode_index, theta_index] = metric.akparm
                czi_fundamental[mode_index, :, theta_index] = (
                    coefficient.czi_fundamental
                )
                czi_second[mode_index, :, theta_index] = (
                    coefficient.czi_second_harmonic
                )

        if self.ibw_eld_requested:
            species = self._ibw_species_state(psi, profiles)
            for mode_index in range(nmodes):
                xcyc = np.zeros((nspecies, ntheta), dtype=float)
                for species_index in range(nspecies):
                    for theta_index in range(ntheta):
                        nparallel = float(
                            result["tnpar"][mode_index, theta_index].real
                        )
                        base_x0 = 1.0 / (
                            max(abs(nparallel), 1.0e-9)
                            * species["vti"][species_index]
                        )
                        effective_x0 = toric_tbroic_x0(
                            base_x0,
                            n_parallel=nparallel,
                            thermal_speed=species["vti"][species_index],
                            qtorkz=qtorkz[species_index, 0],
                        )
                        xcyc[species_index, theta_index] = (
                            effective_x0.real
                            * (1.0 - species["zci"][species_index, theta_index])
                        )
                celdbw, _ = toric_ibw_eld_surface(
                    nparallel=result["tnpar"][mode_index].real,
                    epsilon_r=result["epsilon_R"][mode_index],
                    epsilon_l=result["epsilon_L"][mode_index],
                    epsilon_p=result["epsilon_P"][mode_index],
                    rho=result["rho"][mode_index],
                    lambda_i=result["lambda_i"][mode_index],
                    lambda_e=result["clbe"][mode_index],
                    xi_e=result["cxie"][mode_index],
                    qlbd=species["qlbd"],
                    homcy=species["homcy"],
                    omega_pi2=species["omega_pi2"],
                    zci=species["zci"],
                    czi_fundamental=czi_fundamental[mode_index],
                    czi_second=czi_second[mode_index],
                    xcyc_fundamental=xcyc,
                    largest_larmor_species=species[
                        "largest_larmor_species"
                    ],
                    lowest_cyclotron_species=species[
                        "lowest_cyclotron_species"
                    ],
                    hydrogen_plasma_ratio=species[
                        "hydrogen_plasma_ratio"
                    ],
                )
                result["celdbw"][mode_index] = celdbw

        if int(self.values.get("iezvac", 0)) != 0 and psi > 0.975:
            argument = 0.5 * ((1.0 - 0.975) / (psi - 0.975) - 1.0)
            outward = (psi - 0.975) / (1.0 - 0.975)
            ezvacf = -1.0e12 * outward * outward * math.exp(-argument * argument)
            result["ezvacf"][:] = ezvacf
        return result

    def _ibw_species_state(
        self, psi: float, profiles: AnalyticHotProfiles
    ) -> dict[str, Any]:
        """Build the input-only dimensionless species arrays used by ELD."""

        atomic_mass = profiles.ion_masses_kg / PROTON_MASS_KG
        density_unit = profiles.ion_densities_m3 / 1.0e19
        temperature_kev = profiles.ion_temperatures_ev / 1.0e3
        xompe2 = (
            4.0e13
            * np.pi
            * TORIC_ELCHAR_STATC**2
            / (TORIC_ELMASS_G * self.omega**2)
        )
        xomph2 = TORIC_ELMASS_G * xompe2 / TORIC_PTMASS_G
        xvthsq = (
            TORIC_ELMASS_G
            * (2.0 / 511.0)
            / TORIC_PTMASS_G
        )
        omega_pi2 = (
            profiles.ion_charges_e**2
            * xomph2
            * density_unit
            / atomic_mass
        )
        vti = np.sqrt(xvthsq * temperature_kev / atomic_mass)
        magnetic_field = np.asarray(
            [self.magnetic_field_t(psi, theta) for theta in self.theta_nodes]
        )
        zci = self._xomci[:, None] * magnetic_field[None, :]
        homcy = 1.0 / zci
        qlbd = 0.5 * (vti[:, None] * homcy) ** 2
        center_temperature = np.asarray(
            [
                float(self.values[f"tempic({index + 1})"])
                for index in range(atomic_mass.size)
            ]
        )
        larmor_order = (
            atomic_mass
            * center_temperature
            / profiles.ion_charges_e**2
        )
        return {
            "omega_pi2": omega_pi2,
            "vti": vti,
            "zci": zci,
            "homcy": homcy,
            "qlbd": qlbd,
            "largest_larmor_species": int(np.argmax(larmor_order)),
            "lowest_cyclotron_species": int(np.argmin(self._xomci)),
            "hydrogen_plasma_ratio": float(
                xomph2 * profiles.electron_density_m3 / 1.0e19
            ),
        }

    def modal_components_at_psi(
        self, psi: float
    ) -> dict[str, np.ndarray]:
        cache_key = float(psi)
        cached = self._modal_components_cache.get(cache_key)
        if cached is not None:
            self._modal_components_cache_hits += 1
            return cached
        self._modal_components_cache_misses += 1
        geometry = self.geometry_arrays_at_psi(psi)
        coefficient = self.coefficient_arrays_at_psi(psi)
        raw_ctj = np.asarray(
            [toric_ctjflr(metric) for metric in geometry["metrics"]]
        )
        corote = np.asarray(
            [toric_corote(metric)[2, :2, :] for metric in geometry["metrics"]]
        )
        _, components = build_toric_poloidal_hot_modal_kernel(
            self.theta_nodes,
            self.modes,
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
            epsilon_P=coefficient["epsilon_P"] + coefficient["ezvacf"],
            celdbw=coefficient["celdbw"],
            ibw_landau_enabled=self.ibw_eld_requested,
            coefficient_measure=geometry["trjac"],
            return_components=True,
        )
        self._modal_components_cache[cache_key] = components
        return components

    def modal_components_cache_audit(self) -> dict[str, int]:
        """Return deterministic cache counters for performance auditing."""

        return {
            "entries": int(len(self._modal_components_cache)),
            "hits": int(self._modal_components_cache_hits),
            "misses": int(self._modal_components_cache_misses),
        }

    def _modal_reconstruction_inputs_at_psi(
        self, psi: float
    ) -> dict[str, np.ndarray]:
        """Build the physical arrays consumed by dense and banded kernels."""

        geometry = self.geometry_arrays_at_psi(psi)
        coefficient = self.coefficient_arrays_at_psi(psi)
        return {
            "raw_ctj": np.asarray(
                [toric_ctjflr(metric) for metric in geometry["metrics"]]
            ),
            "corote": np.asarray(
                [
                    toric_corote(metric)[2, :2, :]
                    for metric in geometry["metrics"]
                ]
            ),
            "lambda_i": coefficient["lambda_i"],
            "rho": coefficient["rho"],
            "clbe": coefficient["clbe"],
            "cxie": coefficient["cxie"],
            "akparn": coefficient["akparn"],
            "akparm": coefficient["akparm"],
            "epsilon_R": coefficient["epsilon_R"],
            "epsilon_L": coefficient["epsilon_L"],
            "epsilon_P": coefficient["epsilon_P"] + coefficient["ezvacf"],
            "celdbw": coefficient["celdbw"],
            "coefficient_measure": geometry["trjac"],
        }

    def banded_modal_component_from_coefficients_at_psi(
        self,
        psi: float,
        *,
        component: str,
        bandwidth: int,
        method: str = "analytic",
    ):
        """Build retained modal pairs directly from physical input arrays."""

        if str(method) != "analytic":
            raise ValueError("the independent provider supports method='analytic'")
        return build_toric_poloidal_hot_banded_modal_kernel(
            self.theta_nodes,
            self.modes,
            bandwidth=int(bandwidth),
            component=str(component),
            **self._modal_reconstruction_inputs_at_psi(float(psi)),
            ibw_landau_enabled=self.ibw_eld_requested,
        )

    def modal_matrix_at_psi(
        self,
        psi: float,
        *,
        stage: str = "mixed",
        component: str | None = None,
    ) -> np.ndarray:
        components = self.modal_components_at_psi(psi)
        if component is not None:
            if component not in components or component == "total":
                raise ValueError(f"unknown non-cumulative component {component!r}")
            names = (component,)
        else:
            try:
                names = STAGE_COMPONENTS[str(stage).lower()]
            except KeyError as exc:
                raise ValueError(f"unknown stage {stage!r}") from exc
        return sum(
            (components[name] for name in names),
            np.zeros_like(components["zero_order"]),
        )

    def modal_kernel_at_psi(
        self, psi: float, *, stage: str = "mixed"
    ) -> ToricPoloidalModalKernel:
        return ToricPoloidalModalKernel(
            self.theta_nodes,
            self.modes,
            self.modal_matrix_at_psi(psi, stage=stage),
        )

    def cylindrical_to_flux(
        self,
        radius: float,
        z: float,
        *,
        tolerance: float | None = None,
        **_: Any,
    ) -> tuple[float, float, float, int]:
        radial = math.hypot(
            float(radius) - self.physical.major_radius_m, float(z)
        )
        psi = radial / self.physical.plasma_radius_m
        theta = math.atan2(
            float(z), float(radius) - self.physical.major_radius_m
        ) % TWO_PI
        reconstructed_radius = (
            self.physical.major_radius_m
            + self.physical.plasma_radius_m * psi * math.cos(theta)
        )
        reconstructed_z = self.physical.plasma_radius_m * psi * math.sin(theta)
        residual = math.hypot(
            reconstructed_radius - float(radius), reconstructed_z - float(z)
        )
        limit = (
            float(self.mesh_geometry_tolerance)
            if tolerance is None
            else float(tolerance)
        )
        if 1.0 < psi <= 1.0 + limit:
            psi = 1.0
        return psi, theta, residual, 0

    def flux_coordinates(self, point: Any) -> tuple[float, float, float]:
        x, y, z = np.asarray(point, dtype=float).reshape(3)
        radius = float(math.hypot(x, y))
        psi, theta, _, _ = self.cylindrical_to_flux(radius, z)
        return psi, theta, float(math.atan2(y, x))

    def geometry_at_flux(
        self, psi: float, theta: float, phi: float
    ) -> dict[str, np.ndarray | float]:
        psi = self._plasma_flux_value(psi)
        cosine = math.cos(phi)
        sine = math.sin(phi)
        a = self.physical.plasma_radius_m
        radius = self.physical.major_radius_m + a * psi * math.cos(theta)
        tangent_theta = np.asarray(
            [
                -a * psi * math.sin(theta) * cosine,
                -a * psi * math.sin(theta) * sine,
                a * psi * math.cos(theta),
            ]
        )
        tangent_psi = np.asarray(
            [
                a * math.cos(theta) * cosine,
                a * math.cos(theta) * sine,
                a * math.sin(theta),
            ]
        )
        e_theta = tangent_theta / (a * psi)
        e_psi = tangent_psi / a
        e_phi = np.asarray([-sine, cosine, 0.0])
        tsinq, tcosq, _, _ = self._pitch(psi)
        e_eta = tcosq * e_theta - tsinq * e_phi
        e_parallel = tsinq * e_theta + tcosq * e_phi
        Q = np.column_stack((e_psi, e_eta, e_parallel))
        return {
            "dx_deta": tangent_theta,
            "dx_dpsi": tangent_psi,
            "div_dx_deta": -a * psi * math.sin(theta) / radius,
            "div_dx_dpsi": a * math.cos(theta) / radius + 1.0 / psi,
            "Q": Q,
            "e_theta": e_theta,
            "e_phi": e_phi,
            "e_parallel": e_parallel,
            "jacobian_rz": a * a * psi,
            "trjac": self.metric_at(psi, theta).trjac,
        }

    def ring_geometry(self, psi: float, *, phi: float = 0.0) -> dict[str, Any]:
        states = [
            self.geometry_at_flux(psi, theta, phi)
            for theta in self.theta_nodes
        ]
        arrays = self.geometry_arrays_at_psi(psi)
        return {
            "psi": float(psi),
            "theta": self.theta_nodes.copy(),
            "points_rz": np.column_stack((arrays["R"], arrays["Z"])),
            "Q_cylindrical": np.asarray([state["Q"] for state in states]),
            "dx_dpsi": np.asarray([state["dx_dpsi"] for state in states]),
            "div_dx_dpsi": np.asarray(
                [state["div_dx_dpsi"] for state in states]
            ),
            "trjac": arrays["trjac"].copy(),
        }

    def provenance(self) -> dict[str, Any]:
        return {
            "schema": "INDEPENDENT_ANALYTIC_HOT_PROVIDER_V1",
            "mesh_geometry_tolerance": float(self.mesh_geometry_tolerance),
            "case": self.case,
            "input_path": str(self.input_path),
            "input_sha256": self.input_sha256,
            "solution_derived_input_used": False,
            "frequency_hz": self.frequency_hz,
            "toroidal_mode": self.toroidal_mode,
            "fourier_phase": self.fourier_phase,
            "modes": self.modes.tolist(),
            "ntheta": int(self.theta_nodes.size),
            "equilibrium_points": self.equilibrium_points,
            "operator_psi_min": self.psi_min,
            "operator_psi_max": self.psi_max,
            "ibw_eld_requested": self.ibw_eld_requested,
            "ibw_eld_implemented": self.ibw_eld_implemented,
            "iqtor_implemented": True,
            "cyclotron_resonance_radii_m": self._resonance_radii_m.tolist(),
            "modal_components_cache": self.modal_components_cache_audit(),
            "production_ready": bool(
                not self.ibw_eld_requested or self.ibw_eld_implemented
            ),
            "physical_namelist_is_the_only_runtime_case_input": True,
        }

    def write_provenance(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.provenance(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

