"""Production routines selected from toric_equvac_input_geometry.py for the standalone distribution."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import math

from pathlib import Path

from typing import Any

import numpy as np

from independent_analytic_input import AnalyticCaseInput, TORIC_LIGHT_SPEED_M_S, TWO_PI, parse_simple_namelist

from petram.phys.common.toric_rotdiv import ToricRotDivMetric

@dataclass(frozen=True)
class ToricEffectiveRadialMesh:
    """Literal scalar reconstruction of ``t4_psimesh``."""

    nelm: int
    nptvac_input: int
    nptvac_effective: int
    imdedg: int
    ibcedg: int
    ibcant: int
    nelpla: int
    nelvac: int
    nptpsi: int
    jpsedg_one_based: int
    jpsant_one_based: int
    dpsi: float
    dpsvac: float
    psiant_requested: float
    psiant_effective: float
    psimax_requested: float
    psimax_effective: float

    @classmethod
    def from_input(
        cls, data: AnalyticCaseInput, values: dict[str, Any]
    ) -> "ToricEffectiveRadialMesh":
        nelm = int(values["nelm"])
        nptvac_input = int(values.get("nptvac", -1))
        imdedg = int(values.get("imdedg", 0))
        if nelm < 4:
            raise ValueError("nelm must be at least four")

        psiedg = 1.0
        psiant_requested = 1.0 + data.antenna_offset_m / data.plasma_radius_m
        psimax_requested = 1.0 + data.wall_outer_m / data.plasma_radius_m
        vcfrac = psimax_requested - psiedg
        nptvac_effective = nptvac_input
        if float(nptvac_effective) / float(nelm) > vcfrac:
            nptvac_effective = 0
        ibcedg = int(nptvac_effective > 0 or imdedg >= 2)

        if nptvac_effective <= 0:
            nelvac = math.floor(nelm * (vcfrac / psimax_requested)) + 1
            nelpla = nelm - nelvac
            dpsi = psiedg / nelpla
            dpsvac = dpsi
        else:
            nelvac = nptvac_effective - 1
            nelpla = nelm - nelvac
            dpsi = psiedg / nelpla
            dpsvac = vcfrac / nelvac

        ibcant = 1
        nptpsi = nelm + ibcedg + ibcant + 1
        jpsedg = nelpla + 1
        kpsant = math.floor((psiant_requested - psiedg) / dpsvac) + ibcedg
        jpsant = jpsedg + kpsant
        psiant_effective = psiedg + (kpsant - ibcedg) * dpsvac
        j2 = nptpsi - jpsant
        psimax_effective = psiant_effective + (j2 - ibcant) * dpsvac
        if not (1.0 < psiant_effective < psimax_effective):
            raise ValueError("invalid reconstructed TORIC vacuum mesh")

        return cls(
            nelm=nelm,
            nptvac_input=nptvac_input,
            nptvac_effective=nptvac_effective,
            imdedg=imdedg,
            ibcedg=ibcedg,
            ibcant=ibcant,
            nelpla=nelpla,
            nelvac=nelvac,
            nptpsi=nptpsi,
            jpsedg_one_based=jpsedg,
            jpsant_one_based=jpsant,
            dpsi=dpsi,
            dpsvac=dpsvac,
            psiant_requested=psiant_requested,
            psiant_effective=psiant_effective,
            psimax_requested=psimax_requested,
            psimax_effective=psimax_effective,
        )


class ToricEquvacInputGeometry:
    """Analytic ``equvac`` surface and metric reconstructed from input."""

    def __init__(self, case: str, input_path: str | Path):
        self.case = str(case)
        self.input_path = Path(input_path).resolve()
        self.values = parse_simple_namelist(self.input_path)
        self.data = AnalyticCaseInput.from_torica_input(
            self.case, self.input_path
        )
        self.mesh = ToricEffectiveRadialMesh.from_input(self.data, self.values)
        self.omega = TWO_PI * self.data.frequency_hz
        self.length_unit_m = TORIC_LIGHT_SPEED_M_S / self.omega

    def wall_distance(self, theta: Any) -> np.ndarray:
        angle = np.asarray(theta, dtype=float)
        d0, d1, d2, d3 = self.data.wall_harmonics_m
        return (
            d0
            + d1 * np.cos(angle)
            + d2 * np.cos(2.0 * angle)
            + d3 * np.sin(angle)
        )

    def wall_distance_derivative(self, theta: Any) -> np.ndarray:
        angle = np.asarray(theta, dtype=float)
        _, d1, d2, d3 = self.data.wall_harmonics_m
        return (
            -d1 * np.sin(angle)
            - 2.0 * d2 * np.sin(2.0 * angle)
            + d3 * np.cos(angle)
        )

    def wall_distance_second_derivative(self, theta: Any) -> np.ndarray:
        """Return the analytic second theta derivative of the wall offset."""

        angle = np.asarray(theta, dtype=float)
        _, d1, d2, d3 = self.data.wall_harmonics_m
        return (
            -d1 * np.cos(angle)
            - 4.0 * d2 * np.cos(2.0 * angle)
            - d3 * np.sin(angle)
        )

    def surface_metric(self, psi: float, theta: Any) -> dict[str, np.ndarray]:
        """Return TORIC coordinate and metric arrays on one vacuum surface."""

        psi = float(psi)
        if psi < 1.0 or psi > self.mesh.psimax_effective + 1.0e-13:
            raise ValueError("vacuum psi lies outside the effective vessel")
        angle = np.asarray(theta, dtype=float)
        denominator = self.mesh.psimax_effective - 1.0
        fraction = (psi - 1.0) / denominator
        distance = self.wall_distance(angle)
        distance_theta = self.wall_distance_derivative(angle)
        distance_theta_theta = self.wall_distance_second_derivative(angle)
        rho = self.data.plasma_radius_m + fraction * distance
        rho_theta = fraction * distance_theta
        rho_theta_theta = fraction * distance_theta_theta
        rho_psi = distance / denominator
        rho_psi_theta = distance_theta / denominator

        cosine = np.cos(angle)
        sine = np.sin(angle)
        x_m = rho * cosine
        z_m = rho * sine
        x_theta_m = rho_theta * cosine - rho * sine
        z_theta_m = rho_theta * sine + rho * cosine
        x_psi_m = rho_psi * cosine
        z_psi_m = rho_psi * sine
        x_psi_theta_m = rho_psi_theta * cosine - rho_psi * sine
        z_psi_theta_m = rho_psi_theta * sine + rho_psi * cosine
        x_theta_theta_m = (
            (rho_theta_theta - rho) * cosine - 2.0 * rho_theta * sine
        )
        z_theta_theta_m = (
            (rho_theta_theta - rho) * sine + 2.0 * rho_theta * cosine
        )

        scale = self.length_unit_m
        tux = x_m / scale
        tuz = z_m / scale
        tdxt = x_theta_m / scale
        tdzt = z_theta_m / scale
        tdxp = x_psi_m / scale
        tdzp = z_psi_m / scale
        trhs = self.data.major_radius_m / scale + tux
        tj = tdxp * tdzt - tdzp * tdxt
        tntau = np.hypot(tdxt, tdzt)
        tntovj = tntau / tj
        trjac = trhs * tj
        return {
            "theta": angle,
            "tux": tux,
            "tuz": tuz,
            "tdxp": tdxp,
            "tdzp": tdzp,
            "tdxt": tdxt,
            "tdzt": tdzt,
            "trhs": trhs,
            "tj": tj,
            "tntau": tntau,
            "tntovj": tntovj,
            "trjac": trjac,
            "R_m": self.data.major_radius_m + x_m,
            "Z_m": z_m,
            "R_psi_m": x_psi_m,
            "Z_psi_m": z_psi_m,
            "R_theta_m": x_theta_m,
            "Z_theta_m": z_theta_m,
            "R_psi_psi_m": np.zeros_like(angle),
            "Z_psi_psi_m": np.zeros_like(angle),
            "R_psi_theta_m": x_psi_theta_m,
            "Z_psi_theta_m": z_psi_theta_m,
            "R_theta_theta_m": x_theta_theta_m,
            "Z_theta_theta_m": z_theta_theta_m,
            "rz_m": np.stack(
                (self.data.major_radius_m + x_m, z_m), axis=-1
            ),
        }

    def antenna_metric(self, theta: Any) -> dict[str, np.ndarray]:
        return self.surface_metric(self.mesh.psiant_effective, theta)

    def rotdiv_metric(
        self,
        psi: float,
        theta: float,
        *,
        pitch_sine: float,
        pitch_cosine: float,
        toroidal_mode: int,
        pitch_theta_derivative: float = 0.0,
    ) -> ToricRotDivMetric:
        """Return the full vacuum metric record consumed by ``t4_rotdiv``.

        ``equvac`` is affine in ``psi`` but shaped in ``theta``.  This method
        differentiates that input-only map analytically through second order
        and then follows ``t4_mettab`` literally.  In TORIC's vacuum branch
        the magnetic pitch is frozen to its plasma-edge value; callers pass
        that value explicitly so no solved TORIC field or metric dump enters
        the independent path.
        """

        psi = float(psi)
        theta = float(theta)
        if psi < 1.0 or psi > self.mesh.psimax_effective + 1.0e-13:
            raise ValueError("vacuum psi lies outside the effective vessel")
        sine = float(pitch_sine)
        cosine = float(pitch_cosine)
        if abs(sine * sine + cosine * cosine - 1.0) > 2.0e-12:
            raise ValueError("pitch sine/cosine are not unit normalized")

        span = float(self.mesh.psimax_effective - 1.0)
        fraction = (psi - 1.0) / span
        distance = float(self.wall_distance(theta))
        distance_theta = float(self.wall_distance_derivative(theta))
        distance_theta_theta = float(
            self.wall_distance_second_derivative(theta)
        )
        rho = self.data.plasma_radius_m + fraction * distance
        rho_psi = distance / span
        rho_theta = fraction * distance_theta
        rho_psi_theta = distance_theta / span
        rho_theta_theta = fraction * distance_theta_theta

        ctheta = math.cos(theta)
        stheta = math.sin(theta)
        r_m = self.data.major_radius_m + rho * ctheta
        r_psi_m = rho_psi * ctheta
        z_psi_m = rho_psi * stheta
        r_theta_m = rho_theta * ctheta - rho * stheta
        z_theta_m = rho_theta * stheta + rho * ctheta
        r_psi_psi_m = 0.0
        z_psi_psi_m = 0.0
        r_psi_theta_m = rho_psi_theta * ctheta - rho_psi * stheta
        z_psi_theta_m = rho_psi_theta * stheta + rho_psi * ctheta
        r_theta_theta_m = (
            (rho_theta_theta - rho) * ctheta - 2.0 * rho_theta * stheta
        )
        z_theta_theta_m = (
            (rho_theta_theta - rho) * stheta + 2.0 * rho_theta * ctheta
        )

        scale = float(self.length_unit_m)
        trhs = r_m / scale
        tdxp = r_psi_m / scale
        tdzp = z_psi_m / scale
        tdxt = r_theta_m / scale
        tdzt = z_theta_m / scale
        tdxpp = r_psi_psi_m / scale
        tdzpp = z_psi_psi_m / scale
        tdxtp = r_psi_theta_m / scale
        tdztp = z_psi_theta_m / scale
        tdxtt = r_theta_theta_m / scale
        tdztt = z_theta_theta_m / scale

        tj = tdxp * tdzt - tdzp * tdxt
        antau2 = tdxt * tdxt + tdzt * tdzt
        if tj <= 0.0 or antau2 <= 0.0 or trhs <= 0.0:
            raise ValueError("improper equvac metric")
        tgpol = tdxp * tdxt + tdzp * tdzt
        tntau = math.sqrt(antau2)
        tntovj = tntau / tj
        tgnsq = tgpol / antau2
        tdjp = (
            tdxpp * tdzt
            + tdztp * tdxp
            - tdxtp * tdzp
            - tdzpp * tdxt
        ) / tj
        tdjt = (
            tdxtp * tdzt
            + tdztt * tdxp
            - tdxtt * tdzp
            - tdztp * tdxt
        ) / tj
        tdntp = (tdxt * tdxtp + tdzt * tdztp) / antau2
        tdntt = (tdxt * tdxtt + tdzt * tdztt) / antau2
        tdgt = (
            tdxtp * tdxt
            + tdxtt * tdxp
            + tdztp * tdzt
            + tdztt * tdzp
        ) / antau2

        # In the vacuum t4_mettab freezes edge pitch and its theta
        # derivative.  The two benchmark equilibria have theta-constant edge
        # pitch, hence tdqp=tdqt=0 in this input-only reconstruction.
        tdqp = 0.0
        tdqt = float(pitch_theta_derivative)
        tkntau = math.sqrt(tdzt * tdzt + (cosine * tdxt) ** 2)
        cxtaup = complex(tdzt, -cosine * tdxt) / tkntau
        cxtaum = complex(tdzt, cosine * tdxt) / tkntau
        toroidal_mode = int(toroidal_mode)
        return ToricRotDivMetric(
            tcosq=cosine,
            tsinq=sine,
            tntau=tntau,
            trhs=trhs,
            tgnsq=tgnsq,
            tntovj=tntovj,
            tdxp=tdxp,
            tdxt=tdxt,
            tdzt=tdzt,
            tdntp=tdntp,
            tdntt=tdntt,
            tdgt=tdgt,
            tdjt=tdjt,
            tdqp=tdqp,
            tdqt=tdqt,
            tdztp=tdztp,
            tdxtp=tdxtp,
            tdztt=tdztt,
            tdxtt=tdxtt,
            tkntau=tkntau,
            cxtaup=cxtaup,
            cxtaum=cxtaum,
            akparn=toroidal_mode * cosine / trhs,
            akparm=sine / tntau,
            aketan=-toroidal_mode * sine / trhs,
            aketam=cosine / tntau,
            trjac=trhs * tj,
        )

    def discrete_antjy(self, ntt: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Literal translation of the sampled strap construction in antini."""

        ntt = int(ntt)
        if ntt < 8 or ntt % 2:
            raise ValueError("ntt must be an even integer >= 8")
        dtheta = TWO_PI / ntt
        theta = dtheta * np.arange(ntt, dtype=float)
        metric = self.antenna_metric(theta)
        tntau = metric["tntau"]
        center = int(self.data.antenna_center_theta_rad / dtheta) % ntt
        antjy = np.zeros(ntt, dtype=float)
        antjy[center] = 1.0
        length_up = 0.0
        length_down = 0.0
        for offset in range(1, ntt // 2 + 2):
            forward = (center + offset) % ntt
            previous = (forward - 1) % ntt
            length_up += 0.5 * (tntau[previous] + tntau[forward]) * dtheta
            if self.length_unit_m * length_up <= 0.5 * self.data.antenna_length_m:
                antjy[forward] = math.cos(
                    abs(self.data.antenna_antlc_dimensionless) * length_up
                )

            backward = (center - offset) % ntt
            following = (backward + 1) % ntt
            length_down += 0.5 * (tntau[following] + tntau[backward]) * dtheta
            if self.length_unit_m * length_down <= 0.5 * self.data.antenna_length_m:
                antjy[backward] = math.cos(
                    abs(self.data.antenna_antlc_dimensionless) * length_down
                )
        return antjy, metric

    def discrete_current_density(
        self, ntt: int
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        antjy, metric = self.discrete_antjy(ntt)
        current_density = antjy / (metric["trhs"] * metric["tntovj"])
        return antjy, current_density, metric

    def provenance(self) -> dict[str, Any]:
        return {
            "schema": "TORIC_EQUVAC_INPUT_GEOMETRY_V1",
            "case": self.case,
            "input_path": str(self.input_path),
            "length_unit_m": self.length_unit_m,
            "radial_mesh": asdict(self.mesh),
            "solution_derived_input_used": False,
        }

