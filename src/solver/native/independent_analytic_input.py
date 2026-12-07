"""Production routines selected from independent_analytic_input.py for the standalone distribution."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import hashlib

import math

from pathlib import Path

import re

from typing import Any

import numpy as np

TWO_PI = 2.0 * np.pi


TORIC_LIGHT_SPEED_M_S = 2.9979e8


ASSIGNMENT = re.compile(
    r"^\s*([A-Za-z][A-Za-z0-9_]*)(?:\((\d+)\))?\s*=\s*(.*?)\s*$"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _parse_value(text: str) -> Any:
    value = text.strip().rstrip(",").strip()
    lower = value.lower()
    if lower in (".true.", "true"):
        return True
    if lower in (".false.", "false"):
        return False
    if (
        len(value) >= 2
        and value[0] in ("'", '"')
        and value[-1] == value[0]
    ):
        return value[1:-1]
    normalized = value.replace("D", "E").replace("d", "e")
    try:
        if any(token in normalized for token in (".", "e", "E")):
            return float(normalized)
        return int(normalized)
    except ValueError:
        return value


def parse_simple_namelist(path: Path) -> dict[str, Any]:
    """Read the scalar/indexed assignments used by the benchmark inputs."""

    result: dict[str, Any] = {}
    with path.open(encoding="utf-8") as stream:
        for raw in stream:
            line = raw.split("!", 1)[0].strip()
            if not line or line.startswith("&") or line == "/":
                continue
            match = ASSIGNMENT.match(line)
            if match is None:
                raise ValueError(f"unsupported namelist line in {path}: {raw.rstrip()}")
            name = match.group(1).lower()
            index = match.group(2)
            value = _parse_value(match.group(3))
            key = f"{name}({index})" if index is not None else name
            if key in result:
                raise ValueError(f"duplicate namelist assignment {key} in {path}")
            result[key] = value
    return result


@dataclass(frozen=True)
class AnalyticCaseInput:
    case: str
    frequency_hz: float
    toroidal_mode: int
    major_radius_m: float
    plasma_radius_m: float
    antenna_offset_m: float
    wall_outer_m: float
    wall_top_m: float
    wall_inner_m: float
    wall_bottom_m: float
    antenna_length_m: float
    antenna_antlc_dimensionless: float
    antenna_center_theta_rad: float
    magnetic_field_t: float
    plasma_current_a: float
    elongation: float
    triangularity: float
    axis_shift_m: float
    input_path: str
    input_sha256: str
    reconstructed_input: bool

    @classmethod
    def from_torica_input(cls, case: str, path: Path) -> "AnalyticCaseInput":
        values = parse_simple_namelist(path)
        if int(values["igsmhd"]) != 0:
            raise ValueError(f"{case}: only analytic igsmhd=0 is supported")
        if abs(float(values["aellip"]) - 1.0) > 1.0e-14:
            raise ValueError(f"{case}: independent v1 requires aellip=1")
        if abs(float(values["strian"])) > 1.0e-14:
            raise ValueError(f"{case}: independent v1 requires strian=0")
        if abs(float(values["ashift"])) > 1.0e-14:
            raise ValueError(f"{case}: independent v1 requires ashift=0")
        header = path.read_text(encoding="utf-8").splitlines()[:4]
        reconstructed = any("Reconstructed" in line for line in header)
        return cls(
            case=case,
            frequency_hz=float(values["freqcy"]),
            toroidal_mode=int(values["nphi"]),
            major_radius_m=0.01 * float(values["rtor"]),
            plasma_radius_m=0.01 * float(values["rplasm"]),
            antenna_offset_m=0.01 * float(values["dist_plaant"]),
            wall_outer_m=0.01 * float(values["dist_plawall(1)"]),
            wall_top_m=0.01 * float(values["dist_plawall(2)"]),
            wall_inner_m=0.01 * float(values["dist_plawall(3)"]),
            wall_bottom_m=0.01 * float(values["dist_plawall(4)"]),
            antenna_length_m=0.01 * float(values["antlen"]),
            antenna_antlc_dimensionless=float(values["antlc"]),
            antenna_center_theta_rad=math.radians(float(values["theant"])),
            magnetic_field_t=float(values["bzero"]),
            plasma_current_a=1.0e3 * float(values["aicurr"]),
            elongation=float(values["aellip"]),
            triangularity=float(values["strian"]),
            axis_shift_m=0.01 * float(values["ashift"]),
            input_path=str(path.resolve()),
            input_sha256=sha256(path),
            reconstructed_input=reconstructed,
        )

    @property
    def psi_antenna(self) -> float:
        return 1.0 + self.antenna_offset_m / self.plasma_radius_m

    @property
    def wall_harmonics_m(self) -> tuple[float, float, float, float]:
        outer = self.wall_outer_m
        top = self.wall_top_m
        inner = self.wall_inner_m
        bottom = self.wall_bottom_m
        return (
            0.25 * (outer + top + inner + bottom),
            0.5 * (outer - inner),
            0.25 * (outer - top + inner - bottom),
            0.5 * (top - bottom),
        )

    @property
    def psi_wall_outboard(self) -> float:
        return 1.0 + self.wall_outer_m / self.plasma_radius_m

    def physical_identity(self) -> dict[str, Any]:
        identity = asdict(self)
        for key in (
            "case",
            "frequency_hz",
            "toroidal_mode",
            "input_path",
            "input_sha256",
            "reconstructed_input",
        ):
            identity.pop(key)
        return identity

    def to_json_dict(self) -> dict[str, Any]:
        result = asdict(self)
        d0, d1, d2, d3 = self.wall_harmonics_m
        length_unit_m = TORIC_LIGHT_SPEED_M_S / (TWO_PI * self.frequency_hz)
        result["derived"] = {
            "psi_plasma_edge": 1.0,
            "psi_antenna_exact_physical": self.psi_antenna,
            "psi_wall_outboard": self.psi_wall_outboard,
            "wall_distance_harmonics_m": {
                "d0": d0,
                "d1": d1,
                "d2": d2,
                "d3": d3,
            },
            "toric_length_unit_c_over_omega_m": length_unit_m,
            "antenna_cosine_wavenumber_per_m": (
                abs(self.antenna_antlc_dimensionless) / length_unit_m
            ),
            "antenna_envelope": (
                "cos(abs(kappa)*(s-s0)) for periodic arc distance "
                "<= antenna_length/2, otherwise 0"
            ),
        }
        return result

