"""Production routines selected from audit_toric_corote_physical_curl_20261111.py for the standalone distribution."""

from __future__ import annotations

import math

import numpy as np

from independent_analytic_hot_provider import IndependentAnalyticHotProvider

def cylindrical_field_and_curl(
    geometry: IndependentAnalyticHotProvider,
    psi: float,
    theta: float,
    mode: int,
    value: np.ndarray,
    derivative: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(E_R,E_phi,E_Z)`` and its physical cylindrical curl."""

    sine = float(geometry.value("tsinq", psi, theta).real)
    cosine = float(geometry.value("tcosq", psi, theta).real)
    sine_psi = float(geometry.value("tsinq", psi, theta, dpsi=1).real)
    cosine_psi = float(geometry.value("tcosq", psi, theta, dpsi=1).real)
    sin_theta = math.sin(theta)
    cos_theta = math.cos(theta)
    e_psi = np.asarray((cos_theta, 0.0, sin_theta))
    e_theta = np.asarray((-sin_theta, 0.0, cos_theta))
    e_phi = np.asarray((0.0, 1.0, 0.0))
    q_matrix = np.column_stack(
        (
            e_psi,
            cosine * e_theta - sine * e_phi,
            sine * e_theta + cosine * e_phi,
        )
    )
    q_psi = np.column_stack(
        (
            np.zeros(3),
            cosine_psi * e_theta - sine_psi * e_phi,
            sine_psi * e_theta + cosine_psi * e_phi,
        )
    )
    q_theta = np.column_stack(
        (
            e_theta,
            -cosine * e_psi,
            -sine * e_psi,
        )
    )
    cylindrical = q_matrix @ value
    cylindrical_psi = q_psi @ value + q_matrix @ derivative
    cylindrical_theta = q_theta @ value + q_matrix @ (1.0j * mode * value)

    minor_radius = float(geometry.physical.plasma_radius_m)
    radius = float(
        geometry.physical.major_radius_m
        + minor_radius * psi * cos_theta
    )
    d_dR = (
        cos_theta * cylindrical_psi / minor_radius
        - sin_theta * cylindrical_theta / (minor_radius * psi)
    )
    d_dZ = (
        sin_theta * cylindrical_psi / minor_radius
        + cos_theta * cylindrical_theta / (minor_radius * psi)
    )
    q_phi = radius * cylindrical[1]
    q_phi_R = cylindrical[1] + radius * d_dR[1]
    q_phi_Z = radius * d_dZ[1]
    toroidal_mode = int(geometry.toroidal_mode)
    curl = np.asarray(
        (
            (1.0j * toroidal_mode * cylindrical[2] - q_phi_Z) / radius,
            d_dZ[0] - d_dR[2],
            (q_phi_R - 1.0j * toroidal_mode * cylindrical[0]) / radius,
        ),
        dtype=np.complex128,
    )
    return cylindrical, curl

