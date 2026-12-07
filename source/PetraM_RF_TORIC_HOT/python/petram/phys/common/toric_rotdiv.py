"""Numerical translation of TORIC ``t4_rotdiv``/``copflr`` algebra.

The original TORIC array ``ctjflr(it, pol, channel)`` has shape ``(2, 3)``
at one theta point.  ``pol`` is the plus/minus circular polarization and the
three channels are ``(function, Fourier-m, d/dpsi)``.  It is not a 3x3 tensor
whose second index is a local electric-field component.

This module keeps that raw convention explicit.  The later geometry adapter
can feed these coefficients into the Petra-M R-Z block map.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ToricRotDivMetric:
    """One theta-point metric record required by ``t4_rotdiv``."""

    tcosq: float
    tsinq: float
    tntau: float
    trhs: float
    tgnsq: float
    tntovj: float
    tdxp: float
    tdxt: float
    tdzt: float
    tdntp: float
    tdntt: float
    tdgt: float
    tdjt: float
    tdqp: float
    tdqt: float
    tdztp: float
    tdxtp: float
    tdztt: float
    tdxtt: float
    tkntau: float
    cxtaup: complex
    cxtaum: complex
    akparn: float
    akparm: float
    aketan: float
    aketam: float
    trjac: float = 1.0


def _raw_ctj(metric: ToricRotDivMetric) -> np.ndarray:
    """Return raw ``ctjflr`` with shape ``(2, 3)``."""

    m = metric
    zsinnt = m.tsinq / m.tntau
    zcosnt = m.tcosq / m.tntau
    zccq = m.tcosq * m.tcosq
    zssq = m.tsinq * m.tsinq
    zcsq = m.tsinq * m.tcosq

    grart = m.tdxt / m.trhs
    grarp = m.tdxp / m.trhs - m.tgnsq * grart
    grantp = m.tdntp - m.tdgt + m.tgnsq * m.tdntt
    grajn = m.tdjt - m.tdntt
    graqp = m.tdqp - m.tgnsq * m.tdqt

    gmpe = zcosnt * m.tdqt + zsinnt * grart
    gmep = zsinnt * grajn
    gmee = m.tntovj * (zcsq * (grarp - grantp) + graqp)
    gmzp = zcosnt * grajn
    gmze = m.tntovj * (zssq * grarp + zccq * grantp)

    gnup = m.tntovj * (grarp + grantp)
    gnue = zcosnt * (grart + grajn) - zsinnt * m.tdqt

    # The two divergence rows used by t4_rotdiv.  Keeping them explicit makes
    # the channel order (function, m, d/dpsi) auditable.
    codive_1 = np.array(
        [gnup, -1j * m.tntovj * m.tgnsq, m.tntovj], dtype=np.complex128
    )
    codive_2 = np.array(
        [gnue + 1j * m.aketan, 1j * m.aketam, 0.0j], dtype=np.complex128
    )

    ctaupq = m.cxtaup * m.cxtaup
    ctaumq = m.cxtaum * m.cxtaum

    czpxtp = complex(m.tdztp, -m.tcosq * m.tdxtp) / m.tkntau
    czmxtp = complex(m.tdztp, m.tcosq * m.tdxtp) / m.tkntau
    czpxtt = complex(m.tdztt, -m.tcosq * m.tdxtt) / m.tkntau
    czmxtt = complex(m.tdztt, m.tcosq * m.tdxtt) / m.tkntau

    cdtpn = (
        m.tntovj * (czpxtp - m.tgnsq * czpxtt)
        + 1j * zcosnt * czpxtt
    )
    cdtmn = (
        m.tntovj * (czmxtp - m.tgnsq * czmxtt)
        - 1j * zcosnt * czmxtt
    )

    zkntsq = m.tkntau * m.tkntau
    dkntap = (m.tdzt * m.tdztp + zccq * m.tdxt * m.tdxtp) / zkntsq
    dkntat = (m.tdzt * m.tdztt + zccq * m.tdxt * m.tdxtt) / zkntsq
    dtpr = m.tntovj * (dkntap - m.tgnsq * dkntat)
    dtpi = zcosnt * dkntat
    cdtpd = complex(dtpr, dtpi)
    cdtmd = complex(dtpr, -dtpi)

    ctj = np.zeros((2, 3), dtype=np.complex128)
    ctj[0, 2] = m.tntovj * ctaupq
    ctj[1, 2] = m.tntovj * ctaumq
    ctj[0, 1] = (codive_1[1] + 1j * codive_2[1]) * ctaupq
    ctj[1, 1] = (codive_1[1] - 1j * codive_2[1]) * ctaumq
    ctj[0, 0] = (
        cdtpn * m.cxtaup
        + (codive_1[0] + 1j * codive_2[0] - 2.0 * cdtpd) * ctaupq
    )
    ctj[1, 0] = (
        cdtmn * m.cxtaum
        + (codive_1[0] - 1j * codive_2[0] - 2.0 * cdtmd) * ctaumq
    )
    return ctj


def toric_ctjflr(metric: ToricRotDivMetric) -> np.ndarray:
    """Return TORIC ``ctjflr`` in ``(plus/minus, function/m/dpsi)`` order."""

    return _raw_ctj(metric)


def toric_codive(
    metric: ToricRotDivMetric, *, nvrb: int = 3
) -> np.ndarray:
    """Return TORIC ``codive`` in ``(E,function/m/dpsi)`` order.

    This is the divergence table used by the Jiang--Povinelli--Wu vacuum
    term in ``t4_opevac``.  The Fourier multiplier ``m`` and radial
    derivative are intentionally *not* applied here.  For one Fourier mode,
    the scalar divergence is reconstructed as

    ``sum_j(codive[j,2]*dpsi(E_j) +
             (codive[j,0] + m*codive[j,1])*E_j)``.

    Keeping the three channels explicit prevents a local frozen-wave-vector
    approximation from entering the full-wave exterior operator.
    """

    if int(nvrb) not in (2, 3):
        raise ValueError("nvrb must be 2 or 3")
    m = metric
    zsinnt = m.tsinq / m.tntau
    zcosnt = m.tcosq / m.tntau
    grart = m.tdxt / m.trhs
    grarp = m.tdxp / m.trhs - m.tgnsq * grart
    grantp = m.tdntp - m.tdgt + m.tgnsq * m.tdntt
    grajn = m.tdjt - m.tdntt

    gnup = m.tntovj * (grarp + grantp)
    gnue = zcosnt * (grart + grajn) - zsinnt * m.tdqt
    result = np.zeros((int(nvrb), 3), dtype=np.complex128)
    result[0, 0] = complex(gnup, 0.0)
    result[0, 1] = complex(0.0, -m.tntovj * m.tgnsq)
    result[0, 2] = complex(m.tntovj, 0.0)
    result[1, 0] = complex(gnue, m.aketan)
    result[1, 1] = complex(0.0, m.aketam)
    if int(nvrb) == 3:
        gnuz = zsinnt * (grart + grajn) + zcosnt * m.tdqt
        result[2, 0] = complex(gnuz, m.akparn)
        result[2, 1] = complex(0.0, m.akparm)
    return result


def toric_corote(metric: ToricRotDivMetric, *, nvrb: int = 3) -> np.ndarray:
    """Return TORIC ``corote`` in ``(curl,E,function/m/dpsi)`` order.

    This is the literal algebra in ``t4_rotdiv``.  Keeping the three weak
    channels separate is essential: the Fourier multiplier and radial
    derivative are applied by the later spectral Galerkin contraction, not
    frozen into a pointwise wave vector.
    """

    if int(nvrb) not in (2, 3):
        raise ValueError("nvrb must be 2 or 3")
    m = metric
    zsinnt = m.tsinq / m.tntau
    zcosnt = m.tcosq / m.tntau
    zccq = m.tcosq * m.tcosq
    zssq = m.tsinq * m.tsinq
    zcsq = m.tsinq * m.tcosq

    grart = m.tdxt / m.trhs
    grarp = m.tdxp / m.trhs - m.tgnsq * grart
    grantp = m.tdntp - m.tdgt + m.tgnsq * m.tdntt
    grajn = m.tdjt - m.tdntt
    graqp = m.tdqp - m.tgnsq * m.tdqt

    gmpe = zcosnt * m.tdqt + zsinnt * grart
    gmep = zsinnt * grajn
    gmee = m.tntovj * (zcsq * (grarp - grantp) + graqp)
    gmzp = zcosnt * grajn
    gmze = m.tntovj * (zssq * grarp + zccq * grantp)

    result = np.zeros((3, 3, 3), dtype=np.complex128)
    result[0, 1, 0] = -complex(gmpe, m.akparn)
    result[0, 1, 1] = complex(0.0, -m.akparm)
    result[1, 0, 0] = complex(gmep, m.akparn)
    result[1, 0, 1] = complex(0.0, m.akparm)
    result[1, 1, 0] = complex(gmee, 0.0)
    result[2, 0, 0] = -complex(gmzp, m.aketan)
    result[2, 0, 1] = complex(0.0, -m.aketam)
    result[2, 1, 0] = complex(gmze, 0.0)
    result[2, 1, 1] = complex(0.0, -m.tntovj * m.tgnsq)
    result[2, 1, 2] = complex(m.tntovj, 0.0)

    if int(nvrb) == 3:
        gmpz = zcosnt * grart - zsinnt * m.tdqt
        gmez = m.tntovj * (zccq * grarp + zssq * grantp)
        gmzz = m.tntovj * (-zcsq * (grarp - grantp) + graqp)
        result[0, 2, 0] = complex(gmpz, m.aketan)
        result[0, 2, 1] = complex(0.0, m.aketam)
        result[1, 2, 0] = complex(-gmez, 0.0)
        result[1, 2, 1] = complex(0.0, m.tntovj * m.tgnsq)
        result[1, 2, 2] = complex(-m.tntovj, 0.0)
        result[2, 2, 0] = complex(gmzz, 0.0)
    return result


def toric_corote_parallel(metric: ToricRotDivMetric) -> np.ndarray:
    """Return the parallel-curl rows used by TTMP/mixed-electron terms."""

    return toric_corote(metric, nvrb=3)[2, :2, :]


def toric_flr_gram(
    ctjflr: np.ndarray,
    alpha: complex,
    trjac: float = 1.0,
) -> np.ndarray:
    """Return ``0.5*trjac*ctj^H*alpha*ctj`` for one polarization."""

    ctjflr = np.asarray(ctjflr, dtype=np.complex128)
    if ctjflr.shape != (3,):
        raise ValueError("one ctjflr polarization must have shape (3,)")
    return 0.5 * float(trjac) * np.outer(np.conjugate(ctjflr), ctjflr) * complex(alpha)


def toric_copflr(
    clbflr: np.ndarray,
    crhflr: np.ndarray,
    m_test: float,
    m_trial: float,
) -> np.ndarray:
    """Translate TORIC ``clbflr/crhflr`` into the ``copflr`` 2x2 blocks.

    The result has shape ``(2, 2, 2)``: circular polarization, row channel
    ``(psi,eta)``, and column channel ``(function,d/dpsi)``.  This is a direct
    transcription of the eight assignments in ``t4_operev`` and includes the
    distinct test/trial Fourier multipliers.
    """

    clbflr = np.asarray(clbflr, dtype=np.complex128)
    crhflr = np.asarray(crhflr, dtype=np.complex128)
    if clbflr.shape != (3, 3) or crhflr.shape != (3, 3):
        raise ValueError("clbflr and crhflr must both have shape (3, 3)")

    total = clbflr + crhflr
    difference = clbflr - crhflr

    def one(block: np.ndarray) -> np.ndarray:
        out = np.zeros((2, 2), dtype=np.complex128)
        out[0, 0] = (
            block[0, 0]
            + m_test * block[0, 1]
            + m_trial * block[1, 0]
            + m_test * m_trial * block[1, 1]
        )
        out[0, 1] = block[0, 2] + m_trial * block[1, 2]
        out[1, 0] = block[2, 0] + m_test * block[2, 1]
        out[1, 1] = block[2, 2]
        return out

    return np.stack((one(total), 1j * one(difference)))
