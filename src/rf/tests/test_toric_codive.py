"""Unit checks for the explicit TORIC divergence-channel map."""

import numpy as np

from petram.phys.common.toric_rotdiv import ToricRotDivMetric, toric_codive


def metric() -> ToricRotDivMetric:
    return ToricRotDivMetric(
        tcosq=0.8,
        tsinq=0.6,
        tntau=1.7,
        trhs=2.3,
        tgnsq=0.2,
        tntovj=1.4,
        tdxp=0.9,
        tdxt=-0.4,
        tdzt=1.1,
        tdntp=0.7,
        tdntt=-0.15,
        tdgt=0.05,
        tdjt=0.12,
        tdqp=0.03,
        tdqt=-0.09,
        tdztp=0.2,
        tdxtp=-0.1,
        tdztt=-0.3,
        tdxtt=0.25,
        tkntau=1.2,
        cxtaup=0.7 + 0.2j,
        cxtaum=0.7 - 0.2j,
        akparn=0.31,
        akparm=-0.22,
        aketan=0.17,
        aketam=0.28,
        trjac=1.9,
    )


def test_codive_literal_channels():
    m = metric()
    result = toric_codive(m)
    grart = m.tdxt / m.trhs
    grarp = m.tdxp / m.trhs - m.tgnsq * grart
    grantp = m.tdntp - m.tdgt + m.tgnsq * m.tdntt
    grajn = m.tdjt - m.tdntt
    zsinnt = m.tsinq / m.tntau
    zcosnt = m.tcosq / m.tntau
    expected = np.zeros((3, 3), dtype=np.complex128)
    expected[0] = (
        m.tntovj * (grarp + grantp),
        -1j * m.tntovj * m.tgnsq,
        m.tntovj,
    )
    expected[1] = (
        zcosnt * (grart + grajn) - zsinnt * m.tdqt + 1j * m.aketan,
        1j * m.aketam,
        0.0,
    )
    expected[2] = (
        zsinnt * (grart + grajn) + zcosnt * m.tdqt + 1j * m.akparn,
        1j * m.akparm,
        0.0,
    )
    np.testing.assert_allclose(result, expected, rtol=0.0, atol=0.0)


def test_two_component_branch_is_prefix():
    full = toric_codive(metric(), nvrb=3)
    reduced = toric_codive(metric(), nvrb=2)
    np.testing.assert_array_equal(reduced, full[:2])


if __name__ == "__main__":
    test_codive_literal_channels()
    test_two_component_branch_is_prefix()
    print("toric_codive PASS")
