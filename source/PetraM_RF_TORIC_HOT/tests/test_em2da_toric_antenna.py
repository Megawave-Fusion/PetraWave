"""Production-coefficient tests for the EM2Da TORIC current sheet."""

import unittest

import numpy as np

from petram.phys.common.toric_antenna_source import (
    ToricAntennaSource,
    toric_local_basis,
)

try:
    import petram.mfem_config as mfem_config

    mfem_config.use_parallel = False
    from petram.phys.em2da.em2da_toric_antenna import (
        EM2Da_ToricAntenna,
        _ToricAntennaPoloidal,
        _ToricAntennaToroidal,
    )

    MFEM_IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - optional MFEM test
    EM2Da_ToricAntenna = None
    _ToricAntennaPoloidal = None
    _ToricAntennaToroidal = None
    MFEM_IMPORT_ERROR = repr(exc)


def make_source():
    count = 8
    theta = 2.0 * np.pi * np.arange(count) / count
    weighted = 0.7 + 0.2 * np.cos(theta) - 0.1j * np.sin(2.0 * theta)
    full_modes = np.arange(-count // 2, count // 2)
    full_coefficients = np.fft.fftshift(np.fft.fft(weighted)) / count
    keep = (full_modes >= -2) & (full_modes <= 2)
    modes = full_modes[keep]
    coefficients = full_coefficients[keep]
    im_values = np.arange(1, modes.size + 1)
    theta_radius = 0.3
    basis = toric_local_basis(
        -np.sin(theta),
        np.cos(theta),
        np.full(count, 0.3),
        np.full(count, np.sqrt(1.0 - 0.3**2)),
    )
    return ToricAntennaSource(
        theta_nodes=theta,
        metric_factor_nodes=1.4 + 0.1 * np.cos(theta),
        local_basis_nodes=basis,
        full_modes=full_modes,
        full_coefficients=full_coefficients,
        retained_modes=modes,
        retained_coefficients=coefficients,
        retained_rhs=1.0j * coefficients,
        retained_im=im_values,
        retained_rhs_indices_1based=1 + 2 * (1 + (im_values - 1) * 3),
        antenna_rz_nodes=np.column_stack(
            (
                2.0 + theta_radius * np.cos(theta),
                theta_radius * np.sin(theta),
            )
        ),
    )


@unittest.skipIf(EM2Da_ToricAntenna is None, MFEM_IMPORT_ERROR)
class EM2DaToricAntennaTests(unittest.TestCase):
    def test_both_electric_spaces_receive_a_load(self):
        node = EM2Da_ToricAntenna()
        source = make_source()
        node.set_toric_antenna_source(source)
        self.assertTrue(node.has_lf_contribution(0))
        self.assertTrue(node.has_lf_contribution(1))
        self.assertFalse(node.has_lf_contribution(2))

    def test_production_coefficients_equal_audited_reduced_source(self):
        source = make_source()
        omega = 2.0 * np.pi * 28.0e6
        coefficients = {
            "p_real": _ToricAntennaPoloidal(source, omega, True),
            "p_imag": _ToricAntennaPoloidal(source, omega, False),
            "t_real": _ToricAntennaToroidal(source, omega, True),
            "t_imag": _ToricAntennaToroidal(source, omega, False),
        }
        for theta in np.linspace(0.0, 2.0 * np.pi, 19, endpoint=False):
            point = source.antenna_rz(theta)
            basis = source.local_basis(theta)
            expected_p, expected_t = source.reduced_weak_source(
                theta, point[0], omega, local_basis=basis
            )
            actual_p = coefficients["p_real"].EvalValue(point) + 1.0j * (
                coefficients["p_imag"].EvalValue(point)
            )
            actual_t = coefficients["t_real"].EvalValue(point) + 1.0j * (
                coefficients["t_imag"].EvalValue(point)
            )
            np.testing.assert_allclose(actual_p, expected_p, atol=2.0e-8)
            np.testing.assert_allclose(actual_t, expected_t, atol=2.0e-8)

    def test_strict_toric_coefficients_use_operator_normalization(self):
        source = make_source()
        omega = 2.0 * np.pi * 28.0e6
        jacobian_scale = 0.20209811960987686
        coefficients = {
            "p_real": _ToricAntennaPoloidal(
                source, omega, True, jacobian_scale, 2.9979e8
            ),
            "p_imag": _ToricAntennaPoloidal(
                source, omega, False, jacobian_scale, 2.9979e8
            ),
            "t_real": _ToricAntennaToroidal(
                source, omega, True, jacobian_scale, 2.9979e8
            ),
            "t_imag": _ToricAntennaToroidal(
                source, omega, False, jacobian_scale, 2.9979e8
            ),
        }
        count = source.theta_nodes.size
        dtheta = 2.0 * np.pi / count
        for sample in range(19):
            segment = sample % count
            fraction = 0.13 + 0.71 * ((sample + 0.5) / 19.0)
            theta = (segment + fraction) * dtheta
            point = (
                source.antenna_rz_nodes[segment]
                + fraction
                * (
                    source.antenna_rz_nodes[(segment + 1) % count]
                    - source.antenna_rz_nodes[segment]
                )
            )
            basis = source.local_basis(theta)
            expected_p, expected_t = source.reduced_toric_weak_source(
                theta,
                point[0],
                omega,
                jacobian_scale,
                local_basis=basis,
            )
            actual_p = coefficients["p_real"].EvalValue(point) + 1.0j * (
                coefficients["p_imag"].EvalValue(point)
            )
            actual_t = coefficients["t_real"].EvalValue(point) + 1.0j * (
                coefficients["t_imag"].EvalValue(point)
            )
            np.testing.assert_allclose(actual_p, expected_p, rtol=2.0e-13)
            np.testing.assert_allclose(actual_t, expected_t, rtol=2.0e-13)

        node = EM2Da_ToricAntenna()
        node.set_toric_antenna_source(
            source, operator_jacobian_scale=jacobian_scale
        )
        self.assertEqual(node._toric_operator_jacobian_scale, jacobian_scale)


if __name__ == "__main__":
    unittest.main()
