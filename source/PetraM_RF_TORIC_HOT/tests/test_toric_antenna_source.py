import unittest

import numpy as np

from petram.phys.common.toric_antenna_source import (
    ToricAntennaSource,
    _periodic_spectral_values,
    time_average_source_power_density,
    toric_local_basis,
)


class ToricAntennaSourceTests(unittest.TestCase):
    def make_source(self):
        ntt = 8
        theta = 2.0 * np.pi * np.arange(ntt) / ntt
        weighted = 0.7 + 0.2 * np.cos(theta) - 0.1j * np.sin(2.0 * theta)
        full_modes = np.arange(-ntt // 2, ntt // 2)
        full_coefficients = np.fft.fftshift(np.fft.fft(weighted)) / ntt
        keep = (full_modes >= -2) & (full_modes <= 2)
        retained_modes = full_modes[keep]
        retained_coefficients = full_coefficients[keep]
        im_values = np.arange(1, retained_modes.size + 1)
        rhs_indices = 1 + 2 * (1 + (im_values - 1) * 3)
        tdxt = -np.sin(theta)
        tdzt = np.cos(theta)
        sin_q = np.full(ntt, 0.3)
        cos_q = np.full(ntt, np.sqrt(1.0 - 0.3**2))
        basis = toric_local_basis(tdxt, tdzt, sin_q, cos_q)
        return ToricAntennaSource(
            theta_nodes=theta,
            metric_factor_nodes=1.4 + 0.1 * np.cos(theta),
            local_basis_nodes=basis,
            full_modes=full_modes,
            full_coefficients=full_coefficients,
            retained_modes=retained_modes,
            retained_coefficients=retained_coefficients,
            retained_rhs=1.0j * retained_coefficients,
            retained_im=im_values,
            retained_rhs_indices_1based=rhs_indices,
            antenna_rz_nodes=np.column_stack(
                (2.0 + 0.3 * np.cos(theta), 0.3 * np.sin(theta))
            ),
        ), weighted

    def test_toric_basis_is_left_handed_and_eta_is_mapped(self):
        basis = toric_local_basis(0.0, 1.0, 0.3, np.sqrt(1.0 - 0.3**2))
        np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=2.0e-15)
        self.assertAlmostEqual(float(np.linalg.det(basis)), -1.0, places=14)
        np.testing.assert_allclose(
            basis[:, 1],
            [0.0, -0.3, np.sqrt(1.0 - 0.3**2)],
            atol=2.0e-15,
        )

    def test_even_grid_real_interpolation_keeps_nyquist_mode_real(self):
        count = 8
        theta_nodes = 2.0 * np.pi * np.arange(count) / count
        nodes = np.cos(0.5 * count * theta_nodes)
        theta = np.linspace(0.0, 2.0 * np.pi, 37, endpoint=False)
        interpolated = _periodic_spectral_values(nodes, theta)
        self.assertTrue(np.isrealobj(interpolated))
        np.testing.assert_allclose(
            interpolated,
            np.cos(0.5 * count * theta),
            atol=3.0e-15,
        )
        np.testing.assert_allclose(
            _periodic_spectral_values(nodes, theta_nodes), nodes, atol=3.0e-15
        )

    def test_real_spectral_first_derivative_including_nyquist(self):
        count = 8
        theta_nodes = 2.0 * np.pi * np.arange(count) / count
        nodes = (
            np.cos(2.0 * theta_nodes)
            + 0.3 * np.sin(3.0 * theta_nodes)
            + 0.2 * np.cos(4.0 * theta_nodes)
        )
        theta = np.linspace(0.0, 2.0 * np.pi, 37, endpoint=False)
        expected = (
            -2.0 * np.sin(2.0 * theta)
            + 0.9 * np.cos(3.0 * theta)
            - 0.8 * np.sin(4.0 * theta)
        )
        np.testing.assert_allclose(
            _periodic_spectral_values(
                nodes, theta, derivative_order=1
            ),
            expected,
            atol=8.0e-15,
        )

    def test_full_spectrum_and_exact_rhs_vector(self):
        source, weighted = self.make_source()
        np.testing.assert_allclose(
            source.weighted_current(source.theta_nodes, retained=False),
            weighted,
            atol=2.0e-15,
        )
        rhs = source.modal_rhs_vector()
        expected = np.zeros_like(rhs)
        expected[source.retained_rhs_indices_1based - 1] = source.retained_rhs
        np.testing.assert_allclose(rhs, expected, atol=0.0)
        self.assertEqual(np.count_nonzero(rhs), source.retained_modes.size)

    def test_current_back_projection_has_only_eta_component(self):
        source, _ = self.make_source()
        angle = np.linspace(0.0, 2.0 * np.pi, 17, endpoint=False)
        basis = source.local_basis(angle)
        current = source.current_rphiz(angle)
        local = np.einsum("...jk,...j->...k", basis, current)
        np.testing.assert_allclose(local[:, 0], 0.0, atol=2.0e-14)
        np.testing.assert_allclose(local[:, 2], 0.0, atol=2.0e-14)
        np.testing.assert_allclose(local[:, 1], source.eta_current(angle), atol=2.0e-14)

    def test_physical_antenna_trace_maps_back_to_toric_theta(self):
        source, _ = self.make_source()
        np.testing.assert_allclose(
            source.theta_from_rz(source.antenna_rz_nodes),
            source.theta_nodes,
            atol=2.0e-15,
        )
        expected_theta = 2.5 * 2.0 * np.pi / source.theta_nodes.size
        midpoint = source.antenna_rz(expected_theta)
        self.assertAlmostEqual(
            source.theta_from_rz(midpoint),
            expected_theta,
            places=14,
        )

    def test_polygon_inverse_is_affine_on_every_segment(self):
        source, _ = self.make_source()
        count = source.theta_nodes.size
        dtheta = 2.0 * np.pi / count
        fractions = np.asarray((0.17, 0.43, 0.81))
        for segment in range(count):
            start = source.antenna_rz_nodes[segment]
            delta = (
                source.antenna_rz_nodes[(segment + 1) % count] - start
            )
            points = start + fractions[:, None] * delta
            expected = np.mod((segment + fractions) * dtheta, 2.0 * np.pi)
            np.testing.assert_allclose(
                source.theta_from_polygon_rz(points),
                expected,
                atol=2.0e-15,
            )

    def test_power_normalization_and_source_work(self):
        self.assertAlmostEqual(ToricAntennaSource.power_scale(2.0, 8.0), 2.0)
        electric = np.asarray([[2.0 + 1.0j, 0.0j, -1.0j]])
        current = np.asarray([[3.0 - 2.0j, 0.0j, 4.0 + 1.0j]])
        expected = 0.5 * np.real(np.vdot(electric[0], current[0]))
        np.testing.assert_allclose(
            time_average_source_power_density(electric, current), [expected]
        )

    def test_reduced_2p5d_current_preserves_sheet_work(self):
        source, _ = self.make_source()
        theta = np.linspace(0.0, 2.0 * np.pi, 17, endpoint=False)
        radius = 2.1 + 0.2 * np.cos(theta)
        current = source.current_rphiz(theta)
        poloidal, toroidal = source.reduced_current(theta, radius)
        electric = np.stack(
            (
                0.4 + 0.2j * np.sin(theta),
                -0.3j + 0.1 * np.cos(2.0 * theta),
                0.7 * np.sin(theta) - 0.15j,
            ),
            axis=-1,
        )
        physical = radius * np.sum(np.conjugate(electric) * current, axis=-1)
        reduced = (
            np.sum(np.conjugate(electric[:, (0, 2)]) * poloidal, axis=-1)
            + np.conjugate(radius * electric[:, 1]) * toroidal
        )
        np.testing.assert_allclose(reduced, physical, atol=2.0e-14)

        omega = 2.0 * np.pi * 28.0e6
        weak_poloidal, weak_toroidal = source.reduced_weak_source(
            theta, radius, omega
        )
        np.testing.assert_allclose(weak_poloidal, 1.0j * omega * poloidal)
        np.testing.assert_allclose(weak_toroidal, 1.0j * omega * toroidal)

    def test_reduced_current_rejects_invalid_radius_and_frequency(self):
        source, _ = self.make_source()
        with self.assertRaises(ValueError):
            source.reduced_current(0.0, 0.0)
        with self.assertRaises(ValueError):
            source.reduced_weak_source(0.0, 2.0, -1.0)

    def test_toric_equivalent_current_matches_independent_formula(self):
        source, _ = self.make_source()
        theta = (
            2.0
            * np.pi
            * (np.arange(24, dtype=float) + 0.37)
            / 24.0
        )
        radius = source.antenna_rz(theta)[:, 0]
        omega = 2.0 * np.pi * 28.0e6
        jacobian_scale = 0.20209811960987686
        light_speed = 2.9979e8
        expected = (
            (omega / light_speed) ** 2
            / jacobian_scale
            * source.weighted_current(theta)
            / (radius * source.polygon_line_jacobian(theta))
        )
        np.testing.assert_allclose(
            source.toric_equivalent_eta_current(
                theta,
                radius,
                omega,
                jacobian_scale,
                light_speed_m_s=light_speed,
            ),
            expected,
            rtol=2.0e-15,
            atol=0.0,
        )

    def test_toric_equivalent_reduced_source_preserves_eta_work(self):
        source, _ = self.make_source()
        theta = np.linspace(0.03, 2.0 * np.pi - 0.03, 29)
        radius = source.antenna_rz(theta)[:, 0]
        omega = 2.0 * np.pi * 7.0e6
        jacobian_scale = 0.003157783118904326
        basis = source.local_basis(theta)
        eta_current = source.toric_equivalent_eta_current(
            theta, radius, omega, jacobian_scale
        )
        current = eta_current[:, None] * basis[:, :, 1]
        poloidal, toroidal = source.reduced_toric_weak_source(
            theta,
            radius,
            omega,
            jacobian_scale,
            local_basis=basis,
        )
        electric = (
            (0.4 - 0.2j) * np.exp(3.0j * theta)
        )[:, None] * basis[:, :, 1]
        physical = 1.0j * omega * radius * np.sum(
            np.conjugate(electric) * current, axis=1
        )
        reduced = (
            np.sum(
                np.conjugate(electric[:, (0, 2)]) * poloidal,
                axis=1,
            )
            + np.conjugate(radius * electric[:, 1]) * toroidal
        )
        np.testing.assert_allclose(reduced, physical, rtol=2.0e-14)

        scalar_poloidal, scalar_toroidal = (
            source.reduced_toric_weak_source(
                float(theta[0]),
                float(radius[0]),
                omega,
                jacobian_scale,
                local_basis=basis[0],
            )
        )
        self.assertEqual(np.asarray(scalar_poloidal).shape, (2,))
        self.assertEqual(np.asarray(scalar_toroidal).shape, ())
        self.assertTrue(np.isfinite(scalar_poloidal).all())
        self.assertTrue(np.isfinite(scalar_toroidal))

        for invalid_scale in (0.0, -1.0, np.nan):
            with self.assertRaises(ValueError):
                source.toric_equivalent_eta_current(
                    theta[0], radius[0], omega, invalid_scale
                )


if __name__ == "__main__":
    unittest.main()

