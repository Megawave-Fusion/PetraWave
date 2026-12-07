import unittest

import numpy as np

from petram.phys.common.toric_poloidal_hot import (
    build_toric_poloidal_hot_banded_modal_kernel,
    build_toric_poloidal_hot_kernel,
    build_toric_poloidal_hot_modal_kernel,
    toric_flr_channel_matrices,
    toric_hot_channel_matrices,
    toric_local_dielectric,
    toric_raw_ctj_to_branches,
)
from petram.phys.common.toric_ttmp_weak_form import (
    toric_channel_matrices_to_dense,
    toric_dense_to_channel_matrices,
    toric_mixed_electron_channel_matrices,
    toric_ttmp_channel_matrices,
)


class ToricPoloidalHotTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(8675309)
        self.raw_ctj = rng.normal(size=(2, 3)) + 1.0j * rng.normal(size=(2, 3))
        self.corote = rng.normal(size=(2, 3)) + 1.0j * rng.normal(size=(2, 3))
        angle = 0.37
        self.Q = np.asarray(
            (
                (np.cos(angle), -np.sin(angle), 0.0),
                (np.sin(angle), np.cos(angle), 0.0),
                (0.0, 0.0, 1.0),
            )
        )

    def test_channel_dense_round_trip(self):
        rng = np.random.default_rng(42)
        channels = rng.normal(size=(3, 3, 3, 3))
        channels = channels + 1.0j * rng.normal(size=channels.shape)
        dense = toric_channel_matrices_to_dense(channels)
        np.testing.assert_array_equal(
            toric_dense_to_channel_matrices(dense), channels
        )
        for a in range(3):
            for b in range(3):
                np.testing.assert_array_equal(
                    dense[3 * a:3 * a + 3, 3 * b:3 * b + 3],
                    channels[a, b],
                )

    def test_flr_channels_match_literal_two_branch_gram(self):
        lambda_i = 0.21 - 0.03j
        rho = -0.12 + 0.07j
        celdbw = 0.0 + 0.015j
        measure = 1.83
        actual = toric_flr_channel_matrices(
            self.raw_ctj,
            lambda_i,
            rho,
            celdbw=celdbw,
            coefficient_measure=measure,
            Q=self.Q,
        )
        branches = toric_raw_ctj_to_branches(self.raw_ctj)
        expected = np.zeros_like(actual)
        for branch, coefficient in zip(
            branches, (lambda_i + celdbw, rho + celdbw)
        ):
            mapped = np.asarray(
                [branch[:, :, channel] @ self.Q.T for channel in range(3)]
            )
            for a in range(3):
                for b in range(3):
                    expected[a, b] += (
                        0.5 * measure * coefficient
                        * np.conjugate(mapped[a]).T @ mapped[b]
                    )
        np.testing.assert_allclose(actual, expected, rtol=2.0e-15, atol=2.0e-15)

    def test_total_is_signed_dielectric_plus_all_extended_terms(self):
        values = dict(
            raw_ctj=self.raw_ctj,
            corote=self.corote,
            lambda_i=0.18 + 0.02j,
            rho=0.09 - 0.01j,
            clbe=0.04 + 0.03j,
            cxie=-0.02 + 0.01j,
            akparn=2.7,
            akparm=0.13,
            epsilon_R=2.1 + 0.4j,
            epsilon_L=1.7 - 0.2j,
            epsilon_P=-4.2 + 0.8j,
            celdbw=0.006j,
            coefficient_measure=1.25,
        )
        terms = toric_hot_channel_matrices(**values)
        np.testing.assert_allclose(
            terms["total"],
            terms["zero_order"] + terms["flr"] + terms["ttmp"]
            + terms["mixed_electron"],
            rtol=1.0e-15,
            atol=1.0e-15,
        )
        np.testing.assert_allclose(
            terms["zero_order"][0, 0],
            -1.25 * toric_local_dielectric(
                values["epsilon_R"], values["epsilon_L"], values["epsilon_P"]
            ),
        )
        np.testing.assert_allclose(
            terms["ttmp"],
            toric_ttmp_channel_matrices(
                self.corote, values["clbe"], 1.25
            ),
        )
        np.testing.assert_allclose(
            terms["mixed_electron"],
            toric_mixed_electron_channel_matrices(
                self.corote,
                values["cxie"],
                values["akparn"],
                values["akparm"],
                1.25,
            ),
        )

    def test_builder_retains_trial_mode_dependence_and_requires_ibw_data(self):
        ntheta = 16
        theta = 2.0 * np.pi * np.arange(ntheta) / ntheta
        modes = np.arange(-3, 4)
        raw = np.broadcast_to(self.raw_ctj, (ntheta, 2, 3)).copy()
        corote = np.broadcast_to(self.corote, (ntheta, 2, 3)).copy()
        mode_grid = modes[:, None]
        theta_grid = theta[None, :]
        lambda_i = 0.1 + 0.01 * mode_grid + 0.002j * np.cos(theta_grid)
        rho = np.broadcast_to(0.2 + 0.01j * np.sin(theta_grid), lambda_i.shape)
        clbe = 0.04 - 0.003j * mode_grid + 0.0 * theta_grid
        cxie = -0.02 + 0.001 * mode_grid + 0.002j * np.sin(theta_grid)
        common = dict(
            theta=theta,
            modes=modes,
            raw_ctj=raw,
            corote=corote,
            lambda_i=lambda_i,
            rho=rho,
            clbe=clbe,
            cxie=cxie,
            akparn=2.5 + 0.1 * np.cos(theta),
            akparm=0.12 + 0.01 * np.sin(theta),
            epsilon_R=2.0 + 0.02 * mode_grid + 0.0 * theta_grid,
            epsilon_L=1.5 - 0.01j * mode_grid + 0.0 * theta_grid,
            epsilon_P=3.0 + 0.005 * mode_grid**2 + 0.0 * theta_grid,
        )
        with self.assertRaisesRegex(ValueError, "celdbw is required"):
            build_toric_poloidal_hot_kernel(
                **common, ibw_landau_enabled=True
            )
        kernel, components = build_toric_poloidal_hot_kernel(
            **common,
            celdbw=0.004j * (1.0 + 0.02 * mode_grid) + 0.0 * theta_grid,
            ibw_landau_enabled=True,
            return_components=True,
        )
        self.assertEqual(kernel.local_matrices.shape, (7, 16, 9, 9))
        np.testing.assert_allclose(
            kernel.local_matrices,
            sum(components[name] for name in (
                "zero_order", "flr", "ttmp", "mixed_electron"
            )),
            rtol=1.0e-15,
            atol=1.0e-15,
        )
        self.assertGreater(
            np.linalg.norm(kernel.local_matrices[0] - kernel.local_matrices[-1]),
            0.0,
        )

    def test_native_banded_modal_kernel_matches_dense_then_mask(self):
        rng = np.random.default_rng(20261027)
        ntheta = 16
        theta = 2.0 * np.pi * np.arange(ntheta) / ntheta
        modes = np.arange(-2, 3)
        nmodes = modes.size
        raw = (
            rng.normal(size=(ntheta, 2, 3))
            + 1.0j * rng.normal(size=(ntheta, 2, 3))
        )
        corote = (
            rng.normal(size=(ntheta, 2, 3))
            + 1.0j * rng.normal(size=(ntheta, 2, 3))
        )
        mode_grid = modes[:, None]
        theta_grid = theta[None, :]
        common = dict(
            theta=theta,
            modes=modes,
            raw_ctj=raw,
            corote=corote,
            lambda_i=0.12 + 0.004 * mode_grid + 0.01j * np.cos(theta_grid),
            rho=-0.08 + 0.003j * mode_grid + 0.007 * np.sin(theta_grid),
            clbe=0.03 + 0.002 * mode_grid + 0.004j * np.cos(theta_grid),
            cxie=-0.015 + 0.001 * mode_grid + 0.003j * np.sin(theta_grid),
            akparn=2.4 + 0.02 * mode_grid + 0.05 * np.cos(theta_grid),
            akparm=0.11 - 0.003 * mode_grid + 0.01 * np.sin(theta_grid),
            epsilon_R=2.0 + 0.01 * mode_grid + 0.02j * np.cos(theta_grid),
            epsilon_L=1.5 - 0.02j * mode_grid + 0.03 * np.sin(theta_grid),
            epsilon_P=-3.0 + 0.02 * mode_grid + 0.01j * np.sin(theta_grid),
            celdbw=0.002j * (1.0 + 0.03 * mode_grid) + 0.0 * theta_grid,
            coefficient_measure=(
                1.2 + 0.05 * np.cos(theta_grid) + 0.01 * mode_grid
            ),
        )
        _, dense_components = build_toric_poloidal_hot_modal_kernel(
            **common, return_components=True
        )
        mode_difference = np.abs(modes[:, None] - modes[None, :])
        modal_field = (
            rng.normal(size=(nmodes, 6))
            + 1.0j * rng.normal(size=(nmodes, 6))
        )
        for component in (
            "zero_order", "flr", "ttmp", "mixed_electron", "total"
        ):
            full = build_toric_poloidal_hot_banded_modal_kernel(
                **common, bandwidth=4, component=component
            )
            np.testing.assert_allclose(
                full.to_dense(), dense_components[component],
                rtol=3.0e-14, atol=3.0e-13,
            )
            np.testing.assert_allclose(
                full.apply_modal(modal_field),
                np.einsum("aibj,bj->ai", dense_components[component], modal_field),
                rtol=3.0e-14, atol=3.0e-13,
            )
            narrow = build_toric_poloidal_hot_banded_modal_kernel(
                **common, bandwidth=2, component=component
            )
            expected = dense_components[component] * (
                mode_difference <= 2
            )[:, None, :, None]
            np.testing.assert_allclose(
                narrow.to_dense(), expected, rtol=3.0e-14, atol=3.0e-13
            )


if __name__ == "__main__":
    unittest.main()
