'''
   local-K plasma:
'''
from petram.phys.common.rf_dispersion_lkplasma import (vtable_data0,
                                                       default_kpe_option,
                                                       kpe_options,
                                                       term_options,
                                                       default_term_option)

from petram.phys.common.rf_dispersion_coldplasma import (col_model_options,
                                                         default_col_model,)


from petram.phys.phys_const import mu0, epsilon0
from petram.phys.numba_coefficient import (func_to_numba_coeff_scalar,
                                           func_to_numba_coeff_vector,
                                           func_to_numba_coeff_matrix)
from petram.phys.vtable import VtableElement, Vtable
from petram.mfem_config import use_parallel
import numpy as np

from petram.phys.phys_model import PhysCoefficient, VectorPhysCoefficient
from petram.phys.phys_model import MatrixPhysCoefficient, Coefficient_Evaluator
from petram.phys.em2da.em2da_base import EM2Da_Bdry, EM2Da_Domain

import petram.debug as debug
dprint1, dprint2, dprint3 = debug.init_dprints('EM2Da_LocalKPlasma')

if use_parallel:
    import mfem.par as mfem
else:
    import mfem.ser as mfem

vtable_data = vtable_data0.copy()
vtable_data.extend([
    ('t_mode', VtableElement('t_mode', type="float",
                             guilabel='m',
                             default=0.0,
                             tip="mode number")), ])


'''
Expansion of matrix is as follows

               [e_rz  e_12 ][Erz ]
[Wrz, Wphx] =  [           ][    ] = Wrz e_rz Erz + Wrz e_12 Ephi
               [e_21  e_phi][Ephx]

                                + Wphi e_21 Erz + Wphi*e_phi*Ephi


  Erz = Er e_r + Ez e_z
  Ephx = rho Ephi
'''

kpe_alg_options = ["std", "em2da"]


def domain_constraints():
    return [EM2Da_LocalKPlasma]


class EM2Da_LocalKPlasma(EM2Da_Domain):
    vt = Vtable(vtable_data)

    @classmethod
    def fancy_menu_name(cls):
        return "HotPlasma(local-k)"

    @classmethod
    def fancy_tree_name(cls):
        return "LocalKPlasma"

    def has_bf_contribution(self, kfes):
        if kfes == 0:
            return True
        elif kfes == 1:
            return True
        else:
            return False

    def has_mixed_contribution(self):
        return True

    def get_mixedbf_loc(self):
        '''
        r, c, and flag1, flag2 of MixedBilinearForm
           flag1 : take transpose
           flag2 : take conj
        '''
        return [(0, 1, 1, 1), (1, 0, 1, 1), ]  # (0, 1, -1, 1)]

    def attribute_set(self, v):
        EM2Da_Domain.attribute_set(self, v)
        v["kpe_mode"] = default_kpe_option
        v["kpe_alg"] = kpe_alg_options[0]
        v["col_model"] = default_col_model
        v["lk_terms"] = None
        return v

    def config_terms(self, evt):
        from petram.phys.common.rf_lk_term_panel import ask_rf_lk_terms

        self.vt.preprocess_params(self)
        #B, dens_e, t_e, dens_i, t_i, t_c, masses, charges, kpakpe, kpevec, mmode
        ret = self.vt.make_value_or_expression(self)
        charges = ret[7]

        num_ions = len(charges)
        win = evt.GetEventObject()
        value = ask_rf_lk_terms(win, num_ions, self.lk_terms)
        self.lk_terms = value

    def panel1_param(self):
        panels = super(EM2Da_LocalKPlasma, self).panel1_param()
        panels.append(["kpe mode", None, 1, {"values": kpe_options}])
        panels.append(["kpe alg.", None, 1, {"values": kpe_alg_options}])
        panels.append(["col. model", None, 1, {"values": col_model_options}])
        panels.extend([  # ["contributions", "", 2, None],
            [None, None, 341, {"label": "Customize terms",
                               "func": "config_terms",
                               "sendevent": True,
                               "noexpand": True}], ])

        return panels

    def get_panel1_value(self):
        values = super(EM2Da_LocalKPlasma, self).get_panel1_value()
        values.extend([self.kpe_mode, self.kpe_alg, self.col_model, self])
        return values

    def import_panel1_value(self, v):
        check = super(EM2Da_LocalKPlasma, self).import_panel1_value(v[:-4])
        self.kpe_mode = v[-4]
        self.kpe_alg = v[-3]
        self.col_model = v[-2]
        #self.lk_terms = v[-2]
        return check

    @property
    def jited_coeff(self):
        return self._jited_coeff

    def compile_coeffs(self):
        self._jited_coeff = self.get_coeffs()

    def get_coeffs(self):
        freq, omega = self.get_root_phys().get_freq_omega()
        cnorm = self.get_root_phys().get_coeff_norm()

        B, dens_e, t_e, dens_i, t_i, t_c, masses, charges, kpakpe, kpevec, mmode = self.vt.make_value_or_expression(
            self)
        ind_vars = self.get_root_phys().ind_vars
        kpe_mode = self.kpe_mode
        kpe_alg = self.kpe_alg

        from petram.phys.common.rf_dispersion_lkplasma import value2flags

        num_ions = len(charges)
        terms = value2flags(num_ions, self.lk_terms)

        from petram.phys.common.rf_dispersion_lkplasma import build_coefficients
        coeff1, coeff2, coeff3 = build_coefficients(ind_vars, omega, B, t_c,  dens_e, t_e,
                                                            dens_i, t_i, masses, charges, kpakpe, kpevec,
                                                            kpe_mode, self.col_model, cnorm,
                                                            self._global_ns, self._local_ns,
                                                            kpe_alg=kpe_alg, sdim=2, mmode=mmode,
                                                            terms=terms)

        return coeff1, coeff2, coeff3, mmode

    def toric_flr_element_matrix(
        self,
        ctj_plus,
        ctj_minus,
        Q,
        grad_psi,
        rho,
        lambda_i,
        values,
        d_r_values,
        d_z_values,
        weights,
        *,
        celdbw=0.0j,
        eta_multiplier=0.0j,
        test_values=None,
        test_d_r_values=None,
        test_d_z_values=None,
    ):
        """Return one TORIC FLR element block for a custom MFEM integrator.

        The standard local-k assembly below remains unchanged: it adds the
        local hot response through ``VectorFEMassIntegrator`` and
        ``MassIntegrator``.  TORIC's ion FLR response is a separate
        first-order operator, so a production MFEM path must insert this
        block in addition to the local mass terms.  The inputs are kept
        explicit here because a mirror R-Z mesh needs a geometry adapter to
        provide ``ctjflr``, the local basis ``Q``, and ``grad_psi``.

        ``values`` and derivative arrays have shape ``(nq, 3, ndof)`` and
        ``weights`` include the cylindrical quadrature Jacobian.  In the
        mirror ``m=0`` reduction, leave ``eta_multiplier`` at zero.  A
        nonzero value must only be supplied when the second TORIC coordinate
        has been represented by a Fourier or equivalent spectral factor.
        """

        from petram.phys.common.toric_flr_weak_form import make_toric_flr_weak_form

        weak = make_toric_flr_weak_form(
            ctj_plus,
            ctj_minus,
            Q,
            grad_psi,
            rho,
            lambda_i,
            celdbw=celdbw,
            eta_multiplier=eta_multiplier,
        )
        return weak.element_matrix(
            values,
            d_r_values,
            d_z_values,
            weights,
            test_values=test_values,
            test_d_r_values=test_d_r_values,
            test_d_z_values=test_d_z_values,
        )

    def make_toric_flr_integrators(
        self,
        ctj_plus,
        ctj_minus,
        Q,
        grad_psi,
        rho,
        lambda_i,
        *,
        cylindrical_measure=True,
        nd_fd_fraction=1.0e-6,
    ):
        """Build the four explicit EM2Da TORIC-FLR block integrators.

        The returned dictionary is keyed by ``(test_kind, trial_kind)`` and
        contains the four blocks needed by a 2D mixed formulation:

        ``("nd", "nd")``
            poloidal H(curl) test and trial;
        ``("h1_phi", "h1_phi")``
            toroidal scalar test and trial;
        ``("nd", "h1_phi")`` and ``("h1_phi", "nd")``
            the two mixed blocks.

        This is an opt-in factory.  It does not register integrators in the
        existing assembly path.  In particular, ``ctj_plus`` and
        ``ctj_minus`` must already be the post-geometry ``(3,3)`` operators
        consumed by :class:`ToricFLRIntegrator`; raw TORIC ``ctjflr`` has
        shape ``(2,3)`` and must not be passed here.  The conversion from
        ``t4_rotdiv``/``copflr`` to these R-Z operators remains a separate,
        geometry-dependent adapter for the mirror model.
        """

        from petram.phys.common.toric_flr_mfem import ToricFLRIntegrator

        common = dict(
            ctj_plus=ctj_plus,
            ctj_minus=ctj_minus,
            Q=Q,
            grad_psi=grad_psi,
            rho=rho,
            lambda_i=lambda_i,
            cylindrical_measure=cylindrical_measure,
            nd_fd_fraction=nd_fd_fraction,
        )
        return {
            ("nd", "nd"): ToricFLRIntegrator(
                **common, trial_kind="nd", test_kind="nd"
            ),
            ("h1_phi", "h1_phi"): ToricFLRIntegrator(
                **common, trial_kind="h1_phi", test_kind="h1_phi"
            ),
            ("nd", "h1_phi"): ToricFLRIntegrator(
                **common, trial_kind="h1_phi", test_kind="nd"
            ),
            ("h1_phi", "nd"): ToricFLRIntegrator(
                **common, trial_kind="nd", test_kind="h1_phi"
            ),
        }

    def make_toric_dieltn_matrix_coefficient(self, evaluator, *, scale=1.0 + 0.0j):
        """Create an opt-in MFEM coefficient for the local TORIC tensor.

        ``evaluator`` must be a callable such as
        :class:`ToricDieltnPointwiseEvaluator`.  The returned coefficient
        exposes one real or imaginary part at a time, selected with
        ``set_realimag_mode``.  No existing local-k coefficient is replaced
        by this helper; the caller must deliberately pass the returned object
        to an MFEM integrator and choose the Petra-M normalization ``scale``.
        """

        from petram.phys.common.toric_dieltn_mfem import (
            ToricDieltnMatrixCoefficient,
        )

        return ToricDieltnMatrixCoefficient(evaluator, scale=scale)

    def make_toric_dieltn_mass_integrator(
        self,
        evaluator,
        *,
        scale=1.0 + 0.0j,
        cylindrical_measure=True,
    ):
        """Create the pointwise local-hot R-Z mass integrator.

        This is the stable production option for spatially varying analytic
        or interpolated TORIC coefficients; it evaluates the tensor directly
        at MFEM quadrature points instead of relying on a Python matrix
        coefficient nested inside MFEM's native vector mass integrator.
        """

        from petram.phys.common.toric_dieltn_mfem import (
            ToricDieltnMassIntegrator,
        )

        integrator = ToricDieltnMassIntegrator(
            evaluator,
            scale=scale,
            cylindrical_measure=cylindrical_measure,
        )
        if not hasattr(self, "_toric_live_integrators"):
            self._toric_live_integrators = []
        self._toric_live_integrators.append(integrator)
        return integrator

    def set_toric_flr_data(
        self,
        ctj_plus,
        ctj_minus,
        Q,
        grad_psi,
        rho,
        lambda_i,
        *,
        cylindrical_measure=True,
        nd_fd_fraction=1.0e-6,
    ):
        """Store explicit pointwise data for opt-in production FLR assembly.

        Values may be constants, Python callables, or MFEM coefficients.  The
        method is intentionally separate from ``attribute_set``: existing
        cases have no FLR data and therefore cannot accidentally turn this
        operator on during a restart or parameter scan.
        """

        self._toric_flr_data = dict(
            ctj_plus=ctj_plus,
            ctj_minus=ctj_minus,
            Q=Q,
            grad_psi=grad_psi,
            rho=rho,
            lambda_i=lambda_i,
            cylindrical_measure=cylindrical_measure,
            nd_fd_fraction=nd_fd_fraction,
        )

    def _get_toric_flr_data(self):
        if not hasattr(self, "_toric_flr_data"):
            raise RuntimeError(
                "set_toric_flr_data must be called before opt-in FLR assembly"
            )
        return self._toric_flr_data

    def add_toric_flr_bf_contribution(self, a, *, real=True, kfes=0):
        """Register one explicit diagonal FLR block in an MFEM BilinearForm."""

        data = self._get_toric_flr_data()
        blocks = self.make_toric_flr_integrators(**data)
        if kfes == 0:
            key = ("nd", "nd")
        elif kfes == 1:
            key = ("h1_phi", "h1_phi")
        else:
            raise ValueError("EM2Da has only kfes=0 (ND) and kfes=1 (H1_phi)")
        integrator = blocks[key]
        integrator.set_realimag_mode("real" if real else "imag")
        if not hasattr(self, "_toric_live_integrators"):
            self._toric_live_integrators = []
        self._toric_live_integrators.append(integrator)
        a.AddDomainIntegrator(integrator)
        return integrator

    def add_toric_flr_mix_contribution(self, mbf, r, c, *, real=True):
        """Register one explicit FLR block in an MFEM MixedBilinearForm."""

        data = self._get_toric_flr_data()
        blocks = self.make_toric_flr_integrators(**data)
        # MFEM's MixedBilinearForm(first, second) receives trial first and
        # test second.  The model's (r,c), however, is the physical row/col
        # order; therefore the dictionary key (test,trial) is reversed here.
        key = {(0, 1): ("h1_phi", "nd"), (1, 0): ("nd", "h1_phi")}.get((r, c))
        if key is None:
            raise ValueError("EM2Da mixed FLR block must have (r,c)=(0,1) or (1,0)")
        integrator = blocks[key]
        integrator.set_realimag_mode("real" if real else "imag")
        if not hasattr(self, "_toric_live_integrators"):
            self._toric_live_integrators = []
        self._toric_live_integrators.append(integrator)
        mbf.AddDomainIntegrator(integrator)
        return integrator

    def add_bf_contribution(self, engine, a, real=True, kfes=0):
        coeff1, coeff2, coeff3, mmode = self.jited_coeff
        self.set_integrator_realimag_mode(real)

        invmu = coeff2.inv()
        coeff4 = coeff1 + coeff3

        eps11 = coeff4[[0, 2], [0, 2]]
        eps22 = coeff4[1, 1]

        def invmu_x_r(ptx, invmu):
            return invmu[0, 0]*ptx[0]

        def invmu_o_r(ptx, invmu):
            return invmu[0, 0]/ptx[0]

        def invmu_o_r_tt(ptx, invmu):
            return invmu[0, 0]/ptx[0]*mmode*mmode

        def eps11_x_r(ptx, eps11_):
            return eps11_*ptx[0]

        def eps22_o_r(ptx, eps22_):
            return eps22_/ptx[0]

        if kfes == 0:  # ND element (Epoloidal)
            if real:
                dprint1("Add ND contribution(real)" + str(self._sel_index))
            else:
                dprint1("Add ND contribution(imag)" + str(self._sel_index))

            se_x_r = func_to_numba_coeff_matrix(eps11_x_r, shape=(2, 2),
                                                complex=True,
                                                dependency=(eps11,))
            imu_x_r = func_to_numba_coeff_scalar(invmu_x_r,
                                                 complex=True,
                                                 dependency=(invmu,))

            self.add_integrator(engine, 'mur', imu_x_r,
                                a.AddDomainIntegrator,
                                mfem.CurlCurlIntegrator)
            self.add_integrator(engine, 'sigma_epsilonr', se_x_r,
                                a.AddDomainIntegrator,
                                mfem.VectorFEMassIntegrator)

            if mmode != 0:
                imu_o_r_2 = func_to_numba_coeff_scalar(invmu_o_r_tt,
                                                       complex=True,
                                                       dependency=(invmu,))

                self.add_integrator(engine, 'mur', imu_o_r_2,
                                    a.AddDomainIntegrator,
                                    mfem.VectorFEMassIntegrator)

        elif kfes == 1:  # H1 element (Etoroidal)
            if real:
                dprint1("Add H1 contribution(real)" + str(self._sel_index))
            else:
                dprint1("Add H1 contribution(imag)" + str(self._sel_index))

            se_o_r = func_to_numba_coeff_scalar(eps22_o_r,
                                                complex=True,
                                                dependency=(eps22,))
            imv_o_r_1 = func_to_numba_coeff_scalar(invmu_o_r,
                                                   complex=True,
                                                   dependency=(invmu,))

            self.add_integrator(engine, 'mur', imv_o_r_1,
                                a.AddDomainIntegrator,
                                mfem.DiffusionIntegrator)
            self.add_integrator(engine, 'epsilonr', se_o_r,
                                a.AddDomainIntegrator,
                                mfem.MassIntegrator)
        else:
            pass

    def add_mix_contribution(self, engine, mbf, r, c, is_trans, real=True):
        if real:
            dprint1("Add mixed contribution(real)" + "(" + str(r) + "," + str(c) + ')'
                    + str(self._sel_index))
        else:
            dprint1("Add mixed contribution(imag)" + "(" + str(r) + "," + str(c) + ')'
                    + str(self._sel_index))

        coeff1, coeff2, coeff3, mmode = self.jited_coeff
        self.set_integrator_realimag_mode(real)

        invmu = coeff2.inv()
        coeff4 = coeff1 + coeff3

        eps12 = coeff4[[0, 2], 1]
        eps21 = coeff4[1, [0, 2]]

        def iinvmu_o_r_t(ptx, invmu):
            return 1j*invmu[0, 0]/ptx[0]*mmode
        imv_o_r_3 = func_to_numba_coeff_scalar(iinvmu_o_r_t,
                                               complex=True,
                                               dependency=(invmu,))

        se_21 = eps21
        se_12 = eps12

        if r == 1 and c == 0:

            # if  is_trans:
            # (a_vec dot u_vec, v_scalar)
            itg = mfem.MixedDotProductIntegrator
            self.add_integrator(engine, 'sigma_epsilon_21', se_21,
                                mbf.AddDomainIntegrator, itg)
            # (-a u_vec, div v_scalar)
            itg = mfem.MixedVectorWeakDivergenceIntegrator
            self.add_integrator(engine, 'mur', imv_o_r_3,
                                mbf.AddDomainIntegrator, itg)

        else:
            itg = mfem.MixedVectorProductIntegrator
            self.add_integrator(engine, 'sigma_epsilon_12', se_12,
                                mbf.AddDomainIntegrator, itg)

            # (a grad u_scalar, v_vec)

            itg = mfem.MixedVectorGradientIntegrator
            self.add_integrator(engine, 'mur', imv_o_r_3,
                                mbf.AddDomainIntegrator, itg)

    def add_domain_variables(self, v, n, suffix, ind_vars):
        from petram.helper.variables import add_constant

        if len(self._sel_index) == 0:
            return

        freq, omega = self.get_root_phys().get_freq_omega()
        B, dens_e, t_e, dens_i, t_i, t_c, masses, charges, kpakpe, kpevec, mmode = self.vt.make_value_or_expression(
            self)

        kpe_mode = self.kpe_mode
        kpe_alg = self.kpe_alg

        add_constant(v, 'm_mode', suffix, np.float64(mmode),
                     domains=self._sel_index,
                     gdomain=self._global_ns)

        from petram.phys.common.rf_dispersion_lkplasma import value2flags

        num_ions = len(charges)
        terms = value2flags(num_ions, self.lk_terms)

        from petram.phys.common.rf_dispersion_lkplasma import build_variables

        ss = self.parent.parent.name()+'_'+self.name()  # phys module name + name
        ret = build_variables(v, ss, ind_vars,
                              omega, B, t_c,  dens_e, t_e,
                              dens_i, t_i, masses, charges,
                              kpakpe, kpevec, kpe_mode, kpe_alg, self.col_model,
                              self._global_ns, self._local_ns,
                              sdim=2, terms=terms)

        from petram.phys.common.rf_dispersion_lkplasma import add_domain_variables_common
        add_domain_variables_common(self, ret, v, suffix, ind_vars)

        var = ['r', 'phi', 'z']
        self.do_add_matrix_component_expr(v, suffix, ind_vars, var, 'epsilonr')
        self.do_add_matrix_component_expr(v, suffix, ind_vars, var, 'mur')
        self.do_add_matrix_component_expr(v, suffix, ind_vars, var, 'sigma')

        return
