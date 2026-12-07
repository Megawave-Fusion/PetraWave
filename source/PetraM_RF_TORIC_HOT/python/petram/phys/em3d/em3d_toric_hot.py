"""Petra-M EM3D domains for the TORIC FLR and SSFW approximations."""

from __future__ import annotations

import numpy as np

from petram.phys.vtable import Vtable
from petram.phys.phys_const import epsilon0, mu0
from petram.phys.coefficient import MCoeff
from petram.phys.em3d.em3d_base import EM3D_Domain
from petram.phys.common.rf_dispersion_lkplasma import vtable_data0
from petram.phys.common.toric_3d import (
    Toric3DFLRBackend,
    Toric3DMatrixCoefficient,
    Toric3DPMLMatrixCoefficient,
    Toric3DSpatialMatrixCoefficient,
    Toric3DSSFWBackend,
    pml_transform_direction,
    pml_transform_divergence,
    profile_from_vtable,
)

from petram.mfem_config import use_parallel
if use_parallel:
    import mfem.par as mfem
else:
    import mfem.ser as mfem

import petram.debug as debug
dprint1, dprint2, dprint3 = debug.init_dprints("EM3D_TORIC_HOT")


def domain_constraints():
    return [EM3D_ToricFLR, EM3D_ToricSSFW]


class _EM3D_ToricHotBase(EM3D_Domain):
    """Shared EM3D assembly and profile plumbing."""

    allow_custom_intorder = True
    vt = Vtable(vtable_data0.copy())
    backend = None
    model_name = "TORIC"

    @classmethod
    def fancy_tree_name(cls):
        return cls.__name__.replace("EM3D_", "")

    def get_possible_child(self):
        from .em3d_pml import EM3D_LinearPML
        return [EM3D_LinearPML]

    def attribute_set(self, v):
        v = super().attribute_set(v)
        # TORIC's IFLR=0 SSFW branch initializes nhrm=41.  Keep the
        # production default aligned with that local t4_direl_hot closure;
        # users can lower it explicitly for exploratory runs.
        v["toric_nhrms"] = 41
        v["toric_flr_job"] = 1
        # ``mixed`` is opt-in and must be selected before Petra-M allocates
        # the root finite-element spaces.  The legacy/default value keeps
        # every existing single-field case unchanged.
        v["toric_flr_discretization"] = "explicit"
        v["toric_flr_boundary_flux"] = True
        return v

    def is_toric_flr_mixed_mode(self):
        """Whether this domain participates in the engine-level 13-block FLR.

        ``set_toric_flr_operator(discretization=...)`` stores the same value
        in the public attribute and the private assembly cache.  The public
        attribute is also serializable in a Petra-M model, which lets the
        root EM3D module expose its H1 auxiliary spaces before preprocessing.
        SSFW never enables this path.
        """

        return (
            self.model_name == "TORIC-FLR"
            and str(getattr(
                self,
                "toric_flr_discretization",
                getattr(self, "_toric_flr_discretization", "explicit"),
            )).lower() == "mixed"
        )

    def _toric_mixed_names(self):
        root = self.get_root_phys()
        suffix = root.dep_vars_suffix
        base = tuple(getattr(root, "_toric_flr_aux_base", ()))
        return [name + suffix for name in base]

    def _toric_mixed_operator(self):
        if not self.is_toric_flr_mixed_mode():
            raise RuntimeError("the TORIC domain is not in mixed FLR mode")
        if not hasattr(self, "_toric_flr_operator"):
            raise RuntimeError(
                "mixed TORIC-FLR mode requires set_toric_flr_operator(...) "
                "before Petra-M matrix assembly"
            )
        from petram.phys.common.toric_flr_3d_mixed import (
            Toric3DFieldMassIntegrator,
            Toric3DWeakDirectionalDerivativeIntegrator,
        )
        return self._mapped_toric_flr_operator(), (
            Toric3DFieldMassIntegrator,
            Toric3DWeakDirectionalDerivativeIntegrator,
        )

    @staticmethod
    def _mixed_alpha(value, celdbw):
        """Return ``(value+celdbw)/2`` while preserving point callables."""

        if callable(value) or callable(celdbw):
            return lambda point: 0.5 * (
                value(point) if callable(value) else value
            ) + 0.5 * (
                celdbw(point) if callable(celdbw) else celdbw
            )
        return 0.5 * (value + celdbw)

    @staticmethod
    def _scale_mixed_value(value, scale):
        """Scale a constant or spatial TORIC coefficient for SI assembly."""

        scale = float(scale)
        if callable(value):
            return lambda point: scale * value(point)
        return scale * value

    def _toric_energy_scale(self):
        r"""Map TORIC's ``c/omega``-normalized functional to Petra-M SI.

        TORIC normalizes every length by ``c/omega``.  Matching its vacuum
        curl term to Petra-M's ``mu0^-1 curl-curl`` term gives the common
        functional multiplier ``1/(mu0*k0)``.  A TORIC energy coefficient
        integrated with normalized volume therefore maps to
        ``k0**2/mu0 = epsilon0*omega**2`` in physical volume.  The FLR,
        TTMP, and mixed-electron blocks enter TORIC with a positive sign;
        the zero-order dielectric is separately assembled with the usual
        negative ``-epsilon0*omega**2`` sign.
        """

        _, omega = self.get_root_phys().get_freq_omega()
        cnorm = self.get_root_phys().get_coeff_norm()
        return float(epsilon0 * omega * omega * cnorm)

    def _mixed_field_descriptor(self, name):
        """Map a global auxiliary name to the mixed assembler descriptor."""

        names = self._toric_mixed_names()
        root = self.get_root_phys()
        e_name = "E" + root.dep_vars_suffix
        if name == e_name:
            return "E", None, 0
        for idir, prefix in enumerate(("G_eta_", "G_psi_")):
            for component in range(3):
                if name == prefix + "xyz"[component] + root.dep_vars_suffix:
                    return "G", component, idir + 1
        return None

    def _selected_element_attributes(self):
        """Return the domain attribute filter used by custom FLR integrators."""

        selected = list(getattr(self, "_sel_index", []))
        if not selected or -1 in selected:
            return None
        return tuple(int(value) for value in selected)

    def _add_mixed_energy_integrators(
        self,
        form,
        *,
        test_index=None,
        trial_index=None,
        test_kind,
        trial_kind,
        test_component=None,
        trial_component=None,
        channel_test=0,
        channel_trial=0,
        real=True,
    ):
        """Add the two circular-branch ``T^H alpha T`` blocks to ``form``."""

        from petram.phys.common.toric_flr_3d_mixed import (
            Toric3DFieldMassIntegrator,
            Toric3DPhysicalMatrixMassIntegrator,
        )

        operator = self._mapped_toric_flr_operator()
        celdbw = operator.get("celdbw", 0.0j)
        eta_multiplier = operator.get("eta_multiplier", 0.0j)
        auxiliary_basis = operator.get("auxiliary_basis")
        cylindrical_measure = bool(operator.get("cylindrical_measure", False))
        element_attributes = self._selected_element_attributes()
        energy_scale = self._toric_energy_scale()
        alpha_plus = self._scale_mixed_value(
            self._mixed_alpha(operator["lambda_i"], celdbw), energy_scale
        )
        alpha_minus = self._scale_mixed_value(
            self._mixed_alpha(operator["rho"], celdbw), energy_scale
        )
        mode = "real" if real else "imag"
        for ctj, alpha in (
            (operator["ctj_plus"], alpha_plus),
            (operator["ctj_minus"], alpha_minus),
        ):
            integrator = Toric3DFieldMassIntegrator(
                ctj,
                operator["Q"],
                alpha,
                test_kind=test_kind,
                trial_kind=trial_kind,
                test_component=test_component,
                trial_component=trial_component,
                channel_test=channel_test,
                channel_trial=channel_trial,
                eta_multiplier=eta_multiplier,
                auxiliary_basis=auxiliary_basis,
                cylindrical_measure=cylindrical_measure,
                element_attributes=element_attributes,
            )
            integrator.set_realimag_mode(mode)
            form.AddDomainIntegrator(integrator)

        # TTMP and mixed-electron terms are supplied after the TORIC local
        # circular algebra and geometry map have been evaluated.  They are
        # explicit E/G channel blocks, not additional scalar dielectric
        # entries.  Keeping the block key visible here is important: in a
        # genuine 3-D solve the Fourier derivative is represented by G_eta,
        # not by one globally fixed integer m.
        if test_index is None or trial_index is None:
            return
        for key in ("ttmp_blocks", "mixed_electron_blocks"):
            blocks = operator.get(key, {}) or {}
            matrix = blocks.get((int(test_index), int(trial_index)))
            if matrix is None:
                continue
            matrix = self._scale_mixed_value(matrix, energy_scale)
            mapped = Toric3DPhysicalMatrixMassIntegrator(
                matrix,
                test_kind=test_kind,
                trial_kind=trial_kind,
                test_component=test_component,
                trial_component=trial_component,
                auxiliary_basis=auxiliary_basis,
                cylindrical_measure=cylindrical_measure,
                element_attributes=element_attributes,
            )
            mapped.set_realimag_mode(mode)
            form.AddDomainIntegrator(mapped)

    def _mixed_field_index(self, name):
        """Return the 0..6 energy-block index for a mixed field name."""

        desc = self._mixed_field_descriptor(name)
        if desc is None:
            return None
        if desc[0] == "E":
            return 0
        return 1 + (int(desc[2]) - 1) * 3 + int(desc[1])

    def _add_mixed_weak_integrator(
        self, form, idir, component, *, real=True
    ):
        """Add one H1-test/H(curl)-trial weak derivative constraint."""

        from petram.phys.common.toric_flr_3d_mixed import (
            Toric3DWeakDirectionalDerivativeIntegrator,
        )

        operator = self._mapped_toric_flr_operator()
        direction = operator["grad_eta"] if idir == 0 else operator["grad_psi"]
        direction_factor = (
            complex(operator.get("eta_derivative_factor", -1.0j))
            if idir == 0 else 1.0 + 0.0j
        )
        divergence = (
            operator.get("div_grad_eta", 0.0)
            if idir == 0 else operator.get("div_grad_psi", 0.0)
        )
        integrator = Toric3DWeakDirectionalDerivativeIntegrator(
            direction,
            component,
            sign=-1.0,
            direction_factor=direction_factor,
            direction_divergence=divergence,
            auxiliary_basis=operator.get("auxiliary_basis"),
            auxiliary_basis_gradient=operator.get("auxiliary_basis_gradient"),
            differentiate_projected_field=bool(
                operator.get("differentiate_projected_field", False)
            ),
            cylindrical_measure=bool(
                operator.get("cylindrical_measure", False)
            ),
            element_attributes=self._selected_element_attributes(),
        )
        integrator.set_realimag_mode("real" if real else "imag")
        form.AddDomainIntegrator(integrator)

    @property
    def jited_coeff(self):
        if not hasattr(self, "_jited_coeff"):
            self._jited_coeff = self.get_coeffs()
        return self._jited_coeff

    def compile_coeffs(self):
        self._jited_coeff = self.get_coeffs()

    def get_coeffs(self):
        _, omega = self.get_root_phys().get_freq_omega()
        cnorm = self.get_root_phys().get_coeff_norm()
        values = self.vt.make_value_or_expression(self)
        profile = profile_from_vtable(
            values,
            self.get_root_phys().ind_vars,
            self._local_ns,
            self._global_ns,
        )
        backend = self.backend
        if self.model_name == "TORIC-FLR":
            backend = Toric3DFLRBackend(
                jobflr=int(getattr(self, "toric_flr_job", 1))
            )
        elif self.model_name == "TORIC-SSFW":
            backend = Toric3DSSFWBackend(
                n_harmonics=int(getattr(self, "toric_nhrms", 41))
            )
        if backend is None:
            raise RuntimeError("a TORIC hot domain must define backend")
        self._toric_profile = profile
        self._toric_backend = backend

        local_tensor_provider = getattr(
            self, "_toric_local_tensor_provider", None
        )
        if local_tensor_provider is None:
            epsilon = Toric3DMatrixCoefficient(
                profile,
                backend,
                omega,
                scale=-epsilon0 * omega * omega * cnorm,
            )
        else:
            epsilon = Toric3DSpatialMatrixCoefficient(
                local_tensor_provider,
                scale=-epsilon0 * omega * omega * cnorm,
            )
        ind_vars = self.get_root_phys().ind_vars
        mur = MCoeff(
            3, np.eye(3), ind_vars, self._local_ns, self._global_ns,
            return_complex=True, scale=mu0 / cnorm,
        )
        sigma = MCoeff(
            3, np.zeros((3, 3)), ind_vars, self._local_ns, self._global_ns,
            return_complex=True, scale=-1j * omega * cnorm,
        )
        return epsilon, mur, sigma

    def make_PML_coeff(self, coeff):
        """Keep the pointwise TORIC coefficient compatible with EM3D PML."""

        if isinstance(
            coeff, (Toric3DMatrixCoefficient, Toric3DSpatialMatrixCoefficient)
        ):
            pmls = self.get_pml()
            if len(pmls) > 2:
                raise RuntimeError("multiple PML domains are not supported")
            if len(pmls) == 1:
                return Toric3DPMLMatrixCoefficient(
                    coeff,
                    pmls[0],
                    mode=self.integrator_realimag_mode,
                )
        return super().make_PML_coeff(coeff)

    def has_bf_contribution(self, kfes):
        if kfes == 0:
            return True
        if not self.is_toric_flr_mixed_mode():
            return False
        root = self.get_root_phys()
        try:
            name = root.dep_vars[kfes]
        except IndexError:
            return False
        return name in self._toric_mixed_names()[:6]

    def add_bf_contribution(self, engine, a, real=True, kfes=0):
        root = self.get_root_phys()
        if kfes != 0:
            if not self.is_toric_flr_mixed_mode():
                return
            try:
                name = root.dep_vars[kfes]
            except IndexError:
                return
            aux_names = self._toric_mixed_names()
            if name not in aux_names[:6]:
                return
            # The six G diagonal blocks are part of T^H alpha T.  The
            # multiplier fields intentionally have no diagonal form.
            idir = 0 if name.startswith("G_eta_") else 1
            component = "xyz".index(
                name[len("G_eta_") if idir == 0 else len("G_psi_")]
            )
            self.set_integrator_realimag_mode(real)
            self._add_mixed_energy_integrators(
                a,
                test_index=1 + idir * 3 + component,
                trial_index=1 + idir * 3 + component,
                test_kind="G",
                trial_kind="G",
                test_component=component,
                trial_component=component,
                channel_test=idir + 1,
                channel_trial=idir + 1,
                real=real,
            )
            return
        dprint1(
            "Add BF contribution(%s) %s"
            % ("real" if real else "imag", str(self._sel_index))
        )
        coeff1, coeff2, coeff3 = self.jited_coeff
        self.set_integrator_realimag_mode(real)
        if hasattr(coeff1, "set_realimag_mode"):
            coeff1.set_realimag_mode(self.integrator_realimag_mode)

        if self.has_pml():
            coeff1 = self.make_PML_coeff(coeff1)
            coeff2 = self.make_PML_coeff(coeff2)
            coeff3 = self.make_PML_coeff(coeff3)
        coeff2 = coeff2.inv()

        if self.allow_custom_intorder and self.add_intorder != 0:
            fes = a.FESpace()
            geom = fes.GetFE(0).GetGeomType()
            order = fes.GetFE(0).GetOrder()
            is_pk = fes.GetFE(0).Space() == mfem.FunctionSpace.Pk
            orderw = fes.GetElementTransformation(0).OrderW()
            curlcurl_order = order * 2 - 2 if is_pk else order * 2
            mass_order = orderw + 2 * order
            curlcurl_order += self.add_intorder
            mass_order += self.add_intorder
            cc_ir = mfem.IntRules.Get(geom, curlcurl_order)
            ms_ir = mfem.IntRules.Get(geom, mass_order)
        else:
            cc_ir = None
            ms_ir = None

        self.add_integrator(
            engine, "epsilonr", coeff1,
            a.AddDomainIntegrator, mfem.VectorFEMassIntegrator, ir=ms_ir,
        )
        self.add_integrator(
            engine, "mur", coeff2,
            a.AddDomainIntegrator, mfem.CurlCurlIntegrator, ir=cc_ir,
        )
        self.add_integrator(
            engine, "sigma", coeff3,
            a.AddDomainIntegrator, mfem.VectorFEMassIntegrator, ir=ms_ir,
        )

        # The local tensor above is always assembled for TORIC-FLR.  The
        # finite-difference validation branch is used only in explicit mode;
        # mixed mode adds the factorized T^H alpha T blocks below and shares
        # the same E-E form with the standard Maxwell/local response.
        if (
            self.model_name == "TORIC-FLR"
            and hasattr(self, "_toric_flr_operator")
            and not self.is_toric_flr_mixed_mode()
        ):
            from petram.phys.common.toric_flr_3d_mfem import (
                Toric3DFLRIntegrator,
            )

            operator = self._mapped_toric_flr_operator()
            if ms_ir is not None and "ir" not in operator:
                operator["ir"] = ms_ir
            integrator = Toric3DFLRIntegrator(**operator)
            integrator.set_realimag_mode(self.integrator_realimag_mode)
            integrator._linked_toric_operator = operator
            a.AddDomainIntegrator(integrator)
        elif self.is_toric_flr_mixed_mode():
            self._add_mixed_energy_integrators(
                a,
                test_index=0,
                trial_index=0,
                test_kind="E",
                trial_kind="E",
                channel_test=0,
                channel_trial=0,
                real=real,
            )

    def has_mixed_contribution(self):
        return self.is_toric_flr_mixed_mode()

    def get_mixedbf_loc(self):
        """Return all off-diagonal blocks for the engine-level FLR system.

        Petra-M uses ordinary BilinearForms for diagonal blocks and
        MixedBilinearForms for every pair returned here.  The returned names
        are the root EM3D names (including the optional suffix), so the
        existing engine can place them next to E without a private block
        matrix or an ``extra_DoF`` side channel.
        """

        if not self.is_toric_flr_mixed_mode():
            return []
        root = self.get_root_phys()
        suffix = root.dep_vars_suffix
        e_name = "E" + suffix
        aux = self._toric_mixed_names()
        g_names = aux[:6]
        lambda_names = aux[6:]
        fields = [e_name] + g_names
        ret = []
        for row in fields:
            for col in fields:
                if row != col:
                    ret.append((row, col, 1, 1))
        for idir in range(2):
            for component in range(3):
                g = g_names[idir * 3 + component]
                lam = lambda_names[idir * 3 + component]
                ret.append((g, lam, 1, 1))
                ret.append((lam, g, 1, 1))
        # M G - B E = 0.  The first block is the weak derivative; the
        # reverse block is its genuine transpose and is assembled by the
        # transpose-aware integrator below.
        for idir in range(2):
            for component in range(3):
                lam = lambda_names[idir * 3 + component]
                ret.append((lam, e_name, 1, 1))
                ret.append((e_name, lam, 1, 1))
        return ret

    def add_mix_contribution(
        self, engine, mbf, r, c, is_trans, real=True
    ):
        if not self.is_toric_flr_mixed_mode():
            return
        root = self.get_root_phys()
        if isinstance(r, int):
            r = root.dep_vars[r]
        if isinstance(c, int):
            c = root.dep_vars[c]
        aux = self._toric_mixed_names()
        g_names = aux[:6]
        lambda_names = aux[6:]
        e_name = "E" + root.dep_vars_suffix

        r_desc = self._mixed_field_descriptor(r)
        c_desc = self._mixed_field_descriptor(c)
        if r_desc is not None and c_desc is not None:
            self._add_mixed_energy_integrators(
                mbf,
                test_index=self._mixed_field_index(r),
                trial_index=self._mixed_field_index(c),
                test_kind=r_desc[0],
                trial_kind=c_desc[0],
                test_component=r_desc[1],
                trial_component=c_desc[1],
                channel_test=r_desc[2],
                channel_trial=c_desc[2],
                real=real,
            )
            return

        if ((r in g_names and c in lambda_names)
                or (r in lambda_names and c in g_names)):
            # M is a real geometric constraint block. It belongs only to the
            # real assembly; adding it during the imaginary pass would create
            # (1+i)M when Petra-M combines the two passes.
            if not real:
                return
            mbf.AddDomainIntegrator(
                mfem.MassIntegrator(mfem.ConstantCoefficient(1.0))
            )
            return

        if r in lambda_names and c == e_name:
            idir = 0 if r.startswith("lambda_eta_") else 1
            offset = len("lambda_eta_") if idir == 0 else len("lambda_psi_")
            component = "xyz".index(r[offset])
            self._add_mixed_weak_integrator(
                mbf, idir, component, real=real
            )
            if engine is not None and getattr(
                self, "toric_flr_boundary_flux", True
            ):
                from petram.phys.common.toric_flr_3d_mixed import (
                    Toric3DBoundaryFluxElementIntegrator,
                )
                e_fes = engine.fespaces[e_name]
                aux_fes = engine.fespaces[r]
                operator = self._mapped_toric_flr_operator()
                direction = (
                    operator["grad_eta"]
                    if idir == 0
                    else operator["grad_psi"]
                )
                direction_factor = (
                    complex(operator.get("eta_derivative_factor", -1.0j))
                    if idir == 0 else 1.0 + 0.0j
                )
                boundary_integrator = Toric3DBoundaryFluxElementIntegrator(
                        e_fes,
                        aux_fes,
                        direction,
                        component,
                        sign=1.0,
                        direction_factor=direction_factor,
                        auxiliary_basis=operator.get("auxiliary_basis"),
                        cylindrical_measure=bool(
                            operator.get("cylindrical_measure", False)
                        ),
                        element_attributes=self._selected_element_attributes(),
                        boundary_ir=operator.get("boundary_ir"),
                    )
                boundary_integrator.set_realimag_mode(
                    "real" if real else "imag"
                )
                mbf.AddDomainIntegrator(boundary_integrator)
            return

        if r == e_name and c in lambda_names:
            from petram.phys.common.toric_flr_3d_mixed import (
                Toric3DWeakDirectionalDerivativeTransposeIntegrator,
            )
            idir = 0 if c.startswith("lambda_eta_") else 1
            offset = len("lambda_eta_") if idir == 0 else len("lambda_psi_")
            component = "xyz".index(c[offset])
            operator = self._mapped_toric_flr_operator()
            direction = operator["grad_eta"] if idir == 0 else operator["grad_psi"]
            direction_factor = (
                complex(operator.get("eta_derivative_factor", -1.0j))
                if idir == 0 else 1.0 + 0.0j
            )
            divergence = (
                operator.get("div_grad_eta", 0.0)
                if idir == 0 else operator.get("div_grad_psi", 0.0)
            )
            transpose_integrator = (
                Toric3DWeakDirectionalDerivativeTransposeIntegrator(
                    direction,
                    component,
                    sign=-1.0,
                    conjugate_transpose=True,
                    direction_factor=direction_factor,
                    direction_divergence=divergence,
                    auxiliary_basis=operator.get("auxiliary_basis"),
                    auxiliary_basis_gradient=operator.get("auxiliary_basis_gradient"),
                    differentiate_projected_field=bool(
                        operator.get("differentiate_projected_field", False)
                    ),
                    cylindrical_measure=bool(
                        operator.get("cylindrical_measure", False)
                    ),
                )
            )
            transpose_integrator.set_realimag_mode(
                "real" if real else "imag"
            )
            mbf.AddDomainIntegrator(transpose_integrator)
            if engine is not None and getattr(
                self, "toric_flr_boundary_flux", True
            ):
                from petram.phys.common.toric_flr_3d_mixed import (
                    Toric3DBoundaryFluxElementTransposeIntegrator,
                )
                e_fes = engine.fespaces[e_name]
                aux_fes = engine.fespaces[c]
                boundary_transpose = (
                    Toric3DBoundaryFluxElementTransposeIntegrator(
                        e_fes,
                        aux_fes,
                        direction,
                        component,
                        sign=1.0,
                        conjugate_transpose=True,
                        direction_factor=direction_factor,
                        auxiliary_basis=operator.get("auxiliary_basis"),
                        cylindrical_measure=bool(
                            operator.get("cylindrical_measure", False)
                        ),
                        element_attributes=self._selected_element_attributes(),
                    )
                )
                boundary_transpose.set_realimag_mode(
                    "real" if real else "imag"
                )
                mbf.AddDomainIntegrator(boundary_transpose)
            return

        raise ValueError(
            "unsupported TORIC mixed block: %s <- %s" % (r, c)
        )

    def set_toric_local_tensor_provider(self, provider):
        """Use one audited spatial provider for the zero-order dielectric."""

        if not callable(provider):
            raise TypeError("the TORIC local tensor provider must be callable")
        self._toric_local_tensor_provider = provider

    def set_toric_flr_operator(self, *, discretization="explicit", **operator):
        """Attach mapped TORIC data for the first-order FLR term.

        Required keys are ctj_plus, ctj_minus, Q, grad_eta, grad_psi, rho and
        lambda_i.  The two legacy ``grad_*`` names are coordinate tangent
        vectors ``dx/deta`` and ``dx/dpsi``, not reciprocal coordinate
        gradients. Values may be constants or callables of the physical point.
        Optional ``ttmp_blocks`` and ``mixed_electron_blocks`` mappings add
        the corresponding TORIC terms to the production mixed system.  Their
        keys are ``(test_block, trial_block)`` in the seven energy-block order
        ``E, G_eta_x/y/z, G_psi_x/y/z`` and their values are post-mapped
        physical 3x3 coefficient matrices.  The local TORIC mode algebra and
        the Q/PML geometry map must be performed before this interface; a
        fixed m is never inferred from a 3-D mesh.
        The coefficients retain TORIC's dimensionless ``c/omega`` functional
        normalization.  Production assembly applies
        ``+epsilon0*omega**2*coeffnorm`` to every FLR/TTMP/mixed energy block.
        The eta auxiliary variable represents TORIC's Fourier channel,
        ``G_eta=-i*(dx/deta.grad)E`` for the ``exp(+i*m*eta)`` convention.
        For a spatially varying ``auxiliary_basis``, set
        ``differentiate_projected_field=True`` to reproduce TORIC's local
        component derivative ``d_q(Q.T E)``.  The default false value keeps
        the older convention ``Q.T d_q(E)``.
        For variable grad_eta/grad_psi, also provide div_grad_eta and
        div_grad_psi; constant vectors are assigned zero divergence.  In
        mixed mode with a PML, a spatially varying direction additionally
        needs ``grad_eta_jacobian``/``grad_psi_jacobian`` or the already
        transformed ``pml_div_grad_eta``/``pml_div_grad_psi`` provider.
        ``discretization`` may be ``"explicit"`` (the finite-difference
        validation adapter) or ``"mixed"`` (the auxiliary-variable path).
        The method is intentionally explicit: a 3-D mesh cannot infer the
        TORIC magnetic-surface metric from B alone.
        """

        if discretization not in ("explicit", "mixed"):
            raise ValueError("discretization must be 'explicit' or 'mixed'")
        required = {
            "ctj_plus",
            "ctj_minus",
            "Q",
            "grad_eta",
            "grad_psi",
            "rho",
            "lambda_i",
        }
        missing = sorted(required.difference(operator))
        if missing:
            raise ValueError(
                "missing TORIC FLR geometry/operator data: " + ", ".join(missing)
            )
        self._toric_flr_operator = dict(operator)
        self._toric_flr_operator.setdefault("eta_derivative_factor", -1.0j)
        self._toric_flr_discretization = discretization
        self.toric_flr_discretization = discretization

    def _mapped_toric_flr_operator(self):
        """Return FLR data with the linear-PML derivative map applied."""

        operator = dict(self._toric_flr_operator)
        pmls = self.get_pml() if self.has_pml() else []
        if len(pmls) > 1:
            raise RuntimeError(
                "FLR PML derivative mapping supports at most one PML domain"
            )
        if not pmls:
            return operator
        pml = pmls[0]
        # EM3D_LinearPML.preprocess_params must have initialized these fields
        # before matrix assembly.  The helper raises a targeted error if a
        # driver tries to assemble too early.
        operator["grad_eta"] = pml_transform_direction(
            operator["grad_eta"], pml
        )
        operator["grad_psi"] = pml_transform_direction(
            operator["grad_psi"], pml
        )
        if self.is_toric_flr_mixed_mode():
            for direction_name, divergence_name in (
                ("grad_eta", "div_grad_eta"),
                ("grad_psi", "div_grad_psi"),
            ):
                original = self._toric_flr_operator[direction_name]
                jacobian = self._toric_flr_operator.get(
                    direction_name + "_jacobian"
                )
                supplied = self._toric_flr_operator.get(
                    "pml_" + divergence_name
                )
                if supplied is not None:
                    operator[divergence_name] = supplied
                else:
                    operator[divergence_name] = pml_transform_divergence(
                        original, pml, direction_jacobian=jacobian
                    )
        return operator

    def make_toric_flr_mixed_system(
        self, e_fes, aux_fes=None, *, mode="real", base_matrix=None,
        base_form=None, include_boundary_flux=None,
    ):
        """Build the production auxiliary-variable FLR assembly object.

        ``e_fes`` is Petra-M's 3-D H(curl) space.  The optional ``aux_fes``
        is a scalar H1 space used independently for each component of
        ``G_eta``, ``G_psi`` and their multiplier fields.  If it is omitted,
        an H1 space of the same polynomial order as ``e_fes`` is created.

        ``base_matrix`` or an already assembled ``base_form`` may be supplied
        to add the standard E-E block (curl-curl, local response, and any
        other E-only terms) to the returned E-E block.  This method returns
        the assembled block system instead of inserting auxiliary unknowns
        into the existing single-field ``BilinearForm``: adding auxiliary
        unknowns changes the global solver block layout.  A Petra-M driver
        can use the returned ``operator`` and ``offsets`` when it constructs
        that block layout and can put the antenna RHS in the first E block.

        ``include_boundary_flux`` defaults to true for serial MFEM and false
        for the distributed compatibility default.  The exact parallel path
        is available when it is explicitly set to true; it uses local
        volume-element assembly followed by true-DOF restriction.
        """

        if self.model_name != "TORIC-FLR":
            raise RuntimeError("the auxiliary derivative system is a FLR-only option")
        if not hasattr(self, "_toric_flr_operator"):
            raise RuntimeError("set_toric_flr_operator must be called first")
        if aux_fes is None:
            mesh = e_fes.GetMesh()
            fec = mfem.H1_FECollection(max(1, int(e_fes.GetFE(0).GetOrder())), 3)
            # FiniteElementSpace does not necessarily own the collection in
            # the parallel PyMFEM binding.  Keep it alive with the domain so
            # the generated auxiliary space remains valid after this method
            # returns.
            self._toric_aux_fec = fec
            aux_fes = (
                mfem.ParFiniteElementSpace(mesh, fec)
                if use_parallel
                else mfem.FiniteElementSpace(mesh, fec)
            )
        from petram.phys.common.toric_flr_3d_mixed import Toric3DFLRMixedAssembler

        if base_matrix is not None and base_form is not None:
            raise ValueError("pass only one of base_matrix and base_form")
        base_form_ref = None
        if base_form is not None:
            if not hasattr(base_form, "SpMat"):
                raise TypeError("base_form must be an assembled MFEM form")
            base_form_ref = base_form
            base_matrix = (
                base_form.ParallelAssemble()
                if use_parallel
                else base_form.SpMat()
            )

        # Select the mixed path before a driver assembles the standard
        # single-field form, so the legacy finite-difference FLR integrator
        # cannot be added a second time.
        self._toric_flr_discretization = "mixed"
        operator = self._mapped_toric_flr_operator()
        if include_boundary_flux is None:
            include_boundary_flux = not use_parallel
        assembler = Toric3DFLRMixedAssembler(
            e_fes,
            aux_fes,
            include_boundary_flux=bool(include_boundary_flux),
            **operator,
        )
        result = assembler.assemble(mode=mode, base_matrix=base_matrix)
        if base_form_ref is not None:
            result["base_form"] = base_form_ref
        return result

    def add_domain_variables(self, v, n, suffix, ind_vars):
        # The pointwise response is intentionally exposed through diagnostics,
        # rather than a large generated expression set.
        return


class EM3D_ToricFLR(_EM3D_ToricHotBase):
    model_name = "TORIC-FLR"

    @classmethod
    def fancy_menu_name(cls):
        return "HotPlasma(TORIC-FLR)"


class EM3D_ToricSSFW(_EM3D_ToricHotBase):
    model_name = "TORIC-SSFW"

    @classmethod
    def fancy_menu_name(cls):
        return "HotPlasma(TORIC-SSFW)"


__all__ = ["EM3D_ToricFLR", "EM3D_ToricSSFW", "domain_constraints"]
