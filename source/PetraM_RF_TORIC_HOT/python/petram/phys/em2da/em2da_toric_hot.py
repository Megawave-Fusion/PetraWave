"""Axisymmetric single-n TORIC-FLR domain for Petra-M EM2Da.

This is the production 2.5-D path: the toroidal dependence is analytic,
``exp(+i*n*phi)``, while all three electric components and both TORIC
derivative channels remain in the finite-element problem.  It is therefore
not an ``m=0`` or scalar reduction.
"""

from __future__ import annotations

import numpy as np

from petram.mfem_config import use_parallel

if use_parallel:
    import mfem.par as mfem
else:
    import mfem.ser as mfem

from petram.phys.phys_const import epsilon0
from petram.phys.vtable import Vtable, VtableElement
from petram.phys.em2da.em2da_base import EM2Da_Domain
from petram.phys.em2da.em2da_vac import (
    InvMu_m2_o_r,
    InvMu_o_r,
    InvMu_x_r,
    iInvMu_m_o_r,
)
from petram.phys.common.toric_flr_2da_kernel import (
    AUXILIARY,
    E_POLOIDAL,
    E_TOROIDAL,
)
from petram.phys.common.toric_flr_2da_mixed import (
    Toric2DaBoundaryFluxElementAdjointIntegrator,
    Toric2DaBoundaryFluxElementIntegrator,
    Toric2DaBrokenFaceFluxElementAdjointIntegrator,
    Toric2DaBrokenFaceFluxElementIntegrator,
    Toric2DaCylindricalScalarMassIntegrator,
    Toric2DaFieldMassIntegrator,
    Toric2DaPhysicalMatrixMassIntegrator,
    Toric2DaWeakDirectionalDerivativeAdjointIntegrator,
    Toric2DaWeakDirectionalDerivativeIntegrator,
)

import petram.debug as debug

dprint1, dprint2, dprint3 = debug.init_dprints("EM2Da_TORIC_HOT")


data = (
    (
        "t_mode",
        VtableElement(
            "t_mode",
            type="float",
            guilabel="toroidal n",
            default=0.0,
            tip="single Fourier harmonic exp(+i*n*phi)",
        ),
    ),
)


def domain_constraints():
    return [EM2Da_ToricFLR]


class EM2Da_ToricFLR(EM2Da_Domain):
    """Full local/FLR/TTMP/mixed TORIC response in an R-Z Fourier solve."""

    # GUI/domain entry: toric_flr_2da_kernel supplies the field/auxiliary layout;
    # toric_flr_2da_mixed implements the weak derivatives and adjoint face fluxes.
    # The three fixed-current benchmarks have separate modal assembly drivers.
    vt = Vtable(data)

    @classmethod
    def fancy_menu_name(cls):
        return "HotPlasma(TORIC-FLR mixed 2.5D)"

    @classmethod
    def fancy_tree_name(cls):
        return "TORIC-FLR-2.5D"

    def attribute_set(self, values):
        values = super().attribute_set(values)
        values["toric_flr_discretization"] = "mixed"
        values["toric_flr_boundary_flux"] = True
        # q_i.E is not globally H1 when E is represented in H(curl): its
        # face-normal component may jump.  The L2 auxiliary derivative must
        # therefore integrate by parts element by element and include every
        # element face, not only the exterior boundary of the hot domain.
        # Keep a legacy switch for controlled negative tests only.
        values["toric_flr_broken_face_flux"] = True
        # TORIC replaces the plasma-edge Hermite rows by its two-point
        # Maxwell interface conditions and explicitly omits the plasma-side
        # FLR boundary term (t4_bdcond.F, IBCD=11).  Keep the variational
        # D^H H D closure as the production default; benchmark builders may
        # request the documented TORIC approximation on named boundaries.
        values["toric_flr_omit_adjoint_boundary_attributes"] = ()
        # The radial derivative of a projected H(curl) field is naturally an
        # elementwise L2 quantity.  Keep H1 available only for legacy/control
        # runs while the independent benchmark validates the discontinuous
        # mixed pair.
        values["toric_flr_auxiliary_space"] = "H1"
        # Required by Petra-M's global auxiliary-operator insertion path.
        # Essential elimination is still handled by the ordinary engine.
        values["no_elimination"] = False
        return values

    def toric_flr_mode(self):
        mode = str(
            getattr(self, "toric_flr_discretization", "mixed")
        ).lower()
        if mode not in ("mixed", "spectral_mixed"):
            raise ValueError(f"unsupported EM2Da TORIC discretization {mode!r}")
        return mode

    def is_toric_flr_mixed_mode(self):
        return self.toric_flr_mode() in ("mixed", "spectral_mixed")

    def is_toric_flr_spectral_mode(self):
        return self.toric_flr_mode() == "spectral_mixed"

    def _root_names(self):
        root = self.get_root_phys()
        suffix = root.dep_vars_suffix
        electric = ("Et" + suffix, "rEf" + suffix)
        auxiliary = [name + suffix for name in root._toric_flr_aux_names()]
        half = len(auxiliary) // 2
        if len(auxiliary) not in (6, 12):
            raise RuntimeError("unexpected EM2Da TORIC auxiliary layout")
        return electric, auxiliary[:half], auxiliary[half:]

    def _toroidal_mode(self):
        try:
            value = self.vt.make_value_or_expression(self)[0]
        except (AttributeError, TypeError):
            # Case builders attach a TORIC provider before Petra-M runs the
            # Vtable preprocessing pass.  A literal mode can still be
            # validated safely at that point; nonliteral expressions are
            # deferred until normal preprocessing/assembly.
            raw = getattr(self, "t_mode_txt", getattr(self, "t_mode", 0.0))
            try:
                value = float(raw)
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    "a nonliteral t_mode can only be evaluated after Petra-M "
                    "parameter preprocessing"
                ) from exc
        value = complex(value)
        if abs(value.imag) > 1.0e-13 or abs(value.real - round(value.real)) > 1.0e-12:
            raise ValueError("TORIC EM2Da t_mode must be a real integer")
        return int(round(value.real))

    def _operator(self):
        if not hasattr(self, "_toric_flr_operator"):
            raise RuntimeError(
                "set_toric_flr_operator(discretization='mixed', ...) must "
                "be called before EM2Da TORIC matrix assembly"
            )
        return self._toric_flr_operator

    def _selected_element_attributes(self):
        selected = list(getattr(self, "_sel_index", []))
        if not selected or -1 in selected:
            return None
        return tuple(int(value) for value in selected)

    @staticmethod
    def _alpha(value, celdbw):
        if callable(value) or callable(celdbw):
            return lambda point: 0.5 * (
                value(point) if callable(value) else value
            ) + 0.5 * (
                celdbw(point) if callable(celdbw) else celdbw
            )
        return 0.5 * (value + celdbw)

    @staticmethod
    def _scaled(value, scale):
        if callable(value):
            return lambda point: scale * value(point)
        return scale * value

    def _energy_scale(self):
        _, omega = self.get_root_phys().get_freq_omega()
        cnorm = self.get_root_phys().get_coeff_norm()
        return float(epsilon0 * omega * omega * cnorm)

    def _field_descriptor(self, name):
        electric, g_names, _ = self._root_names()
        if name == electric[0]:
            return E_POLOIDAL, None, 0
        if name == electric[1]:
            return E_TOROIDAL, None, 0
        if name in g_names:
            index = g_names.index(name)
            return AUXILIARY, index % 3, 1 + index
        return None

    def _lambda_descriptor(self, name):
        _, _, lambda_names = self._root_names()
        if name not in lambda_names:
            return None
        index = lambda_names.index(name)
        if self.is_toric_flr_spectral_mode():
            return 1, index
        return index // 3, index % 3

    def has_bf_contribution(self, kfes):
        root = self.get_root_phys()
        if not 0 <= int(kfes) < len(root.dep_vars):
            return False
        descriptor = self._field_descriptor(root.dep_vars[int(kfes)])
        if self.is_toric_flr_spectral_mode():
            return descriptor is not None and descriptor[0] in (
                E_POLOIDAL,
                E_TOROIDAL,
            )
        return descriptor is not None

    def has_mixed_contribution(self):
        return self.is_toric_flr_mixed_mode()

    def get_mixedbf_loc(self):
        electric, g_names, lambda_names = self._root_names()
        result = []
        if self.is_toric_flr_spectral_mode():
            # The strict nonlocal energy blocks enter through has_aux_op();
            # only the ordinary EM2Da Maxwell cross blocks remain local.
            result.extend(
                (
                    (electric[0], electric[1], 1, 1),
                    (electric[1], electric[0], 1, 1),
                )
            )
        else:
            energy_names = list(electric) + list(g_names)
            for row in energy_names:
                for column in energy_names:
                    if row != column:
                        result.append((row, column, 1, 1))
        for g_name, lambda_name in zip(g_names, lambda_names):
            result.append((g_name, lambda_name, 1, 1))
            result.append((lambda_name, g_name, 1, 1))
        # Every local component Q_c.T E generally contains both the
        # poloidal and toroidal EM2Da electric blocks.
        for lambda_name in lambda_names:
            for e_name in electric:
                result.append((lambda_name, e_name, 1, 1))
                result.append((e_name, lambda_name, 1, 1))
        return result

    def set_toric_local_tensor_provider(self, provider):
        if not callable(provider):
            raise TypeError("the TORIC local tensor provider must be callable")
        self._toric_local_tensor_provider = provider

    def set_toric_modal_archive_provider(
        self,
        provider,
        *,
        stage="mixed",
        radial_nodes=None,
        theta_points=None,
        radial_gauss_order=3,
        boundary_attributes=None,
        spectral_backend="explicit",
    ):
        """Attach a strict per-trial-m archive to the formal EM2Da system.

        Unlike :meth:`set_toric_flux_surface_provider`, this path never
        collapses the response to a pointwise dielectric tensor.  The full
        ``(test m,6,trial m,6)`` matrix is assembled through Petra-M's global
        auxiliary-operator hook.
        """

        required = (
            "modal_matrix_at_psi",
            "geometry_at_flux",
            "cylindrical_to_flux",
            "psi_nodes",
            "theta_nodes",
            "modes",
            "jacobian_scale",
            "toroidal_mode",
            "fourier_phase",
        )
        missing = [name for name in required if not hasattr(provider, name)]
        if missing:
            raise TypeError(
                "strict TORIC modal provider is missing: " + ", ".join(missing)
            )
        if int(provider.toroidal_mode) != self._toroidal_mode():
            raise ValueError("modal provider toroidal_mode must equal EM2Da t_mode")
        if "exp(+i*n_phi*phi" not in str(provider.fourier_phase):
            raise ValueError("modal provider does not use exp(+i*n_phi*phi)")
        stage = str(stage).lower()
        if stage not in ("local", "flr", "ttmp", "mixed"):
            raise ValueError("stage must be local, flr, ttmp or mixed")
        if radial_nodes is not None:
            radial_nodes = np.asarray(radial_nodes, dtype=float).copy()
        spectral_backend = str(spectral_backend).lower()
        if spectral_backend not in ("explicit", "matrix_free_external"):
            raise ValueError(
                "spectral_backend must be 'explicit' or "
                "'matrix_free_external'"
            )
        self._toric_modal_archive_provider = provider
        self._toric_spectral_config = {
            "stage": stage,
            "radial_nodes": radial_nodes,
            "theta_points": (
                None if theta_points is None else int(theta_points)
            ),
            "radial_gauss_order": int(radial_gauss_order),
            "boundary_attributes": (
                None
                if boundary_attributes is None
                else tuple(int(value) for value in boundary_attributes)
            ),
            "spectral_backend": spectral_backend,
        }
        self._toric_spectral_assembly_cache = {}
        self._toric_matrix_free_bridge_cache = {}
        self._toric_spectral_geometry_cache = {}
        self.toric_flr_discretization = "spectral_mixed"

    def toric_spectral_backend(self):
        if not self.is_toric_flr_spectral_mode():
            return None
        backend = str(
            self._toric_spectral_config.get("spectral_backend", "explicit")
        ).lower()
        if backend not in ("explicit", "matrix_free_external"):
            raise ValueError(f"unsupported TORIC spectral backend {backend!r}")
        return backend

    def _spectral_geometry_state(self, point):
        point = np.asarray(point, dtype=float).reshape(3)
        provider = self._toric_modal_archive_provider
        tolerance = float(
            getattr(provider, "mesh_geometry_tolerance", 2.0e-12)
        )
        key = tuple(float(value) for value in point) + (tolerance,)
        cached = self._toric_spectral_geometry_cache.get(key)
        if cached is not None:
            return cached
        radius = float(np.hypot(point[0], point[1]))
        phi = float(np.arctan2(point[1], point[0]))
        psi, theta, _, _ = provider.cylindrical_to_flux(
            radius, float(point[2]), tolerance=tolerance
        )
        state = provider.geometry_at_flux(psi, theta, phi)
        self._toric_spectral_geometry_cache[key] = state
        return state

    def _spectral_geometry_operator(self):
        if not hasattr(self, "_toric_modal_archive_provider"):
            raise RuntimeError(
                "set_toric_modal_archive_provider must be called before assembly"
            )
        return {
            "grad_psi": lambda point: np.asarray(
                self._spectral_geometry_state(point)["dx_dpsi"], dtype=float
            ),
            "div_grad_psi": lambda point: float(
                self._spectral_geometry_state(point)["div_dx_dpsi"]
            ),
            "auxiliary_basis": lambda point: np.asarray(
                self._spectral_geometry_state(point)["Q"], dtype=float
            ),
            "boundary_attributes": self._toric_spectral_config.get(
                "boundary_attributes"
            ),
        }

    def set_toric_flr_operator(self, *, discretization="mixed", **operator):
        if str(discretization).lower() != "mixed":
            raise ValueError("EM2Da production TORIC-FLR supports only 'mixed'")
        required = {
            "ctj_plus",
            "ctj_minus",
            "Q",
            "grad_eta",
            "grad_psi",
            "div_grad_eta",
            "div_grad_psi",
            "rho",
            "lambda_i",
        }
        missing = sorted(required.difference(operator))
        if missing:
            raise ValueError("missing TORIC 2.5-D operator data: " + ", ".join(missing))
        if "toroidal_mode" in operator:
            if int(operator["toroidal_mode"]) != self._toroidal_mode():
                raise ValueError(
                    "the TORIC dump toroidal mode does not match EM2Da t_mode"
                )
        operator = dict(operator)
        operator.setdefault("celdbw", 0.0j)
        operator.setdefault("eta_derivative_factor", -1.0j)
        operator.setdefault("auxiliary_basis", operator["Q"])
        operator.setdefault("ttmp_blocks", {})
        operator.setdefault("mixed_electron_blocks", {})
        if abs(complex(operator.get("eta_multiplier", 0.0j))) > 0.0:
            raise ValueError(
                "eta_multiplier is forbidden in the full 2.5-D mixed path"
            )
        self._toric_flr_operator = operator
        self.toric_flr_discretization = "mixed"

    def set_toric_flux_surface_provider(self, provider, *, toroidal_mode):
        """Attach one audited TORIC provider to both local and spatial terms."""

        if int(toroidal_mode) != self._toroidal_mode():
            raise ValueError("provider toroidal_mode must equal EM2Da t_mode")
        self.set_toric_local_tensor_provider(
            provider.make_local_tensor_provider(toroidal_mode=int(toroidal_mode))
        )
        operator = provider.make_mixed_operator(toroidal_mode=int(toroidal_mode))
        operator["toroidal_mode"] = int(toroidal_mode)
        self.set_toric_flr_operator(discretization="mixed", **operator)

    def _add_local_tensor(self, form, test, trial, *, real):
        if not hasattr(self, "_toric_local_tensor_provider"):
            raise RuntimeError(
                "set_toric_local_tensor_provider must be called before assembly"
            )
        scale = -self._energy_scale()
        matrix = self._scaled(self._toric_local_tensor_provider, scale)
        integrator = Toric2DaPhysicalMatrixMassIntegrator(
            matrix,
            test_kind=test[0],
            trial_kind=trial[0],
            test_component=test[1],
            trial_component=trial[1],
            auxiliary_basis=self._operator().get("auxiliary_basis"),
            element_attributes=self._selected_element_attributes(),
        )
        integrator.set_realimag_mode("real" if real else "imag")
        form.AddDomainIntegrator(integrator)
        self._keep(integrator)

    def _add_hot_energy(self, form, test, trial, *, real):
        operator = self._operator()
        scale = self._energy_scale()
        alpha_plus = self._scaled(
            self._alpha(operator["lambda_i"], operator["celdbw"]), scale
        )
        alpha_minus = self._scaled(
            self._alpha(operator["rho"], operator["celdbw"]), scale
        )
        for ctj, alpha in (
            (operator["ctj_plus"], alpha_plus),
            (operator["ctj_minus"], alpha_minus),
        ):
            integrator = Toric2DaFieldMassIntegrator(
                ctj,
                operator["Q"],
                alpha,
                test_kind=test[0],
                trial_kind=trial[0],
                test_component=test[1],
                trial_component=trial[1],
                channel_test=(0 if test[2] == 0 else 1 + (test[2] - 1) // 3),
                channel_trial=(0 if trial[2] == 0 else 1 + (trial[2] - 1) // 3),
                auxiliary_basis=operator.get("auxiliary_basis"),
                element_attributes=self._selected_element_attributes(),
            )
            integrator.set_realimag_mode("real" if real else "imag")
            form.AddDomainIntegrator(integrator)
            self._keep(integrator)
        for key in ("ttmp_blocks", "mixed_electron_blocks"):
            matrix = (operator.get(key) or {}).get((test[2], trial[2]))
            if matrix is None:
                continue
            integrator = Toric2DaPhysicalMatrixMassIntegrator(
                self._scaled(matrix, scale),
                test_kind=test[0],
                trial_kind=trial[0],
                test_component=test[1],
                trial_component=trial[1],
                auxiliary_basis=operator.get("auxiliary_basis"),
                element_attributes=self._selected_element_attributes(),
            )
            integrator.set_realimag_mode("real" if real else "imag")
            form.AddDomainIntegrator(integrator)
            self._keep(integrator)

    def _keep(self, value):
        if not hasattr(self, "_toric_live_integrators"):
            self._toric_live_integrators = []
        self._toric_live_integrators.append(value)

    def _add_maxwell_diagonal(self, engine, form, *, kfes, real):
        cnorm = self.get_root_phys().get_coeff_norm()
        ind_vars = self.get_root_phys().ind_vars
        mode = self._toroidal_mode()
        if kfes == 0:
            radial = InvMu_x_r(
                "1.0", ind_vars, self._local_ns, self._global_ns,
                real=real, cnorm=cnorm,
            )
            self.add_integrator(
                engine, "mur", radial, form.AddDomainIntegrator,
                mfem.CurlCurlIntegrator,
            )
            if mode != 0:
                toroidal = InvMu_m2_o_r(
                    "1.0", ind_vars, self._local_ns, self._global_ns,
                    real=real, tmode=mode, cnorm=cnorm,
                )
                self.add_integrator(
                    engine, "mur", toroidal, form.AddDomainIntegrator,
                    mfem.VectorFEMassIntegrator,
                )
        elif kfes == 1:
            coefficient = InvMu_o_r(
                "1.0", ind_vars, self._local_ns, self._global_ns,
                real=real, cnorm=cnorm,
            )
            self.add_integrator(
                engine, "mur", coefficient, form.AddDomainIntegrator,
                mfem.DiffusionIntegrator,
            )

    def _add_maxwell_mixed(self, engine, form, row, column, *, real):
        electric, _, _ = self._root_names()
        if {row, column} != set(electric):
            return
        cnorm = self.get_root_phys().get_coeff_norm()
        coefficient = iInvMu_m_o_r(
            "1.0",
            self.get_root_phys().ind_vars,
            self._local_ns,
            self._global_ns,
            real=real,
            tmode=self._toroidal_mode(),
            cnorm=cnorm,
        )
        integrator = (
            mfem.MixedVectorWeakDivergenceIntegrator
            if row == electric[1]
            else mfem.MixedVectorGradientIntegrator
        )
        self.add_integrator(
            engine, "mur", coefficient, form.AddDomainIntegrator, integrator
        )

    def add_bf_contribution(self, engine, form, real=True, kfes=0):
        root = self.get_root_phys()
        name = root.dep_vars[int(kfes)]
        descriptor = self._field_descriptor(name)
        if descriptor is None:
            return
        self.set_integrator_realimag_mode(real)
        if descriptor[0] in (E_POLOIDAL, E_TOROIDAL):
            self._add_maxwell_diagonal(engine, form, kfes=int(kfes), real=real)
            if self.is_toric_flr_spectral_mode():
                return
            self._add_local_tensor(form, descriptor, descriptor, real=real)
        if self.is_toric_flr_spectral_mode():
            return
        self._add_hot_energy(form, descriptor, descriptor, real=real)

    def _add_constraint_mass(self, form, *, real):
        if not real:
            return
        integrator = Toric2DaCylindricalScalarMassIntegrator()
        form.AddDomainIntegrator(integrator)
        self._keep(integrator)

    def _derivative_parameters(self, lambda_name):
        idir, component = self._lambda_descriptor(lambda_name)
        if self.is_toric_flr_spectral_mode():
            operator = self._spectral_geometry_operator()
            return (
                component,
                operator["grad_psi"],
                operator["div_grad_psi"],
                1.0 + 0.0j,
            )
        operator = self._operator()
        if idir == 0:
            return (
                component,
                operator["grad_eta"],
                operator["div_grad_eta"],
                complex(operator.get("eta_derivative_factor", -1.0j)),
            )
        return component, operator["grad_psi"], operator["div_grad_psi"], 1.0 + 0.0j

    def _add_lower_derivative(self, engine, form, lambda_name, e_name, *, real):
        component, direction, divergence, factor = self._derivative_parameters(
            lambda_name
        )
        trial = self._field_descriptor(e_name)
        operator = (
            self._spectral_geometry_operator()
            if self.is_toric_flr_spectral_mode()
            else self._operator()
        )
        integrator = Toric2DaWeakDirectionalDerivativeIntegrator(
            direction,
            divergence,
            component,
            trial_kind=trial[0],
            toroidal_mode=self._toroidal_mode(),
            direction_factor=factor,
            auxiliary_basis=operator.get("auxiliary_basis"),
            constraint_sign=-1.0,
            element_attributes=self._selected_element_attributes(),
        )
        integrator.set_realimag_mode("real" if real else "imag")
        form.AddDomainIntegrator(integrator)
        self._keep(integrator)
        if engine is not None and getattr(self, "toric_flr_boundary_flux", True):
            if getattr(self, "toric_flr_broken_face_flux", True):
                boundary = Toric2DaBrokenFaceFluxElementIntegrator(
                    engine.fespaces[e_name],
                    engine.fespaces[lambda_name],
                    direction,
                    component,
                    trial_kind=trial[0],
                    direction_factor=factor,
                    auxiliary_basis=operator.get("auxiliary_basis"),
                    constraint_sign=-1.0,
                    element_attributes=self._selected_element_attributes(),
                )
            else:
                boundary = Toric2DaBoundaryFluxElementIntegrator(
                    engine.fespaces[e_name],
                    engine.fespaces[lambda_name],
                    direction,
                    component,
                    trial_kind=trial[0],
                    direction_factor=factor,
                    auxiliary_basis=operator.get("auxiliary_basis"),
                    constraint_sign=-1.0,
                    element_attributes=self._selected_element_attributes(),
                    boundary_attributes=operator.get("boundary_attributes"),
                    boundary_ir=operator.get("boundary_ir"),
                )
            boundary.set_realimag_mode("real" if real else "imag")
            form.AddDomainIntegrator(boundary)
            self._keep(boundary)

    def _add_upper_derivative(self, engine, form, e_name, lambda_name, *, real):
        component, direction, divergence, factor = self._derivative_parameters(
            lambda_name
        )
        test = self._field_descriptor(e_name)
        operator = (
            self._spectral_geometry_operator()
            if self.is_toric_flr_spectral_mode()
            else self._operator()
        )
        integrator = Toric2DaWeakDirectionalDerivativeAdjointIntegrator(
            direction,
            divergence,
            component,
            trial_kind=test[0],
            toroidal_mode=self._toroidal_mode(),
            direction_factor=factor,
            auxiliary_basis=operator.get("auxiliary_basis"),
            constraint_sign=-1.0,
            element_attributes=self._selected_element_attributes(),
        )
        integrator.set_realimag_mode("real" if real else "imag")
        form.AddDomainIntegrator(integrator)
        self._keep(integrator)
        if engine is not None and getattr(self, "toric_flr_boundary_flux", True):
            omitted = tuple(
                int(value)
                for value in getattr(
                    self,
                    "toric_flr_omit_adjoint_boundary_attributes",
                    (),
                )
            )
            if getattr(self, "toric_flr_broken_face_flux", True):
                boundary = Toric2DaBrokenFaceFluxElementAdjointIntegrator(
                    engine.fespaces[e_name],
                    engine.fespaces[lambda_name],
                    direction,
                    component,
                    trial_kind=test[0],
                    direction_factor=factor,
                    auxiliary_basis=operator.get("auxiliary_basis"),
                    constraint_sign=-1.0,
                    element_attributes=self._selected_element_attributes(),
                    excluded_boundary_attributes=omitted,
                )
            else:
                selected_boundaries = operator.get("boundary_attributes")
                if selected_boundaries is not None and omitted:
                    selected_boundaries = tuple(
                        int(value)
                        for value in selected_boundaries
                        if int(value) not in set(omitted)
                    )
                boundary = Toric2DaBoundaryFluxElementAdjointIntegrator(
                    engine.fespaces[e_name],
                    engine.fespaces[lambda_name],
                    direction,
                    component,
                    trial_kind=test[0],
                    direction_factor=factor,
                    auxiliary_basis=operator.get("auxiliary_basis"),
                    constraint_sign=-1.0,
                    element_attributes=self._selected_element_attributes(),
                    boundary_attributes=selected_boundaries,
                    boundary_ir=operator.get("boundary_ir"),
                )
            boundary.set_realimag_mode("real" if real else "imag")
            form.AddDomainIntegrator(boundary)
            self._keep(boundary)

    def add_mix_contribution(self, engine, form, r, c, is_trans, real=True):
        root = self.get_root_phys()
        row = root.dep_vars[r] if isinstance(r, int) else r
        column = root.dep_vars[c] if isinstance(c, int) else c
        row_field = self._field_descriptor(row)
        column_field = self._field_descriptor(column)
        electric, g_names, lambda_names = self._root_names()

        if row_field is not None and column_field is not None:
            if row in electric and column in electric:
                self._add_maxwell_mixed(
                    engine, form, row, column, real=real
                )
                if self.is_toric_flr_spectral_mode():
                    return
                self._add_local_tensor(
                    form, row_field, column_field, real=real
                )
            if self.is_toric_flr_spectral_mode():
                raise ValueError(
                    "strict spectral hot-energy blocks must enter through "
                    "the auxiliary-operator hook"
                )
            self._add_hot_energy(form, row_field, column_field, real=real)
            return

        if ((row in g_names and column in lambda_names)
                or (row in lambda_names and column in g_names)):
            g_name = row if row in g_names else column
            lambda_name = column if column in lambda_names else row
            if g_names.index(g_name) != lambda_names.index(lambda_name):
                raise ValueError("only matching G/lambda components have a mass block")
            self._add_constraint_mass(form, real=real)
            return

        if row in lambda_names and column in electric:
            self._add_lower_derivative(
                engine, form, row, column, real=real
            )
            return
        if row in electric and column in lambda_names:
            self._add_upper_derivative(
                engine, form, row, column, real=real
            )
            return
        raise ValueError("unsupported EM2Da TORIC mixed block: %s <- %s" % (row, column))

    def _spectral_state_names(self):
        electric, g_names, _ = self._root_names()
        if not self.is_toric_flr_spectral_mode() or len(g_names) != 3:
            return ()
        return tuple(electric) + tuple(g_names)

    def has_aux_op(self, phys1, kfes1, phys2, kfes2):
        """Expose every strict hot-energy block to Petra-M's global hook."""

        if not self.is_toric_flr_spectral_mode():
            return False
        try:
            test_name = phys1.dep_vars[int(kfes1)]
            trial_name = phys2.dep_vars[int(kfes2)]
        except (AttributeError, IndexError, TypeError):
            return False
        names = self._spectral_state_names()
        return test_name in names and trial_name in names

    def _spectral_assembly(self, engine):
        from petram.phys.common.toric_poloidal_2da_assembly import (
            Toric2DaSpectralBlockAssembly,
        )

        if self.toric_spectral_backend() != "explicit":
            raise RuntimeError(
                "explicit TORIC spectral assembly is disabled; use "
                "get_toric_matrix_free_bridge(engine)"
            )
        names = self._spectral_state_names()
        if len(names) != 5:
            raise RuntimeError("strict TORIC EM2Da state must contain five blocks")
        provider = self._toric_modal_archive_provider
        _, omega = self.get_root_phys().get_freq_omega()
        frequency = float(omega / (2.0 * np.pi))
        relative_frequency_error = abs(frequency - provider.frequency_hz) / max(
            abs(provider.frequency_hz), np.finfo(float).tiny
        )
        if relative_frequency_error > 2.0e-12:
            raise ValueError(
                "Petra-M and strict TORIC archive frequencies differ: "
                f"{frequency} != {provider.frequency_hz}"
            )
        spaces = tuple(engine.fespaces[name] for name in names)
        if any(
            int(space.GetTrueVSize()) != int(spaces[2].GetTrueVSize())
            for space in spaces[2:]
        ):
            raise ValueError("the three G_psi spaces must have equal true sizes")
        config = self._toric_spectral_config
        key = (
            id(engine),
            tuple(int(space.GetTrueVSize()) for space in spaces),
            config["stage"],
            config["theta_points"],
            config["radial_gauss_order"],
            None
            if config["radial_nodes"] is None
            else tuple(float(value) for value in config["radial_nodes"]),
        )
        cached = self._toric_spectral_assembly_cache.get(key)
        if cached is not None:
            return cached
        # TORIC's modal archive uses trjac, whereas EM2Da integrates the
        # physical R dR dZ measure.  The audited conversion is exactly
        # 2*pi/jacobian_scale and must be applied once, here.
        energy_scale = self._energy_scale() * (
            2.0 * np.pi / float(provider.jacobian_scale)
        )
        assembly = Toric2DaSpectralBlockAssembly(
            provider,
            spaces[0],
            spaces[1],
            spaces[2],
            radial_nodes=config["radial_nodes"],
            theta_points=config["theta_points"],
            radial_gauss_order=config["radial_gauss_order"],
            stage=config["stage"],
            energy_scale=energy_scale,
        )
        self._toric_spectral_assembly_cache = {key: assembly}
        return assembly

    def get_toric_matrix_free_bridge(self, engine, *, stage_override=None):
        """Build the exact five-state hot action without materialising it."""

        if self.toric_spectral_backend() != "matrix_free_external":
            raise RuntimeError(
                "matrix-free bridge requested for a non-matrix-free backend"
            )
        from petram.phys.common.toric_poloidal_2da_matrix_free import (
            Toric2DaSpectralMatrixFreeBridge,
        )

        names = self._spectral_state_names()
        if len(names) != 5:
            raise RuntimeError("strict TORIC EM2Da state must contain five blocks")
        spaces = tuple(engine.fespaces[name] for name in names)
        config = self._toric_spectral_config
        selected_stage = (
            config["stage"]
            if stage_override is None
            else str(stage_override).lower()
        )
        if selected_stage not in ("local", "flr", "ttmp", "mixed"):
            raise ValueError("invalid matrix-free TORIC stage override")
        key = (
            id(engine),
            tuple(int(space.GetTrueVSize()) for space in spaces),
            selected_stage,
            config["theta_points"],
            config["radial_gauss_order"],
            None
            if config["radial_nodes"] is None
            else tuple(float(value) for value in config["radial_nodes"]),
        )
        cached = self._toric_matrix_free_bridge_cache.get(key)
        if cached is not None:
            return cached
        provider = self._toric_modal_archive_provider
        energy_scale = self._energy_scale() * (
            2.0 * np.pi / float(provider.jacobian_scale)
        )
        bridge = Toric2DaSpectralMatrixFreeBridge(
            provider,
            spaces[0],
            spaces[1],
            spaces[2],
            radial_nodes=config["radial_nodes"],
            theta_points=config["theta_points"],
            radial_gauss_order=config["radial_gauss_order"],
            stage=selected_stage,
            energy_scale=energy_scale,
        )
        self._toric_matrix_free_bridge_cache = {key: bridge}
        return bridge

    def get_aux_op(
        self,
        engine,
        phys1,
        kfes1,
        phys2,
        kfes2,
        trial_ess_tdof=None,
        test_ess_tdof=None,
    ):
        if not self.has_aux_op(phys1, kfes1, phys2, kfes2):
            raise ValueError("requested block is not a strict TORIC hot block")
        test_name = phys1.dep_vars[int(kfes1)]
        trial_name = phys2.dep_vars[int(kfes2)]
        suffix = self.get_root_phys().dep_vars_suffix

        def base(name):
            return name[: -len(suffix)] if suffix else name

        if self.toric_spectral_backend() == "matrix_free_external":
            from scipy.sparse import csr_matrix

            rows = int(engine.fespaces[test_name].GetTrueVSize())
            columns = int(engine.fespaces[trial_name].GetTrueVSize())
            matrix = csr_matrix((rows, columns), dtype=np.complex128)
            if use_parallel:
                from mfem.common.chypre import CHypreMat

                column_partition = np.asarray((0, columns), dtype=np.int64)
                return CHypreMat(
                    matrix.real,
                    None,
                    col_starts=column_partition,
                )
            return matrix

        matrix = self._spectral_assembly(engine).block(
            base(test_name), base(trial_name)
        )
        if use_parallel:
            from mfem.common.chypre import CHypreMat

            columns = int(matrix.shape[1])
            column_partition = np.asarray((0, columns), dtype=np.int64)
            real = matrix.real.tocsr()
            imaginary = matrix.imag.tocsr()
            imaginary.eliminate_zeros()
            return CHypreMat(
                real,
                None if imaginary.nnz == 0 else imaginary,
                col_starts=column_partition,
            )
        return matrix

    def add_domain_variables(self, v, n, suffix, ind_vars):
        from petram.helper.variables import add_constant

        add_constant(
            v,
            "m_mode",
            suffix,
            np.float64(self._toroidal_mode()),
            domains=self._sel_index,
            gdomain=self._global_ns,
        )


__all__ = ["EM2Da_ToricFLR", "domain_constraints"]
