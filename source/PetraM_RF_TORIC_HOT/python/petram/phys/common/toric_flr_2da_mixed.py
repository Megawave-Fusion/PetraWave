"""Conforming EM2Da mixed discretization of the TORIC spatial operator.

The 2.5-D electric field is split by Petra-M into

``Et=(E_R,E_Z)`` in a two-dimensional Nedelec space and
``rEf=R E_phi`` in a scalar H1 space.  The TORIC derivative state still has
six scalar fields, three local components for each of the eta and psi
directions.  Together with six Lagrange multipliers this gives the 14-block
ordering

``Et, rEf, G_eta[3], G_psi[3], lambda_eta[3], lambda_psi[3]``.

No finite difference of an H(curl) basis appears here.  The derivative is
defined weakly with an H1 test function, the exact cylindrical measure and
the analytic ``exp(+i*n*phi)`` term.  The two saddle blocks are ``-D`` and
``-D^H`` so eliminating the constraints gives the intended state
``G=D E`` and the energy operator ``T^H H T``.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np

from petram.mfem_config import use_parallel

if use_parallel:
    import mfem.par as mfem
else:  # pragma: no cover - selected by a serial Petra-M runtime
    import mfem.ser as mfem

from .toric_flr_2da_kernel import (
    AUXILIARY,
    E_POLOIDAL,
    E_TOROIDAL,
    em2da_physical_samples,
    lift_rz_point,
    physical_matrix_mass_kernel,
    projected_component_samples,
    toric_factorized_mass_kernel,
    weak_directional_boundary_kernel,
    weak_directional_volume_kernel,
)


def _point2(trans, ip) -> np.ndarray:
    point = trans.Transform(ip)
    if hasattr(point, "GetDataArray"):
        point = point.GetDataArray()
    result = np.asarray(point, dtype=float).reshape(-1).copy()
    if result.shape != (2,):
        raise ValueError("the EM2Da TORIC operator requires a 2-D R-Z mesh")
    return result


def _eval(value: Any, trans, ip, shape: tuple[int, ...], name: str):
    """Evaluate constants, callables or MFEM coefficients at ``(R,0,Z)``."""

    if hasattr(value, "Eval"):
        if len(shape) == 0:
            result = np.asarray(value.Eval(trans, ip), dtype=np.complex128)
        elif len(shape) == 1:
            buffer = mfem.Vector(int(np.prod(shape)))
            value.Eval(buffer, trans, ip)
            result = np.asarray(buffer.GetDataArray(), dtype=np.complex128)
        elif len(shape) == 2:
            buffer = mfem.DenseMatrix(*shape)
            value.Eval(buffer, trans, ip)
            result = np.asarray(buffer.GetDataArray(), dtype=np.complex128)
        else:
            raise ValueError(f"{name} coefficient shape is unsupported")
    elif callable(value):
        result = np.asarray(value(lift_rz_point(_point2(trans, ip))), dtype=np.complex128)
    else:
        result = np.asarray(value, dtype=np.complex128)
    try:
        result = result.reshape(shape)
    except ValueError as exc:
        raise ValueError(f"{name} must have shape {shape}") from exc
    if not np.isfinite(result).all():
        raise ValueError(f"{name} contains non-finite values")
    return result


def _scalar_shape(fe, ip) -> np.ndarray:
    shape = mfem.Vector(fe.GetDof())
    fe.CalcShape(ip, shape)
    return np.asarray(shape.GetDataArray(), dtype=float).copy()


def _scalar_shape_and_gradient(fe, trans, ip):
    shape = _scalar_shape(fe, ip)
    dshape = mfem.DenseMatrix(fe.GetDof(), fe.GetDim())
    fe.CalcDShape(ip, dshape)
    physical = mfem.DenseMatrix(fe.GetDof(), trans.GetSpaceDim())
    mfem.Mult(dshape, trans.AdjugateJacobian(), physical)
    weight = float(trans.Weight())
    if abs(weight) <= np.finfo(float).tiny:
        raise ZeroDivisionError("degenerate EM2Da element transformation")
    gradient = np.asarray(physical.GetDataArray(), dtype=float).reshape(
        fe.GetDof(), trans.GetSpaceDim()
    ).copy()
    gradient /= weight
    return shape, gradient


def _physical_nd_shape(fe, trans, ip) -> np.ndarray:
    shape = mfem.DenseMatrix(fe.GetDof(), trans.GetSpaceDim())
    if hasattr(fe, "CalcPhysVShape"):
        fe.CalcPhysVShape(trans, shape)
    else:  # pragma: no cover - older PyMFEM compatibility
        fe.CalcVShape(trans, shape)
    return np.asarray(shape.GetDataArray(), dtype=float).reshape(
        fe.GetDof(), trans.GetSpaceDim()
    ).copy()


def _basis(value, trans, ip) -> np.ndarray:
    if value is None:
        return np.eye(3, dtype=np.complex128)
    return _eval(value, trans, ip, (3, 3), "auxiliary_basis")


def _field_samples(fe, trans, ip, kind, component, auxiliary_basis):
    radius = float(_point2(trans, ip)[0])
    if kind == E_POLOIDAL:
        return em2da_physical_samples(
            kind, radius, nd_values=_physical_nd_shape(fe, trans, ip)
        )
    shape = _scalar_shape(fe, ip)
    return em2da_physical_samples(
        kind,
        radius,
        scalar_values=shape,
        component=component,
        auxiliary_basis=auxiliary_basis,
    )


def _selected(attribute, allowed):
    return allowed is None or int(attribute) in allowed


class _ComplexIntegrator:
    use_complex_coefficient = True

    def set_realimag_mode(self, mode: str):
        if mode not in ("real", "imag"):
            raise ValueError("mode must be 'real' or 'imag'")
        self._realimag = mode == "real"

    def _part(self, value):
        return np.asarray(value.real if self._realimag else value.imag, dtype=float)


class Toric2DaFieldMassIntegrator(
    _ComplexIntegrator, mfem.PyBilinearFormIntegrator
):
    """One cylindrical 2.5-D block of ``T_test^H alpha T_trial``."""

    def __init__(
        self,
        ctj,
        Q,
        alpha,
        *,
        test_kind,
        trial_kind,
        test_component=None,
        trial_component=None,
        channel_test=0,
        channel_trial=0,
        eta_multiplier=0.0j,
        auxiliary_basis=None,
        element_attributes: Sequence[int] | None = None,
        ir=None,
    ):
        mfem.PyBilinearFormIntegrator.__init__(self, ir)
        if abs(complex(eta_multiplier)) > 0.0:
            raise ValueError(
                "mixed EM2Da keeps eta as an auxiliary channel; "
                "eta_multiplier must be zero"
            )
        self.ctj = ctj
        self.Q = Q
        self.alpha = alpha
        self.test_kind = str(test_kind)
        self.trial_kind = str(trial_kind)
        self.test_component = test_component
        self.trial_component = trial_component
        self.channel_test = int(channel_test)
        self.channel_trial = int(channel_trial)
        self.auxiliary_basis = auxiliary_basis
        self.element_attributes = (
            None if element_attributes is None else {int(v) for v in element_attributes}
        )
        self._ir = ir
        self._realimag = True

    def AssembleElementMatrix(self, el, trans, elmat):
        self.AssembleElementMatrix2(el, el, trans, elmat)

    def AssembleElementMatrix2(self, trial_fe, test_fe, trans, elmat):
        nt, nu = test_fe.GetDof(), trial_fe.GetDof()
        if not _selected(trans.Attribute, self.element_attributes):
            elmat.SetSize(nt, nu)
            elmat.Assign(0.0)
            return
        rule = self._ir
        if rule is None:
            order = trial_fe.GetOrder() + test_fe.GetOrder() + trans.OrderW() + 2
            rule = mfem.IntRules.Get(trial_fe.GetGeomType(), order)
        local = np.zeros((nt, nu), dtype=np.complex128)
        for iq in range(rule.GetNPoints()):
            ip = rule.IntPoint(iq)
            trans.SetIntPoint(ip)
            point = _point2(trans, ip)
            basis = _basis(self.auxiliary_basis, trans, ip)
            test = _field_samples(
                test_fe, trans, ip, self.test_kind, self.test_component, basis
            )
            trial = _field_samples(
                trial_fe, trans, ip, self.trial_kind, self.trial_component, basis
            )
            local += (
                float(trans.Weight())
                * float(ip.weight)
                * float(point[0])
                * toric_factorized_mass_kernel(
                    test,
                    trial,
                    _eval(self.ctj, trans, ip, (3, 3, 3), "ctj"),
                    _eval(self.Q, trans, ip, (3, 3), "Q"),
                    _eval(self.alpha, trans, ip, (), "alpha"),
                    test_channel=self.channel_test,
                    trial_channel=self.channel_trial,
                )
            )
        elmat.SetSize(nt, nu)
        elmat.Assign(0.0)
        elmat.GetDataArray()[:, :] = self._part(local)


class Toric2DaPhysicalMatrixMassIntegrator(
    _ComplexIntegrator, mfem.PyBilinearFormIntegrator
):
    """Cylindrical 2.5-D block for a mapped physical 3-by-3 matrix."""

    def __init__(
        self,
        matrix,
        *,
        test_kind,
        trial_kind,
        test_component=None,
        trial_component=None,
        auxiliary_basis=None,
        element_attributes: Sequence[int] | None = None,
        ir=None,
    ):
        mfem.PyBilinearFormIntegrator.__init__(self, ir)
        self.matrix = matrix
        self.test_kind = str(test_kind)
        self.trial_kind = str(trial_kind)
        self.test_component = test_component
        self.trial_component = trial_component
        self.auxiliary_basis = auxiliary_basis
        self.element_attributes = (
            None if element_attributes is None else {int(v) for v in element_attributes}
        )
        self._ir = ir
        self._realimag = True

    def AssembleElementMatrix(self, el, trans, elmat):
        self.AssembleElementMatrix2(el, el, trans, elmat)

    def AssembleElementMatrix2(self, trial_fe, test_fe, trans, elmat):
        nt, nu = test_fe.GetDof(), trial_fe.GetDof()
        if not _selected(trans.Attribute, self.element_attributes):
            elmat.SetSize(nt, nu)
            elmat.Assign(0.0)
            return
        rule = self._ir
        if rule is None:
            order = trial_fe.GetOrder() + test_fe.GetOrder() + trans.OrderW() + 2
            rule = mfem.IntRules.Get(trial_fe.GetGeomType(), order)
        local = np.zeros((nt, nu), dtype=np.complex128)
        for iq in range(rule.GetNPoints()):
            ip = rule.IntPoint(iq)
            trans.SetIntPoint(ip)
            point = _point2(trans, ip)
            basis = _basis(self.auxiliary_basis, trans, ip)
            test = _field_samples(
                test_fe, trans, ip, self.test_kind, self.test_component, basis
            )
            trial = _field_samples(
                trial_fe, trans, ip, self.trial_kind, self.trial_component, basis
            )
            local += (
                float(trans.Weight())
                * float(ip.weight)
                * float(point[0])
                * physical_matrix_mass_kernel(
                    test,
                    trial,
                    _eval(self.matrix, trans, ip, (3, 3), "matrix"),
                )
            )
        elmat.SetSize(nt, nu)
        elmat.Assign(0.0)
        elmat.GetDataArray()[:, :] = self._part(local)


class Toric2DaCylindricalScalarMassIntegrator(
    mfem.PyBilinearFormIntegrator
):
    """Real H1 mass matrix with the reduced toroidal measure ``R dR dZ``."""

    def __init__(self, *, ir=None):
        mfem.PyBilinearFormIntegrator.__init__(self, ir)
        self._ir = ir

    def AssembleElementMatrix(self, el, trans, elmat):
        self.AssembleElementMatrix2(el, el, trans, elmat)

    def AssembleElementMatrix2(self, trial_fe, test_fe, trans, elmat):
        rule = self._ir
        if rule is None:
            order = trial_fe.GetOrder() + test_fe.GetOrder() + trans.OrderW() + 2
            rule = mfem.IntRules.Get(trial_fe.GetGeomType(), order)
        local = np.zeros((test_fe.GetDof(), trial_fe.GetDof()), dtype=float)
        for iq in range(rule.GetNPoints()):
            ip = rule.IntPoint(iq)
            trans.SetIntPoint(ip)
            radius = float(_point2(trans, ip)[0])
            local += (
                float(trans.Weight())
                * float(ip.weight)
                * radius
                * _scalar_shape(test_fe, ip)[:, None]
                * _scalar_shape(trial_fe, ip)[None, :]
            )
        elmat.SetSize(*local.shape)
        elmat.Assign(0.0)
        elmat.GetDataArray()[:, :] = local


class Toric2DaWeakDirectionalDerivativeIntegrator(
    _ComplexIntegrator, mfem.PyBilinearFormIntegrator
):
    """The lower saddle block ``-D`` for one local derivative component."""

    def __init__(
        self,
        direction,
        direction_divergence,
        component,
        *,
        trial_kind,
        toroidal_mode,
        direction_factor=1.0 + 0.0j,
        auxiliary_basis=None,
        constraint_sign=-1.0,
        element_attributes: Sequence[int] | None = None,
        ir=None,
    ):
        mfem.PyBilinearFormIntegrator.__init__(self, ir)
        if trial_kind not in (E_POLOIDAL, E_TOROIDAL):
            raise ValueError("a derivative trial must be an EM2Da electric field")
        if component not in (0, 1, 2):
            raise ValueError("component must be 0, 1, or 2")
        self.direction = direction
        self.direction_divergence = direction_divergence
        self.component = int(component)
        self.trial_kind = str(trial_kind)
        self.toroidal_mode = int(toroidal_mode)
        self.direction_factor = complex(direction_factor)
        self.auxiliary_basis = auxiliary_basis
        self.constraint_sign = float(constraint_sign)
        self.element_attributes = (
            None
            if element_attributes is None
            else {int(value) for value in element_attributes}
        )
        self._ir = ir
        self._realimag = True

    def AssembleElementMatrix(self, el, trans, elmat):
        self.AssembleElementMatrix2(el, el, trans, elmat)

    def AssembleElementMatrix2(self, trial_fe, test_fe, trans, elmat):
        if not _selected(trans.Attribute, self.element_attributes):
            elmat.SetSize(test_fe.GetDof(), trial_fe.GetDof())
            elmat.Assign(0.0)
            return
        rule = self._ir
        if rule is None:
            order = trial_fe.GetOrder() + test_fe.GetOrder() + trans.OrderW() + 2
            rule = mfem.IntRules.Get(trial_fe.GetGeomType(), order)
        local = np.zeros((test_fe.GetDof(), trial_fe.GetDof()), dtype=np.complex128)
        for iq in range(rule.GetNPoints()):
            ip = rule.IntPoint(iq)
            trans.SetIntPoint(ip)
            point = _point2(trans, ip)
            shape, gradient = _scalar_shape_and_gradient(test_fe, trans, ip)
            basis = _basis(self.auxiliary_basis, trans, ip)
            trial = _field_samples(
                trial_fe, trans, ip, self.trial_kind, None, basis
            )
            projected = projected_component_samples(trial, basis, self.component)
            local += float(trans.Weight()) * float(ip.weight) * (
                weak_directional_volume_kernel(
                    shape,
                    gradient,
                    projected,
                    _eval(self.direction, trans, ip, (3,), "direction"),
                    _eval(
                        self.direction_divergence,
                        trans,
                        ip,
                        (),
                        "direction_divergence",
                    ),
                    float(point[0]),
                    self.toroidal_mode,
                    direction_factor=self.direction_factor,
                    constraint_sign=self.constraint_sign,
                )
            )
        elmat.SetSize(*local.shape)
        elmat.Assign(0.0)
        elmat.GetDataArray()[:, :] = self._part(local)


class Toric2DaWeakDirectionalDerivativeAdjointIntegrator(
    Toric2DaWeakDirectionalDerivativeIntegrator
):
    """The upper saddle block ``-D^H`` assembled from the identical kernel."""

    def AssembleElementMatrix2(self, trial_fe, test_fe, trans, elmat):
        tmp = mfem.DenseMatrix(trial_fe.GetDof(), test_fe.GetDof())
        super().AssembleElementMatrix2(test_fe, trial_fe, trans, tmp)
        values = np.asarray(tmp.GetDataArray(), dtype=float).reshape(
            tmp.Height(), tmp.Width()
        ).copy()
        if not self._realimag:
            values *= -1.0
        elmat.SetSize(tmp.Width(), tmp.Height())
        elmat.Assign(0.0)
        elmat.GetDataArray()[:, :] = values.T


def _apply_complex_dof_transform(matrix, transformation, method):
    if transformation is None or transformation.IsIdentity():
        return np.asarray(matrix, dtype=np.complex128)
    result = np.zeros_like(np.asarray(matrix, dtype=np.complex128))
    for imaginary in (False, True):
        dense = mfem.DenseMatrix(matrix.shape[0], matrix.shape[1])
        dense.GetDataArray()[:, :] = matrix.imag if imaginary else matrix.real
        getattr(transformation, method)(dense)
        if imaginary:
            result.imag[:, :] = dense.GetDataArray()
        else:
            result.real[:, :] = dense.GetDataArray()
    return result


def _outward_scaled_normal(face_trans, elem_trans):
    jacobian = face_trans.Jacobian()
    scaled = mfem.Vector(2)
    mfem.CalcOrtho(jacobian, scaled)
    normal = np.asarray(scaled.GetDataArray(), dtype=float).copy()
    # The chord from a curved element's physical centre can point inward
    # on a thin concave face. A reference-centre ray always points out of
    # the reference triangle/quad. Push it through the local Jacobian.
    ip = elem_trans.GetIntPoint()
    center_ip = mfem.Geometries.GetCenter(elem_trans.GetGeometryType())
    reference_ray = np.array([ip.x - center_ip.x, ip.y - center_ip.y])
    outward = elem_trans.Jacobian().GetDataArray() @ reference_ray
    orientation = float(np.dot(normal, outward))
    if not np.isfinite(orientation) or orientation == 0.0:
        raise ValueError("Degenerate face normal in the EM2Da directional derivative")
    if orientation < 0.0:
        normal *= -1.0
    return normal


def _iter_boundary_matrices(
    e_fes,
    aux_fes,
    direction,
    component,
    *,
    trial_kind,
    direction_factor,
    auxiliary_basis,
    constraint_sign,
    element_attributes=None,
    boundary_attributes=None,
    boundary_ir=None,
):
    """Yield selected-subdomain boundary matrices for ``-D``.

    MFEM permits an internal interface to be represented by a boundary
    element.  Such an interface is essential when the hot operator occupies
    only the plasma attribute and Maxwell vacuum occupies the neighbouring
    attributes.  Work from the underlying face transformation, choose the
    one selected adjacent element, and skip marked faces whose two adjacent
    elements are both selected.  This also prevents any geometry callback
    from being evaluated in vacuum.
    """

    mesh = e_fes.GetMesh()
    allowed_elements = (
        None
        if element_attributes is None
        else {int(value) for value in element_attributes}
    )
    allowed_boundaries = (
        None
        if boundary_attributes is None
        else {int(value) for value in boundary_attributes}
    )
    for bdr_no in range(mesh.GetNBE()):
        if not _selected(mesh.GetBdrAttribute(bdr_no), allowed_boundaries):
            continue
        face_no, _ = mesh.GetBdrElementFace(bdr_no)
        face = mesh.GetFaceElementTransformations(face_no)
        if face is None:
            continue
        adjacent = []
        for side, elem_no in ((1, int(face.Elem1No)), (2, int(face.Elem2No))):
            if elem_no < 0:
                continue
            if _selected(mesh.GetAttribute(elem_no), allowed_elements):
                adjacent.append((side, elem_no))
        if len(adjacent) != 1:
            # Zero selected sides is outside the hot domain.  Two selected
            # sides is a marked internal surface, not the boundary of the
            # selected domain union.
            continue
        side, elem_no = adjacent[0]
        trial_fe = e_fes.GetFE(elem_no)
        test_fe = aux_fes.GetFE(elem_no)
        if side == 1:
            elem_trans = face.GetElement1Transformation()
            get_elem_ip = face.GetElement1IntPoint
        else:
            elem_trans = face.GetElement2Transformation()
            get_elem_ip = face.GetElement2IntPoint
        face_trans = face.Face
        if boundary_ir is None:
            order = trial_fe.GetOrder() + test_fe.GetOrder() + elem_trans.OrderW() + 2
            rule = mfem.IntRules.Get(face_trans.GetGeometryType(), order)
        else:
            rule = boundary_ir
        local = np.zeros((test_fe.GetDof(), trial_fe.GetDof()), dtype=np.complex128)
        for iq in range(rule.GetNPoints()):
            ip = rule.IntPoint(iq)
            face.SetAllIntPoints(ip)
            elem_ip = get_elem_ip()
            elem_trans.SetIntPoint(elem_ip)
            basis = _basis(auxiliary_basis, elem_trans, elem_ip)
            trial = _field_samples(
                trial_fe, elem_trans, elem_ip, trial_kind, None, basis
            )
            projected = projected_component_samples(trial, basis, component)
            local += float(ip.weight) * weak_directional_boundary_kernel(
                _scalar_shape(test_fe, elem_ip),
                projected,
                _eval(direction, elem_trans, elem_ip, (3,), "direction"),
                _outward_scaled_normal(face_trans, elem_trans),
                float(_point2(elem_trans, elem_ip)[0]),
                direction_factor=direction_factor,
                constraint_sign=constraint_sign,
            )
        trial_dt = e_fes.GetElementDofTransformation(elem_no)
        test_dt = aux_fes.GetElementDofTransformation(elem_no)
        if trial_dt is not None and not trial_dt.IsIdentity():
            local = _apply_complex_dof_transform(
                local, trial_dt, "TransformDualRows"
            )
        if test_dt is not None and not test_dt.IsIdentity():
            local = _apply_complex_dof_transform(
                local, test_dt, "TransformDualCols"
            )
        yield elem_no, local


def _iter_broken_face_matrices(
    e_fes,
    aux_fes,
    direction,
    component,
    *,
    trial_kind,
    direction_factor,
    auxiliary_basis,
    constraint_sign,
    element_attributes=None,
    excluded_boundary_attributes=None,
    face_ir=None,
):
    """Yield every selected element's complete broken-boundary matrix.

    A local component of an H(curl) field need not be globally H1.  Applying
    integration by parts over the whole domain and retaining only its outer
    boundary therefore drops the interior jump flux.  The broken derivative
    instead integrates by parts independently on every element.  Each
    internal face is consequently visited once from each adjacent element,
    with that element's own volume-field trace and outward normal.  For a
    continuous scalar component the two contributions cancel after global
    assembly; for a normal H(curl) jump they supply exactly the missing term.

    The returned matrices contain only the face contribution.  Add them to
    :class:`Toric2DaWeakDirectionalDerivativeIntegrator`; do not also add the
    outer-boundary-only integrator.
    """

    mesh = e_fes.GetMesh()
    if int(mesh.Dimension()) != 2:
        raise ValueError("the EM2Da broken face flux requires a 2-D mesh")
    allowed_elements = (
        None
        if element_attributes is None
        else {int(value) for value in element_attributes}
    )
    excluded_boundaries = (
        set()
        if excluded_boundary_attributes is None
        else {int(value) for value in excluded_boundary_attributes}
    )
    # An MFEM internal material interface may also be represented by a
    # boundary element.  Build the face-to-boundary-attribute relation once
    # so a selected-side flux can be suppressed without touching ordinary
    # element faces or any other physical boundary.
    face_boundary_attributes = {}
    if excluded_boundaries:
        for bdr_no in range(int(mesh.GetNBE())):
            face_no, _ = mesh.GetBdrElementFace(bdr_no)
            face_boundary_attributes.setdefault(int(face_no), set()).add(
                int(mesh.GetBdrAttribute(bdr_no))
            )
    for elem_no in range(int(mesh.GetNE())):
        if not _selected(mesh.GetAttribute(elem_no), allowed_elements):
            continue
        trial_fe = e_fes.GetFE(elem_no)
        test_fe = aux_fes.GetFE(elem_no)
        local = np.zeros(
            (test_fe.GetDof(), trial_fe.GetDof()), dtype=np.complex128
        )
        # In a 2-D MFEM mesh, codimension-one faces are the mesh edges.
        # ``GetElementFaces`` depends on an optional ``el_to_face`` cache
        # which some valid in-memory 2-D meshes do not generate; the edge
        # table is authoritative and is already required by the ND space.
        face_numbers = mesh.GetElementEdges(elem_no)[0]
        for face_no in face_numbers:
            if excluded_boundaries.intersection(
                face_boundary_attributes.get(int(face_no), ())
            ):
                continue
            face = mesh.GetFaceElementTransformations(int(face_no))
            if face is None or face.Face is None:
                raise RuntimeError("MFEM returned an incomplete element face")
            if int(face.Elem1No) == elem_no:
                elem_trans = face.GetElement1Transformation()
                get_elem_ip = face.GetElement1IntPoint
            elif int(face.Elem2No) == elem_no:
                elem_trans = face.GetElement2Transformation()
                get_elem_ip = face.GetElement2IntPoint
            else:
                raise RuntimeError("element is not adjacent to its listed face")
            face_trans = face.Face
            if face_ir is None:
                order = (
                    trial_fe.GetOrder()
                    + test_fe.GetOrder()
                    + elem_trans.OrderW()
                    + 2
                )
                rule = mfem.IntRules.Get(
                    face_trans.GetGeometryType(), order
                )
            else:
                rule = face_ir
            for iq in range(rule.GetNPoints()):
                ip = rule.IntPoint(iq)
                face.SetAllIntPoints(ip)
                elem_ip = get_elem_ip()
                elem_trans.SetIntPoint(elem_ip)
                basis = _basis(auxiliary_basis, elem_trans, elem_ip)
                trial = _field_samples(
                    trial_fe,
                    elem_trans,
                    elem_ip,
                    trial_kind,
                    None,
                    basis,
                )
                projected = projected_component_samples(
                    trial, basis, component
                )
                local += float(ip.weight) * weak_directional_boundary_kernel(
                    _scalar_shape(test_fe, elem_ip),
                    projected,
                    _eval(direction, elem_trans, elem_ip, (3,), "direction"),
                    _outward_scaled_normal(face_trans, elem_trans),
                    float(_point2(elem_trans, elem_ip)[0]),
                    direction_factor=direction_factor,
                    constraint_sign=constraint_sign,
                )
        trial_dt = e_fes.GetElementDofTransformation(elem_no)
        test_dt = aux_fes.GetElementDofTransformation(elem_no)
        if trial_dt is not None and not trial_dt.IsIdentity():
            local = _apply_complex_dof_transform(
                local, trial_dt, "TransformDualRows"
            )
        if test_dt is not None and not test_dt.IsIdentity():
            local = _apply_complex_dof_transform(
                local, test_dt, "TransformDualCols"
            )
        yield elem_no, local


class Toric2DaBrokenFaceFluxElementIntegrator(
    _ComplexIntegrator, mfem.PyBilinearFormIntegrator
):
    """All-element face flux paired with the broken weak derivative."""

    def __init__(
        self,
        e_fes,
        aux_fes,
        direction,
        component,
        *,
        trial_kind,
        direction_factor=1.0 + 0.0j,
        auxiliary_basis=None,
        constraint_sign=-1.0,
        element_attributes: Sequence[int] | None = None,
        excluded_boundary_attributes: Sequence[int] | None = None,
        face_ir=None,
        ir=None,
    ):
        mfem.PyBilinearFormIntegrator.__init__(self, ir)
        self._realimag = True
        self._local_by_element = dict(
            _iter_broken_face_matrices(
                e_fes,
                aux_fes,
                direction,
                int(component),
                trial_kind=trial_kind,
                direction_factor=complex(direction_factor),
                auxiliary_basis=auxiliary_basis,
                constraint_sign=float(constraint_sign),
                element_attributes=element_attributes,
                excluded_boundary_attributes=excluded_boundary_attributes,
                face_ir=face_ir,
            )
        )

    def AssembleElementMatrix(self, el, trans, elmat):
        self.AssembleElementMatrix2(el, el, trans, elmat)

    def AssembleElementMatrix2(self, trial_fe, test_fe, trans, elmat):
        shape = (test_fe.GetDof(), trial_fe.GetDof())
        local = self._local_by_element.get(
            int(trans.ElementNo), np.zeros(shape, dtype=np.complex128)
        )
        if np.shape(local) != shape:
            raise ValueError("broken face matrix does not match element spaces")
        elmat.SetSize(*shape)
        elmat.Assign(0.0)
        elmat.GetDataArray()[:, :] = self._part(local)


class Toric2DaBrokenFaceFluxElementAdjointIntegrator(
    Toric2DaBrokenFaceFluxElementIntegrator
):
    """Hermitian adjoint of the all-element broken face flux."""

    def AssembleElementMatrix2(self, trial_fe, test_fe, trans, elmat):
        tmp = mfem.DenseMatrix(trial_fe.GetDof(), test_fe.GetDof())
        super().AssembleElementMatrix2(test_fe, trial_fe, trans, tmp)
        values = np.asarray(tmp.GetDataArray(), dtype=float).reshape(
            tmp.Height(), tmp.Width()
        ).copy()
        if not self._realimag:
            values *= -1.0
        elmat.SetSize(tmp.Width(), tmp.Height())
        elmat.Assign(0.0)
        elmat.GetDataArray()[:, :] = values.T


class Toric2DaBoundaryFluxElementIntegrator(
    _ComplexIntegrator, mfem.PyBilinearFormIntegrator
):
    """Global-boundary contribution paired with the lower ``-D`` block."""

    def __init__(
        self,
        e_fes,
        aux_fes,
        direction,
        component,
        *,
        trial_kind,
        direction_factor=1.0 + 0.0j,
        auxiliary_basis=None,
        constraint_sign=-1.0,
        element_attributes: Sequence[int] | None = None,
        boundary_attributes: Sequence[int] | None = None,
        boundary_ir=None,
        ir=None,
    ):
        mfem.PyBilinearFormIntegrator.__init__(self, ir)
        self._realimag = True
        self._local_by_element = {}
        for elem_no, local in _iter_boundary_matrices(
            e_fes,
            aux_fes,
            direction,
            int(component),
            trial_kind=trial_kind,
            direction_factor=complex(direction_factor),
            auxiliary_basis=auxiliary_basis,
            constraint_sign=float(constraint_sign),
            element_attributes=element_attributes,
            boundary_attributes=boundary_attributes,
            boundary_ir=boundary_ir,
        ):
            self._local_by_element[elem_no] = (
                self._local_by_element.get(elem_no, 0.0) + local
            )

    def AssembleElementMatrix(self, el, trans, elmat):
        self.AssembleElementMatrix2(el, el, trans, elmat)

    def AssembleElementMatrix2(self, trial_fe, test_fe, trans, elmat):
        shape = (test_fe.GetDof(), trial_fe.GetDof())
        local = self._local_by_element.get(
            int(trans.ElementNo), np.zeros(shape, dtype=np.complex128)
        )
        if np.shape(local) != shape:
            raise ValueError("boundary matrix does not match element spaces")
        elmat.SetSize(*shape)
        elmat.Assign(0.0)
        elmat.GetDataArray()[:, :] = self._part(local)


class Toric2DaBoundaryFluxElementAdjointIntegrator(
    Toric2DaBoundaryFluxElementIntegrator
):
    """Hermitian adjoint of the reduced boundary-flux element matrix."""

    def AssembleElementMatrix2(self, trial_fe, test_fe, trans, elmat):
        tmp = mfem.DenseMatrix(trial_fe.GetDof(), test_fe.GetDof())
        super().AssembleElementMatrix2(test_fe, trial_fe, trans, tmp)
        values = np.asarray(tmp.GetDataArray(), dtype=float).reshape(
            tmp.Height(), tmp.Width()
        ).copy()
        if not self._realimag:
            values *= -1.0
        elmat.SetSize(tmp.Width(), tmp.Height())
        elmat.Assign(0.0)
        elmat.GetDataArray()[:, :] = values.T


__all__ = [
    "Toric2DaBoundaryFluxElementAdjointIntegrator",
    "Toric2DaBoundaryFluxElementIntegrator",
    "Toric2DaBrokenFaceFluxElementAdjointIntegrator",
    "Toric2DaBrokenFaceFluxElementIntegrator",
    "Toric2DaCylindricalScalarMassIntegrator",
    "Toric2DaFieldMassIntegrator",
    "Toric2DaPhysicalMatrixMassIntegrator",
    "Toric2DaWeakDirectionalDerivativeAdjointIntegrator",
    "Toric2DaWeakDirectionalDerivativeIntegrator",
]
