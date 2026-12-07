"""Mixed/auxiliary-variable discretization of the 3-D TORIC FLR operator.

The legacy :mod:`toric_flr_3d_mfem` adapter differentiates an H(curl) shape
function by sampling it at two nearby points.  That is useful as a quick
check, but it is not a conforming derivative discretization.  This module
uses a weak directional derivative instead.

For each physical component and each TORIC coordinate direction introduce an
H1 auxiliary field.  The legacy API names ``grad_eta`` and ``grad_psi`` mean
the coordinate tangent vectors ``dx/deta`` and ``dx/dpsi``; they are not the
reciprocal vectors ``grad(eta)`` and ``grad(psi)``.  The fields are

    G_eta,j = -i (dx/deta) . grad(E_j),
    G_psi,j =    (dx/dpsi) . grad(E_j).

The ``-i`` is required because TORIC uses ``exp(+i*m*eta)`` and its second
operator channel is the Fourier integer ``m``: ``m E = -i dE/deta``.

It is defined by the mixed equation

    (W, G_a,j) + (a . grad(W), E_j) +
    ((div a) W, E_j) - integral_boundary W (a . n) E_j = 0.

The boundary term is assembled from the volume H(curl) shape functions on
each boundary face.  It is essential when the physical field has a nonzero
normal trace; for compactly supported test functions it vanishes.  Crucially,
the volume mixed matrix needs only ``CalcDShape`` for the H1 test and
``CalcPhysVShape`` for the H(curl) trial; it never finite-differences an
H(curl) basis function.

``Toric3DFLRMixedAssembler`` additionally builds the sparse first-order
system for the factorized TORIC form ``T^H alpha T``.  The block unknowns are

    [ E, G_eta, G_psi, lambda_eta, lambda_psi ],

where each G/lambda group has three scalar H1 components.  The returned
``mfem.BlockOperator`` is an assembly/validation object; Petra-M's existing
real/imag driver can use the same blocks when it creates its global block
system.

The direction providers may be complex (for example the ``S^{-T}`` direction
inside a linear PML).  All derivative and boundary-flux integrators retain the
complex local matrix and select its real or imaginary component only at the
Petra-M assembly call.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np


def _default_direction_divergence(direction: Any) -> Any:
    """Infer zero only for a constant direction; reject unknown fields."""

    if direction is None:
        return 0.0
    if callable(direction) or hasattr(direction, "Eval"):
        raise ValueError(
            "a variable TORIC FLR direction requires direction_divergence; "
            "zero divergence cannot be inferred safely"
        )
    value = np.asarray(direction)
    if value.shape != (3,):
        raise ValueError("a constant TORIC FLR direction must have shape (3,)")
    return 0.0

from petram.mfem_config import use_parallel

if use_parallel:
    import mfem.par as mfem
else:  # pragma: no cover - exercised by a serial MFEM installation
    import mfem.ser as mfem


def _bilinear_form(fes):
    """Construct the serial or ParMFEM bilinear form for ``fes``."""

    return mfem.ParBilinearForm(fes) if use_parallel else mfem.BilinearForm(fes)


def _mixed_bilinear_form(trial_fes, test_fes):
    """Construct a mixed form with the correct distributed backend."""

    return (
        mfem.ParMixedBilinearForm(trial_fes, test_fes)
        if use_parallel
        else mfem.MixedBilinearForm(trial_fes, test_fes)
    )


def _space_size(fes):
    """Return the algebraic size used by MFEM's local BlockOperator."""

    return int(fes.GetTrueVSize() if use_parallel else fes.GetVSize())


def _assembled_form_matrix(form):
    """Return a form matrix in the same algebraic space as the block system."""

    if use_parallel:
        # ParBilinearForm/ParMixedBilinearForm keep their element-local
        # SparseMatrix in SpMat().  ParallelAssemble applies the restriction
        # to true test/trial DOFs, which is what BlockOperator uses below.
        return form.ParallelAssemble()
    return form.SpMat()


def _point(trans, ip) -> np.ndarray:
    value = trans.Transform(ip)
    if hasattr(value, "GetDataArray"):
        return np.asarray(value.GetDataArray(), dtype=float).reshape(-1).copy()
    return np.asarray(value, dtype=float).reshape(-1).copy()


def _eval(value: Any, trans, ip, shape: tuple[int, ...], name: str) -> np.ndarray:
    """Evaluate a constant/callable/MFEM coefficient with a fixed shape."""

    if hasattr(value, "Eval"):
        if len(shape) == 0:
            return np.asarray(value.Eval(trans, ip), dtype=np.complex128)
        if len(shape) == 1:
            buffer = mfem.Vector(int(np.prod(shape)))
            value.Eval(buffer, trans, ip)
            result = np.asarray(buffer.GetDataArray(), dtype=np.complex128)
        elif len(shape) == 2:
            buffer = mfem.DenseMatrix(*shape)
            value.Eval(buffer, trans, ip)
            result = np.asarray(buffer.GetDataArray(), dtype=np.complex128)
        else:
            raise ValueError(f"{name} coefficient shape is unsupported")
        try:
            return result.reshape(shape)
        except ValueError as exc:
            raise ValueError(f"{name} coefficient has the wrong shape") from exc

    if callable(value):
        result = np.asarray(value(_point(trans, ip)), dtype=np.complex128)
    else:
        result = np.asarray(value, dtype=np.complex128)
    if result.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {result.shape}")
    return result


def cylindrical_auxiliary_basis(point: Any) -> np.ndarray:
    """Return columns ``(e_R, e_phi, e_Z)`` about the Cartesian z axis."""

    x, y, _ = np.asarray(point, dtype=float).reshape(3)
    radius = float(np.hypot(x, y))
    if radius <= np.finfo(float).tiny:
        raise ZeroDivisionError("the cylindrical auxiliary basis is singular at R=0")
    cosine = x / radius
    sine = y / radius
    return np.asarray(
        [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]],
        dtype=float,
    )


def cylindrical_auxiliary_basis_gradient(point: Any) -> np.ndarray:
    """Return ``gradient[i,c,j] = d basis[i,c] / d x[j]``."""

    x, y, _ = np.asarray(point, dtype=float).reshape(3)
    radius = float(np.hypot(x, y))
    if radius <= np.finfo(float).tiny:
        raise ZeroDivisionError("the cylindrical auxiliary basis is singular at R=0")
    cosine = x / radius
    sine = y / radius
    e_r = np.asarray([cosine, sine, 0.0])
    e_phi = np.asarray([-sine, cosine, 0.0])
    dphi = np.asarray([-sine / radius, cosine / radius, 0.0])
    gradient = np.zeros((3, 3, 3), dtype=float)
    for j in range(3):
        gradient[:, 0, j] = e_phi * dphi[j]
        gradient[:, 1, j] = -e_r * dphi[j]
    return gradient


def _auxiliary_basis_value(value: Any, trans, ip) -> np.ndarray:
    if value is None:
        return np.eye(3, dtype=np.complex128)
    return _eval(value, trans, ip, (3, 3), "auxiliary_basis")


def _auxiliary_basis_directional_derivative(
    basis: Any,
    basis_gradient: Any,
    direction: np.ndarray,
    trans,
    ip,
) -> np.ndarray:
    if basis_gradient is None:
        if basis is None or (not callable(basis) and not hasattr(basis, "Eval")):
            return np.zeros((3, 3), dtype=np.complex128)
        raise ValueError(
            "a variable auxiliary_basis requires auxiliary_basis_gradient"
        )
    gradient = _eval(
        basis_gradient, trans, ip, (3, 3, 3), "auxiliary_basis_gradient"
    )
    return np.einsum("icj,j->ic", gradient, direction)


def _scalar_shape_and_gradient(fe, trans, ip) -> tuple[np.ndarray, np.ndarray]:
    """Return H1 shape values and physical gradients."""

    shape = mfem.Vector(fe.GetDof())
    fe.CalcShape(ip, shape)
    dshape = mfem.DenseMatrix(fe.GetDof(), fe.GetDim())
    fe.CalcDShape(ip, dshape)
    physical = mfem.DenseMatrix(fe.GetDof(), trans.GetSpaceDim())
    mfem.Mult(dshape, trans.AdjugateJacobian(), physical)
    weight = float(trans.Weight())
    if abs(weight) <= np.finfo(float).tiny:
        raise ZeroDivisionError("degenerate element transformation")
    return (
        np.asarray(shape.GetDataArray(), dtype=float).copy(),
        np.asarray(physical.GetDataArray(), dtype=float).reshape(
            fe.GetDof(), trans.GetSpaceDim()
        ).copy() / weight,
    )


def _physical_vector_shape(fe, trans, ip) -> np.ndarray:
    shape = mfem.DenseMatrix(fe.GetDof(), trans.GetSpaceDim())
    if hasattr(fe, "CalcPhysVShape"):
        fe.CalcPhysVShape(trans, shape)
    else:
        fe.CalcVShape(trans, shape)
    return np.asarray(shape.GetDataArray(), dtype=float).reshape(
        fe.GetDof(), trans.GetSpaceDim()
    ).copy()


def _sparse_to_csr(matrix):
    """Copy an MFEM sparse matrix into a SciPy CSR matrix."""

    from scipy.sparse import csr_matrix

    row_ptr = np.asarray(matrix.GetIArray(), dtype=np.int64).reshape(-1).copy()
    col_ind = np.asarray(matrix.GetJArray(), dtype=np.int64).reshape(-1).copy()
    data = np.asarray(matrix.GetDataArray(), dtype=float).reshape(-1).copy()
    return csr_matrix(
        (data, col_ind, row_ptr),
        shape=(int(matrix.Height()), int(matrix.Width())),
    )


def _decode_element_vdofs(vdofs: Iterable[int]) -> tuple[np.ndarray, np.ndarray]:
    """Decode MFEM signed element vdofs into indices and orientation signs."""

    encoded = np.asarray(list(vdofs), dtype=np.int64)
    indices = np.where(encoded < 0, -1 - encoded, encoded)
    signs = np.where(encoded < 0, -1.0, 1.0)
    return indices.astype(np.int64), signs.astype(float)


def _realimag_part(value: np.ndarray, mode: str) -> np.ndarray:
    """Select the real or imaginary MFEM assembly component."""

    if mode not in ("real", "imag"):
        raise ValueError("mode must be 'real' or 'imag'")
    value = np.asarray(value, dtype=np.complex128)
    return value.real if mode == "real" else value.imag


def _apply_complex_dof_transform(
    matrix: np.ndarray, transformation: Any, method: str
) -> np.ndarray:
    """Apply a real MFEM dof transformation to both complex components."""

    if transformation is None or transformation.IsIdentity():
        return np.asarray(matrix, dtype=np.complex128)
    result = np.zeros_like(np.asarray(matrix, dtype=np.complex128))
    for part in ("real", "imag"):
        dense = mfem.DenseMatrix(matrix.shape[0], matrix.shape[1])
        dense.GetDataArray()[:, :] = (
            matrix.real if part == "real" else matrix.imag
        )
        getattr(transformation, method)(dense)
        values = np.asarray(dense.GetDataArray(), dtype=float).copy()
        if part == "real":
            result.real[:, :] = values
        else:
            result.imag[:, :] = values
    return result


def _iter_boundary_flux_local_matrices(
    e_fes,
    aux_fes,
    direction: Any,
    component: int,
    *,
    direction_factor: complex = 1.0 + 0.0j,
    auxiliary_basis: Any = None,
    cylindrical_measure: bool = False,
    element_attributes: Sequence[int] | None = None,
    ir=None,
):
    """Yield exact local boundary matrices for ``W (a.n) E_component``.

    This routine intentionally uses the volume finite elements on the first
    element adjacent to each boundary face.  The H(curl) normal component is
    not part of its conforming *face trace*, so assembling this term through a
    trace finite element would silently discard part of the Cartesian field.
    The yielded tuples are ``(boundary_index, element_index, local_matrix,
    trial_vdofs, test_vdofs)``.  Signed vdofs cover the usual Nedelec
    orientation changes;
    when MFEM supplies a higher-order local DofTransformation, it is applied
    on the correct matrix side before global assembly.  Keeping this local
    representation separate lets the same face calculation feed either the
    serial diagnostic CSR path or MFEM's standard element assembly path used
    by a parallel mixed form.
    """

    if component not in (0, 1, 2):
        raise ValueError("component must be 0, 1, or 2")

    mesh = e_fes.GetMesh()
    allowed_attributes = (
        None
        if element_attributes is None
        else {int(value) for value in element_attributes}
    )
    for bdr_no in range(mesh.GetNBE()):
        face = mesh.GetBdrFaceTransformations(bdr_no)
        if face is None:
            continue
        elem_no = int(face.Elem1No)
        if (
            allowed_attributes is not None
            and int(mesh.GetAttribute(elem_no)) not in allowed_attributes
        ):
            continue
        trial_fe = e_fes.GetFE(elem_no)
        test_fe = aux_fes.GetFE(elem_no)
        elem_trans = face.GetElement1Transformation()
        face_trans = face.Face
        if face_trans is None or elem_trans is None:
            raise ValueError("MFEM returned an incomplete boundary transformation")
        if ir is None:
            order = (
                trial_fe.GetOrder()
                + test_fe.GetOrder()
                + elem_trans.OrderW()
                + 2
            )
            face_ir = mfem.IntRules.Get(face_trans.GetGeometryType(), order)
        else:
            face_ir = ir

        nt = test_fe.GetDof()
        nu = trial_fe.GetDof()
        # The mapped PML direction can be complex.  Keep both parts until the
        # caller selects the Petra-M real/imag assembly mode.
        local = np.zeros((nt, nu), dtype=np.complex128)
        for iq in range(face_ir.GetNPoints()):
            ip = face_ir.IntPoint(iq)
            face.SetAllIntPoints(ip)
            elem_ip = face.GetElement1IntPoint()
            elem_trans.SetIntPoint(elem_ip)
            test_shape = mfem.Vector(nt)
            test_fe.CalcShape(elem_ip, test_shape)
            trial_values = _physical_vector_shape(trial_fe, elem_trans, elem_ip)
            direction_value = complex(direction_factor) * _eval(
                direction, elem_trans, elem_ip, (3,), "direction"
            )
            basis = _auxiliary_basis_value(
                auxiliary_basis, elem_trans, elem_ip
            )
            area_vector = Toric3DBoundaryDirectionalDerivativeIntegrator._outward_scaled_normal(
                face_trans, elem_trans, elem_ip
            )
            measure = float(ip.weight)
            if cylindrical_measure:
                measure *= float(_point(elem_trans, elem_ip)[0])
            local += (
                measure
                * np.dot(direction_value, area_vector)
                * np.asarray(test_shape.GetDataArray(), dtype=float)[:, None]
                * (trial_values @ basis[:, component])[None, :]
            )

        trial_vdofs = e_fes.GetElementVDofs(elem_no)
        test_vdofs = aux_fes.GetElementVDofs(elem_no)

        # Apply any non-sign local transformation before the signed-vdof
        # orientation factors.  For the current H1 auxiliary space the row
        # transform is normally absent; an H(curl) higher-order space can
        # still carry a face permutation in its column transform.  The serial
        # CSR path applies the signed factors below; MFEM's element assembly
        # applies them from the signed vdof arrays.
        trial_dt = e_fes.GetElementDofTransformation(elem_no)
        test_dt = aux_fes.GetElementDofTransformation(elem_no)
        if trial_dt is not None and not trial_dt.IsIdentity():
            # Each matrix row is a trial-space covector, hence the trial
            # transformation acts on the matrix rows (the matrix columns).
            local = _apply_complex_dof_transform(
                local, trial_dt, "TransformDualRows"
            )
        if test_dt is not None and not test_dt.IsIdentity():
            # Each matrix column is a test-space covector.
            local = _apply_complex_dof_transform(
                local, test_dt, "TransformDualCols"
            )
        yield (
            int(bdr_no),
            int(elem_no),
            local,
            np.asarray(trial_vdofs, dtype=np.int32).copy(),
            np.asarray(test_vdofs, dtype=np.int32).copy(),
        )


def _assemble_serial_boundary_flux(
    e_fes,
    aux_fes,
    direction: Any,
    component: int,
    *,
    direction_factor: complex = 1.0 + 0.0j,
    auxiliary_basis: Any = None,
    cylindrical_measure: bool = False,
    element_attributes: Sequence[int] | None = None,
    realimag: str = "real",
    ir=None,
    boundary_ir=None,
):
    """Assemble the exact boundary flux into a serial CSR matrix."""

    if use_parallel:
        raise NotImplementedError(
            "serial CSR boundary diagnostics are not available for a "
            "distributed MFEM space"
        )

    from scipy.sparse import coo_matrix

    rows = []
    cols = []
    values = []
    for _, _, local, trial_vdofs, test_vdofs in _iter_boundary_flux_local_matrices(
        e_fes,
        aux_fes,
        direction,
        component,
        direction_factor=direction_factor,
        auxiliary_basis=auxiliary_basis,
        cylindrical_measure=cylindrical_measure,
        element_attributes=element_attributes,
        ir=boundary_ir,
    ):
        trial_indices, trial_signs = _decode_element_vdofs(trial_vdofs)
        test_indices, test_signs = _decode_element_vdofs(test_vdofs)
        local = local * test_signs[:, None] * trial_signs[None, :]
        for il, row in enumerate(test_indices):
            for jl, col in enumerate(trial_indices):
                value = float(_realimag_part(local, realimag)[il, jl])
                if value != 0.0:
                    rows.append(int(row))
                    cols.append(int(col))
                    values.append(value)

    shape = (_space_size(aux_fes), _space_size(e_fes))
    return coo_matrix((values, (rows, cols)), shape=shape).tocsr()


def _assemble_boundary_flux_into_form(
    form,
    e_fes,
    aux_fes,
    direction: Any,
    component: int,
    *,
    direction_factor: complex = 1.0 + 0.0j,
    auxiliary_basis: Any = None,
    cylindrical_measure: bool = False,
    element_attributes: Sequence[int] | None = None,
    realimag: str = "real",
    ir=None,
    boundary_ir=None,
):
    """Add local face matrices through MFEM's mixed-form assembly API.

    ``MixedBilinearForm.AssembleElementMatrix`` assembles into the local
    sparse matrix; ``ParMixedBilinearForm.ParallelAssemble`` then performs the
    test/trial true-DOF restriction.  The element API is intentional: MFEM's
    ``AssembleBdrElementMatrix`` replaces the supplied vdofs with the 2-D
    trace vdofs, while this term needs the full volume H(curl) vdofs evaluated
    on a boundary face.  This avoids the unsafe Python face-integrator binding
    while retaining the exact volume trace used by
    :func:`_iter_boundary_flux_local_matrices`.
    """

    for _, elem_no, local, trial_vdofs, test_vdofs in (
        _iter_boundary_flux_local_matrices(
            e_fes,
            aux_fes,
            direction,
            component,
            direction_factor=direction_factor,
            auxiliary_basis=auxiliary_basis,
            cylindrical_measure=cylindrical_measure,
            element_attributes=element_attributes,
            ir=boundary_ir,
        )
    ):
        dense = mfem.DenseMatrix(local.shape[0], local.shape[1])
        dense.GetDataArray()[:, :] = _realimag_part(local, realimag)
        # The overload taking explicit vdofs is not portable across MFEM
        # versions, and the boundary overload deliberately substitutes trace
        # vdofs.  The volume-element overload uses exactly the same local
        # H(curl)/H1 numbering as the face calculation above.
        form.AssembleElementMatrix(elem_no, dense)


class Toric3DWeakDirectionalDerivativeIntegrator(mfem.PyBilinearFormIntegrator):
    """Mixed matrix for one component of ``a.grad(E)``.

    The trial space is an H(curl) vector space and the test space is a scalar
    H1 space.  The sign is chosen so that ``M G + B E = 0`` is equivalent to
    ``G = a.grad(E)`` after integration by parts; with the default ``sign=-1``
    the block constraint is ``M G - B E = 0``.
    """

    use_complex_coefficient = True

    def __init__(
        self,
        direction: Any,
        component: int,
        *,
        sign: float = -1.0,
        direction_factor: complex = 1.0 + 0.0j,
        direction_divergence: Any = None,
        auxiliary_basis: Any = None,
        auxiliary_basis_gradient: Any = None,
        differentiate_projected_field: bool = False,
        cylindrical_measure: bool = False,
        element_attributes: Sequence[int] | None = None,
        ir=None,
    ):
        mfem.PyBilinearFormIntegrator.__init__(self, ir)
        self.direction = direction
        self.direction_divergence = (
            _default_direction_divergence(direction)
            if direction_divergence is None else direction_divergence
        )
        self.component = int(component)
        self.sign = float(sign)
        self.direction_factor = complex(direction_factor)
        self.auxiliary_basis = auxiliary_basis
        self.auxiliary_basis_gradient = auxiliary_basis_gradient
        self.differentiate_projected_field = bool(
            differentiate_projected_field
        )
        self.cylindrical_measure = bool(cylindrical_measure)
        self.element_attributes = (
            None
            if element_attributes is None
            else {int(value) for value in element_attributes}
        )
        self._ir = ir
        self._realimag = True

    def set_realimag_mode(self, mode: str) -> None:
        if mode not in ("real", "imag"):
            raise ValueError("mode must be 'real' or 'imag'")
        self._realimag = mode == "real"

    def AssembleElementMatrix(self, el, trans, elmat):
        self.AssembleElementMatrix2(el, el, trans, elmat)

    def AssembleElementMatrix2(self, trial_fe, test_fe, trans, elmat):
        if trans.GetSpaceDim() != 3:
            raise ValueError("the mixed TORIC FLR derivative requires a 3-D mesh")
        if self.component not in (0, 1, 2):
            raise ValueError("component must be 0, 1, or 2")
        if self._ir is None:
            order = trial_fe.GetOrder() + test_fe.GetOrder() + trans.OrderW() + 2
            self._ir = mfem.IntRules.Get(trial_fe.GetGeomType(), order)

        nt = test_fe.GetDof()
        nu = trial_fe.GetDof()
        if (
            self.element_attributes is not None
            and int(trans.Attribute) not in self.element_attributes
        ):
            elmat.SetSize(nt, nu)
            elmat.Assign(0.0)
            return
        local = np.zeros((nt, nu), dtype=np.complex128)
        for iq in range(self._ir.GetNPoints()):
            ip = self._ir.IntPoint(iq)
            trans.SetIntPoint(ip)
            direction = self.direction_factor * _eval(
                self.direction, trans, ip, (3,), "direction"
            )
            test_shape, test_grad = _scalar_shape_and_gradient(test_fe, trans, ip)
            divergence = self.direction_factor * complex(_eval(
                self.direction_divergence, trans, ip, (), "direction_divergence"
            ))
            trial_values = _physical_vector_shape(trial_fe, trans, ip)
            basis = _auxiliary_basis_value(self.auxiliary_basis, trans, ip)
            if self.differentiate_projected_field:
                # TORIC differentiates the scalar local component q_c.E.
                # Its integration-by-parts form contains no derivative of
                # q_c.  The default branch instead represents
                # q_c.(a.grad E), for which the connection term is required.
                basis_derivative = np.zeros((3, 3), dtype=np.complex128)
            else:
                basis_derivative = _auxiliary_basis_directional_derivative(
                    self.auxiliary_basis,
                    self.auxiliary_basis_gradient,
                    direction,
                    trans,
                    ip,
                )
            basis_vector = basis[:, self.component]
            connection = basis_derivative[:, self.component]
            weak_scalar = test_grad @ direction + divergence * test_shape
            weak_vector = (
                weak_scalar[:, None] * basis_vector[None, :]
                + test_shape[:, None] * connection[None, :]
            )
            integrand = self.sign * weak_vector @ trial_values.T
            measure = float(trans.Weight()) * float(ip.weight)
            if self.cylindrical_measure:
                measure *= float(_point(trans, ip)[0])
            local += measure * integrand

        elmat.SetSize(nt, nu)
        elmat.Assign(0.0)
        elmat.GetDataArray()[:, :] = (
            local.real if self._realimag else local.imag
        )


class Toric3DWeakDirectionalDerivativeTransposeIntegrator(
    Toric3DWeakDirectionalDerivativeIntegrator
):
    """Transpose of the H1-test/H(curl)-trial weak derivative block.

    Petra-M's engine creates a MixedBilinearForm with the row space first in
    the global matrix, whereas the weak derivative is most naturally coded
    with H1 as the test space and H(curl) as the trial space.  MFEM's generic
    ``TransposeIntegrator`` is not consistently exposed for Python
    integrators across the serial/parallel bindings, so this small adapter
    performs the local transpose explicitly.  It calls the same conforming
    ``CalcDShape``/``CalcPhysVShape`` path and does not introduce a second
    derivative approximation.

    When ``conjugate_transpose`` is true, the real/imaginary split represents
    the Hermitian adjoint of the complex weak matrix.  If the parent matrix
    is ``B = Re(B) + i Im(B)``, the returned pieces are
    ``Re(B).T`` and ``-Im(B).T``.  This is distinct from an ordinary complex
    transpose and is required for the sesquilinear mixed saddle system.
    """

    def __init__(self, *args, conjugate_transpose=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.conjugate_transpose = bool(conjugate_transpose)

    def AssembleElementMatrix(self, el, trans, elmat):
        self.AssembleElementMatrix2(el, el, trans, elmat)

    def AssembleElementMatrix2(self, trial_fe, test_fe, trans, elmat):
        # Allocate the swapped local matrix explicitly.  Some parallel MFEM
        # Python bindings segfault when a zero-size DenseMatrix is passed
        # through a PyBilinearFormIntegrator callback before SetSize() is
        # reached by the parent implementation.
        tmp = mfem.DenseMatrix(trial_fe.GetDof(), test_fe.GetDof())
        # The parent expects (trial=H(curl), test=H1).  For this block the
        # MFEM form presents (trial=H1, test=H(curl)), hence the swap.
        super().AssembleElementMatrix2(test_fe, trial_fe, trans, tmp)
        values = np.asarray(tmp.GetDataArray(), dtype=float).reshape(
            tmp.Height(), tmp.Width()
        ).copy()
        elmat.SetSize(tmp.Width(), tmp.Height())
        elmat.Assign(0.0)
        if self.conjugate_transpose and not self._realimag:
            values *= -1.0
        elmat.GetDataArray()[:, :] = values.T


class Toric3DBoundaryFluxElementIntegrator(mfem.PyBilinearFormIntegrator):
    """Exact boundary term represented as a volume-element local matrix.

    ``MixedBilinearForm``'s ordinary boundary-integrator API exposes the
    lower-dimensional H(curl) trace and therefore cannot represent the full
    Cartesian component ``E_j`` used by the TORIC integration-by-parts
    identity.  This adapter precomputes the face contribution on each
    adjacent volume element and returns it when MFEM assembles that volume
    element.  It is the same local matrix used by the standalone parallel
    assembler, but now fits the Petra-M engine's normal form lifecycle.
    """

    use_complex_coefficient = True

    def __init__(
        self,
        e_fes,
        aux_fes,
        direction: Any,
        component: int,
        *,
        sign: float = 1.0,
        direction_factor: complex = 1.0 + 0.0j,
        auxiliary_basis: Any = None,
        cylindrical_measure: bool = False,
        element_attributes: Sequence[int] | None = None,
        ir=None,
        boundary_ir=None,
    ):
        mfem.PyBilinearFormIntegrator.__init__(self, ir)
        self.sign = float(sign)
        self.direction_factor = complex(direction_factor)
        self._ir = ir
        self._realimag = True
        self._local_by_element: dict[int, np.ndarray] = {}
        for _, elem_no, local, _, _ in _iter_boundary_flux_local_matrices(
            e_fes,
            aux_fes,
            direction,
            component,
            direction_factor=self.direction_factor,
            auxiliary_basis=auxiliary_basis,
            cylindrical_measure=cylindrical_measure,
            element_attributes=element_attributes,
            ir=boundary_ir,
        ):
            if elem_no in self._local_by_element:
                self._local_by_element[elem_no] += local
            else:
                self._local_by_element[elem_no] = np.asarray(
                    local, dtype=np.complex128
                ).copy()

    def set_realimag_mode(self, mode: str) -> None:
        if mode not in ("real", "imag"):
            raise ValueError("mode must be 'real' or 'imag'")
        self._realimag = mode == "real"

    def AssembleElementMatrix(self, el, trans, elmat):
        self.AssembleElementMatrix2(el, el, trans, elmat)

    def AssembleElementMatrix2(self, trial_fe, test_fe, trans, elmat):
        nt = test_fe.GetDof()
        nu = trial_fe.GetDof()
        local = self._local_by_element.get(int(trans.ElementNo))
        if local is None:
            local = np.zeros((nt, nu), dtype=np.complex128)
        if local.shape != (nt, nu):
            raise ValueError(
                "boundary flux local matrix shape does not match the "
                "volume trial/test finite elements"
            )
        elmat.SetSize(nt, nu)
        elmat.Assign(0.0)
        value = local.real if self._realimag else local.imag
        elmat.GetDataArray()[:, :] = self.sign * value


class Toric3DBoundaryFluxElementTransposeIntegrator(
    Toric3DBoundaryFluxElementIntegrator
):
    """Transpose of :class:`Toric3DBoundaryFluxElementIntegrator`.

    ``conjugate_transpose=True`` applies the same imaginary-part sign change
    as the volume weak-derivative transpose, so the returned real/imaginary
    pieces represent the Hermitian adjoint of the complex boundary flux.
    """

    def __init__(self, *args, conjugate_transpose=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.conjugate_transpose = bool(conjugate_transpose)

    def AssembleElementMatrix(self, el, trans, elmat):
        self.AssembleElementMatrix2(el, el, trans, elmat)

    def AssembleElementMatrix2(self, trial_fe, test_fe, trans, elmat):
        # See the volume transpose integrator: explicit dimensions are
        # required by some parallel MFEM Python bindings.
        tmp = mfem.DenseMatrix(trial_fe.GetDof(), test_fe.GetDof())
        super().AssembleElementMatrix2(test_fe, trial_fe, trans, tmp)
        values = np.asarray(tmp.GetDataArray(), dtype=float).reshape(
            tmp.Height(), tmp.Width()
        ).copy()
        elmat.SetSize(tmp.Width(), tmp.Height())
        elmat.Assign(0.0)
        if self.conjugate_transpose and not self._realimag:
            values *= -1.0
        elmat.GetDataArray()[:, :] = values.T


class Toric3DBoundaryDirectionalDerivativeIntegrator(
    mfem.PyBilinearFormIntegrator
):
    """Boundary flux for the weak directional derivative.

    The volume integrator above assembles

    ``B(W,E) = - integral_Omega (a . grad W) E``.

    The exact integration-by-parts identity is

    ``(W, a . grad E) = B(W,E) + integral_boundary W (a . n) E``.

    The exact assembler below evaluates this term directly with the volume
    element shape functions.  This class only retains the normal-orientation
    helper; registering it as an MFEM mixed face integrator would expose only
    the 2-D H(curl) trace and would be physically incomplete.
    """

    use_complex_coefficient = False

    def __init__(
        self,
        direction: Any,
        component: int,
        *,
        sign: float = 1.0,
        cylindrical_measure: bool = False,
        ir=None,
    ):
        mfem.PyBilinearFormIntegrator.__init__(self, ir)
        self.direction = direction
        self.component = int(component)
        self.sign = float(sign)
        self.cylindrical_measure = bool(cylindrical_measure)
        self._ir = ir

    @staticmethod
    def _outward_scaled_normal(face_trans, elem_trans, elem_ip):
        """Return the outward area vector ``n dS/dxi`` at a face point."""

        jacobian = face_trans.Jacobian()
        scaled = mfem.Vector(3)
        mfem.CalcOrtho(jacobian, scaled)
        area_vector = np.asarray(scaled.GetDataArray(), dtype=float).copy()
        if area_vector.size != 3:
            raise ValueError("TORIC 3-D boundary flux requires a 3-D face")

        # CalcOrtho follows the local face orientation.  For a boundary face
        # that orientation is not guaranteed to be the exterior normal, so
        # orient it with respect to the first element's centre.  This avoids
        # relying on mesh-element ordering and works for curved geometry as
        # long as the boundary element is locally star-shaped.
        face_point = np.asarray(face_trans.Transform(face_trans.GetIntPoint()), dtype=float)
        center_ip = mfem.Geometries.GetCenter(elem_trans.GetGeometryType())
        elem_center = np.asarray(elem_trans.Transform(center_ip), dtype=float)
        if float(np.dot(area_vector, face_point - elem_center)) < 0.0:
            area_vector *= -1.0
        return area_vector

    def AssembleElementMatrix(self, el, trans, elmat):
        # Boundary integrators are dispatched through AssembleFaceMatrix;
        # keep this method explicit so accidental domain registration fails
        # with a useful error rather than silently assembling the wrong form.
        raise RuntimeError(
            "Toric3DBoundaryDirectionalDerivativeIntegrator must be added "
            "with AddBoundaryIntegrator"
        )

    def AssembleElementMatrix2(self, trial_fe, test_fe, trans, elmat):
        raise RuntimeError(
            "use Toric3DAuxiliaryDerivativeAssembler for the exact volume "
            "boundary flux; MFEM trace assembly is not sufficient for H(curl)"
        )

    def AssembleFaceMatrix(
        self, trial_fe1, test_fe1, trial_fe2, test_fe2, trans, elmat
    ):
        raise RuntimeError(
            "use Toric3DAuxiliaryDerivativeAssembler for the exact volume "
            "boundary flux; MFEM mixed face binding is not used"
        )


class Toric3DFieldMassIntegrator(mfem.PyBilinearFormIntegrator):
    """One block of ``(T_test, alpha T_trial)`` without field derivatives."""

    use_complex_coefficient = True

    def __init__(
        self,
        ctj,
        Q,
        alpha,
        *,
        test_kind: str,
        trial_kind: str,
        test_component: int | None = None,
        trial_component: int | None = None,
        channel_test: int = 0,
        channel_trial: int = 0,
        eta_multiplier: complex = 0.0j,
        auxiliary_basis: Any = None,
        cylindrical_measure: bool = False,
        element_attributes: Sequence[int] | None = None,
        ir=None,
    ):
        mfem.PyBilinearFormIntegrator.__init__(self, ir)
        self.ctj = ctj
        self.Q = Q
        self.alpha = alpha
        self.test_kind = str(test_kind)
        self.trial_kind = str(trial_kind)
        self.test_component = test_component
        self.trial_component = trial_component
        self.channel_test = int(channel_test)
        self.channel_trial = int(channel_trial)
        self.eta_multiplier = complex(eta_multiplier)
        self.auxiliary_basis = auxiliary_basis
        self.cylindrical_measure = bool(cylindrical_measure)
        self.element_attributes = (
            None
            if element_attributes is None
            else {int(value) for value in element_attributes}
        )
        self._ir = ir
        self._realimag = True

    def set_realimag_mode(self, mode: str) -> None:
        if mode not in ("real", "imag"):
            raise ValueError("mode must be 'real' or 'imag'")
        self._realimag = mode == "real"

    def _A(self, trans, ip) -> np.ndarray:
        ctj = _eval(self.ctj, trans, ip, (3, 3, 3), "ctj")
        Q = _eval(self.Q, trans, ip, (3, 3), "Q").real
        matrices = (
            (ctj[:, :, 0] + self.eta_multiplier * ctj[:, :, 1]) @ Q.T,
            ctj[:, :, 1] @ Q.T,
            ctj[:, :, 2] @ Q.T,
        )
        return matrices

    @staticmethod
    def _mapped_values(fe, trans, ip, kind: str, component: int | None, A: np.ndarray,
                       channel: int, auxiliary_basis: np.ndarray) -> np.ndarray:
        if kind == "E":
            values = _physical_vector_shape(fe, trans, ip).T
            return A[channel] @ values
        if kind == "G":
            if component not in (0, 1, 2):
                raise ValueError("an auxiliary G block needs component 0, 1, or 2")
            shape, _ = _scalar_shape_and_gradient(fe, trans, ip)
            physical = auxiliary_basis[:, component]
            return (A[channel] @ physical)[:, None] * shape[None, :]
        raise ValueError("field kind must be 'E' or 'G'")

    def AssembleElementMatrix(self, el, trans, elmat):
        self.AssembleElementMatrix2(el, el, trans, elmat)

    def AssembleElementMatrix2(self, trial_fe, test_fe, trans, elmat):
        if self._ir is None:
            order = trial_fe.GetOrder() + test_fe.GetOrder() + trans.OrderW() + 2
            self._ir = mfem.IntRules.Get(trial_fe.GetGeomType(), order)
        nt = test_fe.GetDof()
        nu = trial_fe.GetDof()
        if (
            self.element_attributes is not None
            and int(trans.Attribute) not in self.element_attributes
        ):
            elmat.SetSize(nt, nu)
            elmat.Assign(0.0)
            return
        local = np.zeros((nt, nu), dtype=np.complex128)
        for iq in range(self._ir.GetNPoints()):
            ip = self._ir.IntPoint(iq)
            trans.SetIntPoint(ip)
            A = self._A(trans, ip)
            alpha = complex(_eval(self.alpha, trans, ip, (), "alpha"))
            auxiliary_basis = _auxiliary_basis_value(
                self.auxiliary_basis, trans, ip
            )
            test_values = self._mapped_values(
                test_fe, trans, ip, self.test_kind, self.test_component,
                A, self.channel_test, auxiliary_basis,
            )
            trial_values = self._mapped_values(
                trial_fe, trans, ip, self.trial_kind, self.trial_component,
                A, self.channel_trial, auxiliary_basis,
            )
            measure = float(trans.Weight()) * float(ip.weight)
            if self.cylindrical_measure:
                measure *= float(_point(trans, ip)[0])
            local += measure * alpha * np.conjugate(test_values).T @ trial_values
        elmat.SetSize(nt, nu)
        elmat.Assign(0.0)
        value = local.real if self._realimag else local.imag
        elmat.GetDataArray()[:, :] = value


class Toric3DPhysicalMatrixMassIntegrator(mfem.PyBilinearFormIntegrator):
    """Assemble one already post-mapped physical (3\times3) coefficient.

    The TORIC ``t4_operev`` TTMP and mixed-electron expressions are first
    reduced in the local circular basis and then mapped through the geometry
    adapter.  They are not, in general, another ``ctj^H alpha ctj`` branch.
    This integrator is the production insertion point for those mapped
    coefficient blocks.  ``matrix`` is therefore a physical cylindrical
    coefficient ``M[a,b]`` and the selected field channels define which
    auxiliary derivative is used:

    * ``E`` uses the H(curl) physical vector shape;
    * ``G`` uses the scalar shape belonging to ``component``.

    The class deliberately does not infer a Fourier multiplier or a local
    basis from a 3-D mesh.  A driver must provide the post-mapped block and
    place it explicitly in the E/G channel block where TORIC's algebra says
    it belongs.  This keeps the raw TORIC mode algebra auditable and prevents
    a fixed-​(m) approximation from being silently used in a 3-D solve.
    """

    use_complex_coefficient = True

    def __init__(
        self,
        matrix,
        *,
        test_kind: str,
        trial_kind: str,
        test_component: int | None = None,
        trial_component: int | None = None,
        auxiliary_basis: Any = None,
        cylindrical_measure: bool = False,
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
        self.cylindrical_measure = bool(cylindrical_measure)
        self.element_attributes = (
            None
            if element_attributes is None
            else {int(value) for value in element_attributes}
        )
        self._ir = ir
        self._realimag = True

    def set_realimag_mode(self, mode: str) -> None:
        if mode not in ("real", "imag"):
            raise ValueError("mode must be 'real' or 'imag'")
        self._realimag = mode == "real"

    @staticmethod
    def _field_samples(
        fe, trans, ip, kind: str, component: int | None,
        auxiliary_basis: np.ndarray,
    ):
        if kind == "E":
            return _physical_vector_shape(fe, trans, ip).T
        if kind == "G":
            if component not in (0, 1, 2):
                raise ValueError("an auxiliary G block needs component 0, 1, or 2")
            shape, _ = _scalar_shape_and_gradient(fe, trans, ip)
            return auxiliary_basis[:, component][:, None] * shape[None, :]
        raise ValueError("field kind must be 'E' or 'G'")

    def _local_block(self, test_values, trial_values, matrix):
        return np.conjugate(test_values).T @ matrix @ trial_values

    def AssembleElementMatrix(self, el, trans, elmat):
        self.AssembleElementMatrix2(el, el, trans, elmat)

    def AssembleElementMatrix2(self, trial_fe, test_fe, trans, elmat):
        if self._ir is None:
            order = trial_fe.GetOrder() + test_fe.GetOrder() + trans.OrderW() + 2
            self._ir = mfem.IntRules.Get(trial_fe.GetGeomType(), order)
        nt = test_fe.GetDof()
        nu = trial_fe.GetDof()
        if (
            self.element_attributes is not None
            and int(trans.Attribute) not in self.element_attributes
        ):
            elmat.SetSize(nt, nu)
            elmat.Assign(0.0)
            return
        local = np.zeros((nt, nu), dtype=np.complex128)
        for iq in range(self._ir.GetNPoints()):
            ip = self._ir.IntPoint(iq)
            trans.SetIntPoint(ip)
            matrix = _eval(self.matrix, trans, ip, (3, 3), "matrix")
            auxiliary_basis = _auxiliary_basis_value(
                self.auxiliary_basis, trans, ip
            )
            test_values = self._field_samples(
                test_fe, trans, ip, self.test_kind, self.test_component,
                auxiliary_basis,
            )
            trial_values = self._field_samples(
                trial_fe, trans, ip, self.trial_kind, self.trial_component,
                auxiliary_basis,
            )
            measure = float(trans.Weight()) * float(ip.weight)
            if self.cylindrical_measure:
                measure *= float(_point(trans, ip)[0])
            local += measure * self._local_block(test_values, trial_values, matrix)
        elmat.SetSize(nt, nu)
        elmat.Assign(0.0)
        value = local.real if self._realimag else local.imag
        elmat.GetDataArray()[:, :] = value


@dataclass
class Toric3DDerivativeBlocks:
    """Assembled weak-derivative blocks for one H(curl) space."""

    mass_forms: list[Any]
    weak_forms: dict[tuple[int, int], Any]
    mass_matrices: list[Any]
    weak_matrices: dict[tuple[int, int], Any]
    boundary_matrices: dict[tuple[int, int], Any]
    e_fes: Any
    aux_fes: Any


class Toric3DAuxiliaryDerivativeAssembler:
    """Build ``M`` and ``B`` for the six H1 directional-derivative fields.

    ``ir`` is a volume-element rule.  ``boundary_ir`` is an optional
    lower-dimensional face rule; keeping them separate is required for
    non-polynomial PML directions and for high-order mixed assembly.
    """

    def __init__(
        self,
        e_fes,
        aux_fes,
        directions: Sequence[Any],
        *,
        cylindrical_measure: bool = False,
        include_boundary_flux: bool = True,
        realimag: str = "real",
        direction_divergences: Sequence[Any] | None = None,
        direction_factors: Sequence[complex] = (1.0 + 0.0j, 1.0 + 0.0j),
        auxiliary_basis: Any = None,
        auxiliary_basis_gradient: Any = None,
        differentiate_projected_field: bool = False,
        ir=None,
        boundary_ir=None,
    ):
        if len(directions) != 2:
            raise ValueError("directions must contain grad_eta and grad_psi")
        if e_fes.GetMesh().Dimension() != 3:
            raise ValueError("Toric3DAuxiliaryDerivativeAssembler requires a 3-D mesh")
        self.e_fes = e_fes
        self.aux_fes = aux_fes
        self.directions = tuple(directions)
        if len(direction_factors) != 2:
            raise ValueError("direction_factors must contain two values")
        self.direction_factors = tuple(complex(value) for value in direction_factors)
        if direction_divergences is None:
            self.direction_divergences = tuple(
                _default_direction_divergence(direction)
                for direction in self.directions
            )
        else:
            if len(direction_divergences) != 2:
                raise ValueError("direction_divergences must contain two values")
            self.direction_divergences = tuple(direction_divergences)
        self.cylindrical_measure = bool(cylindrical_measure)
        self.auxiliary_basis = auxiliary_basis
        self.auxiliary_basis_gradient = auxiliary_basis_gradient
        self.differentiate_projected_field = bool(
            differentiate_projected_field
        )
        self.include_boundary_flux = bool(include_boundary_flux)
        if realimag not in ("real", "imag"):
            raise ValueError("realimag must be 'real' or 'imag'")
        self.realimag = realimag
        self.ir = ir
        self.boundary_ir = boundary_ir
        self._live = []

    def assemble(self) -> Toric3DDerivativeBlocks:
        mass_forms = []
        weak_forms = {}
        mass_matrices = []
        weak_matrices = {}
        boundary_matrices = {}

        for idir, (direction, divergence, direction_factor) in enumerate(
            zip(
                self.directions,
                self.direction_divergences,
                self.direction_factors,
            )
        ):
            for component in range(3):
                mass = _bilinear_form(self.aux_fes)
                mass_value = 1.0 if self.realimag == "real" else 0.0
                mass.AddDomainIntegrator(
                    mfem.MassIntegrator(mfem.ConstantCoefficient(mass_value))
                )
                mass.Assemble()
                mass.Finalize()
                mass_matrix = _assembled_form_matrix(mass)
                weak = _mixed_bilinear_form(self.e_fes, self.aux_fes)
                integrator = Toric3DWeakDirectionalDerivativeIntegrator(
                    direction,
                    component,
                    sign=-1.0,
                    direction_factor=direction_factor,
                    direction_divergence=divergence,
                    auxiliary_basis=self.auxiliary_basis,
                    auxiliary_basis_gradient=self.auxiliary_basis_gradient,
                    differentiate_projected_field=(
                        self.differentiate_projected_field
                    ),
                    cylindrical_measure=self.cylindrical_measure,
                    ir=self.ir,
                )
                integrator.set_realimag_mode(self.realimag)
                weak.AddDomainIntegrator(integrator)
                weak.Assemble()
                key = (idir, component)
                boundary_matrix = None
                if self.include_boundary_flux:
                    _assemble_boundary_flux_into_form(
                        weak,
                        self.e_fes,
                        self.aux_fes,
                        direction,
                        component,
                        direction_factor=direction_factor,
                        auxiliary_basis=self.auxiliary_basis,
                        cylindrical_measure=self.cylindrical_measure,
                        realimag=self.realimag,
                        boundary_ir=self.boundary_ir,
                    )
                    if not use_parallel:
                        # Keep an independent CSR copy for the power/weak-form
                        # diagnostics.  The actual production matrix comes
                        # from the same MFEM boundary assembly call above.
                        boundary_matrix = _assemble_serial_boundary_flux(
                            self.e_fes,
                            self.aux_fes,
                            direction,
                            component,
                            direction_factor=direction_factor,
                            auxiliary_basis=self.auxiliary_basis,
                            cylindrical_measure=self.cylindrical_measure,
                            realimag=self.realimag,
                            boundary_ir=self.boundary_ir,
                        )
                weak.Finalize()
                weak_matrix = _assembled_form_matrix(weak)
                boundary_matrices[key] = boundary_matrix
                mass_forms.append(mass)
                mass_matrices.append(mass_matrix)
                weak_forms[key] = weak
                weak_matrices[key] = weak_matrix
                self._live.extend([mass, weak, integrator])

        return Toric3DDerivativeBlocks(
            mass_forms=mass_forms,
            weak_forms=weak_forms,
            mass_matrices=mass_matrices,
            weak_matrices=weak_matrices,
            boundary_matrices=boundary_matrices,
            e_fes=self.e_fes,
            aux_fes=self.aux_fes,
        )


class Toric3DFLRMixedAssembler:
    """Assemble a sparse auxiliary-variable TORIC FLR block system.

    The optional ``boundary_ir`` follows the same volume/face distinction as
    :class:`Toric3DAuxiliaryDerivativeAssembler`.
    """

    def __init__(
        self,
        e_fes,
        aux_fes,
        *,
        ctj_plus,
        ctj_minus,
        Q,
        grad_eta,
        grad_psi,
        rho,
        lambda_i,
        div_grad_eta=None,
        div_grad_psi=None,
        celdbw=0.0j,
        eta_multiplier=0.0j,
        eta_derivative_factor=-1.0j,
        ttmp_blocks: dict[tuple[int, int], Any] | None = None,
        mixed_electron_blocks: dict[tuple[int, int], Any] | None = None,
        auxiliary_basis: Any = None,
        auxiliary_basis_gradient: Any = None,
        differentiate_projected_field: bool = False,
        cylindrical_measure: bool = False,
        include_boundary_flux: bool | None = None,
        ir=None,
        boundary_ir=None,
    ):
        self.e_fes = e_fes
        self.aux_fes = aux_fes
        self.ctj_plus = ctj_plus
        self.ctj_minus = ctj_minus
        self.Q = Q
        self.grad_eta = grad_eta
        self.grad_psi = grad_psi
        self.div_grad_eta = (
            _default_direction_divergence(grad_eta)
            if div_grad_eta is None else div_grad_eta
        )
        self.div_grad_psi = (
            _default_direction_divergence(grad_psi)
            if div_grad_psi is None else div_grad_psi
        )
        self.rho = rho
        self.lambda_i = lambda_i
        self.celdbw = celdbw
        self.eta_multiplier = eta_multiplier
        self.eta_derivative_factor = complex(eta_derivative_factor)
        self.ttmp_blocks = self._validate_extra_blocks(ttmp_blocks, "ttmp_blocks")
        self.mixed_electron_blocks = self._validate_extra_blocks(
            mixed_electron_blocks, "mixed_electron_blocks"
        )
        self.auxiliary_basis = auxiliary_basis
        self.auxiliary_basis_gradient = auxiliary_basis_gradient
        self.differentiate_projected_field = bool(
            differentiate_projected_field
        )
        self.cylindrical_measure = bool(cylindrical_measure)
        self.include_boundary_flux = (
            (not use_parallel)
            if include_boundary_flux is None
            else bool(include_boundary_flux)
        )
        self.ir = ir
        self.boundary_ir = boundary_ir
        self._live = []

    @staticmethod
    def _validate_extra_blocks(blocks, name):
        if blocks is None:
            return {}
        if not hasattr(blocks, "items"):
            raise TypeError(f"{name} must be a mapping keyed by (test_block, trial_block)")
        out = {}
        for key, value in blocks.items():
            if not isinstance(key, tuple) or len(key) != 2:
                raise ValueError(f"{name} keys must be (test_block, trial_block)")
            i, j = (int(key[0]), int(key[1]))
            if not (0 <= i < 7 and 0 <= j < 7):
                raise ValueError(f"{name} block indices must be in [0, 6]")
            if not callable(value) and not hasattr(value, "Eval"):
                matrix = np.asarray(value, dtype=np.complex128)
                if matrix.shape != (3, 3):
                    raise ValueError(f"{name}[{key}] must have shape (3,3)")
                if not np.isfinite(matrix).all():
                    raise ValueError(f"{name}[{key}] contains non-finite values")
            out[(i, j)] = value
        return out

    @staticmethod
    def _alpha(value, celdbw):
        if callable(value) or callable(celdbw):
            return lambda point: 0.5 * (
                (value(point) if callable(value) else value)
                + (celdbw(point) if callable(celdbw) else celdbw)
            )
        return 0.5 * (value + celdbw)

    def _field_blocks(self):
        # block 0 is the H(curl) E field; blocks 1..6 are
        # (eta,x/y/z, psi,x/y/z) scalar H1 auxiliary fields.
        spaces = [self.e_fes] + [self.aux_fes] * 6
        descriptors = [("E", None, 0)]
        descriptors.extend(("G", component, idir + 1)
                           for idir in range(2) for component in range(3))
        return spaces, descriptors

    def _make_energy_block(self, test_index, trial_index, descriptors, spaces, mode):
        test_kind, test_component, test_channel = descriptors[test_index]
        trial_kind, trial_component, trial_channel = descriptors[trial_index]
        test_space = spaces[test_index]
        trial_space = spaces[trial_index]
        if test_index == trial_index:
            form = _bilinear_form(test_space)
        else:
            form = _mixed_bilinear_form(trial_space, test_space)

        alpha_plus = self._alpha(self.lambda_i, self.celdbw)
        alpha_minus = self._alpha(self.rho, self.celdbw)
        for ctj, alpha in (
            (self.ctj_plus, alpha_plus),
            (self.ctj_minus, alpha_minus),
        ):
            itg = Toric3DFieldMassIntegrator(
                ctj,
                self.Q,
                alpha,
                test_kind=test_kind,
                trial_kind=trial_kind,
                test_component=test_component,
                trial_component=trial_component,
                channel_test=test_channel,
                channel_trial=trial_channel,
                eta_multiplier=self.eta_multiplier,
                auxiliary_basis=self.auxiliary_basis,
                cylindrical_measure=self.cylindrical_measure,
                ir=self.ir,
            )
            itg.set_realimag_mode(mode)
            form.AddDomainIntegrator(itg)
            self._live.append(itg)
        for blocks in (self.ttmp_blocks, self.mixed_electron_blocks):
            matrix = blocks.get((test_index, trial_index))
            if matrix is None:
                continue
            itg = Toric3DPhysicalMatrixMassIntegrator(
                matrix,
                test_kind=test_kind,
                trial_kind=trial_kind,
                test_component=test_component,
                trial_component=trial_component,
                auxiliary_basis=self.auxiliary_basis,
                cylindrical_measure=self.cylindrical_measure,
                ir=self.ir,
            )
            itg.set_realimag_mode(mode)
            form.AddDomainIntegrator(itg)
            self._live.append(itg)
        form.Assemble()
        # ParallelAssemble requires the local sparse matrix to be finalized
        # for both diagonal and mixed forms.  Serial MFEM accepts the same
        # explicit finalize call, so keeping the paths identical avoids a
        # backend-dependent latent failure.
        form.Finalize()
        self._live.append(form)
        return form, _assembled_form_matrix(form)

    def assemble(self, mode: str = "real", base_matrix=None) -> dict[str, Any]:
        if mode not in ("real", "imag"):
            raise ValueError("mode must be 'real' or 'imag'")
        if base_matrix is not None:
            expected = _space_size(self.e_fes)
            if int(base_matrix.Height()) != expected or int(base_matrix.Width()) != expected:
                raise ValueError(
                    "base_matrix must have the E-space algebraic size "
                    f"{expected}x{expected}"
                )
        spaces, descriptors = self._field_blocks()
        energy_forms = {}
        energy_matrices = {}
        for i in range(len(spaces)):
            for j in range(len(spaces)):
                form, matrix = self._make_energy_block(i, j, descriptors, spaces, mode)
                energy_forms[(i, j)] = form
                energy_matrices[(i, j)] = matrix

        derivative = Toric3DAuxiliaryDerivativeAssembler(
            self.e_fes,
            self.aux_fes,
            (self.grad_eta, self.grad_psi),
            direction_divergences=(self.div_grad_eta, self.div_grad_psi),
            direction_factors=(self.eta_derivative_factor, 1.0 + 0.0j),
            auxiliary_basis=self.auxiliary_basis,
            auxiliary_basis_gradient=self.auxiliary_basis_gradient,
            differentiate_projected_field=(
                self.differentiate_projected_field
            ),
            cylindrical_measure=self.cylindrical_measure,
            include_boundary_flux=self.include_boundary_flux,
            realimag=mode,
            ir=self.ir,
            boundary_ir=self.boundary_ir,
        ).assemble()
        self._live.extend(derivative.mass_forms + list(derivative.weak_forms.values()))

        nfield = len(spaces)
        nblocks = nfield + 6
        offsets = [0]
        for space in spaces:
            offsets.append(offsets[-1] + _space_size(space))
        for _ in range(6):
            offsets.append(offsets[-1] + _space_size(self.aux_fes))
        block = mfem.BlockOperator(mfem.intArray(offsets))
        for (i, j), matrix in energy_matrices.items():
            if i == 0 and j == 0 and base_matrix is not None:
                # SumOperator preserves the already assembled Petra-M
                # Maxwell/local-hot E-E block and the new FLR E-E block
                # without copying into a backend-specific sparse format.
                combined = mfem.SumOperator(
                    base_matrix, 1.0, matrix, 1.0, False, False
                )
                self._live.append(combined)
                block.SetBlock(i, j, combined)
            else:
                block.SetBlock(i, j, matrix)

        # The auxiliary derivative constraints are M G - B E = 0.  Lambda
        # rows/columns follow the six G blocks in the same eta/psi ordering.
        for idir in range(2):
            for component in range(3):
                g = 1 + idir * 3 + component
                lam = nfield + idir * 3 + component
                mass = derivative.mass_matrices[idir * 3 + component]
                weak = derivative.weak_matrices[(idir, component)]
                block.SetBlock(g, lam, mass)
                block.SetBlock(lam, g, mass)
                block.SetBlock(lam, 0, weak, -1.0)
                # Keep the transpose alive for as long as the BlockOperator
                # is alive.  Some MFEM Python bindings return a non-owning
                # sparse view here; dropping the temporary can otherwise
                # invalidate the E-lambda block after this method returns.
                weak_transpose = (
                    weak.Transpose()
                    if use_parallel
                    else mfem.Transpose(weak)
                )
                self._live.append(weak_transpose)
                # The lower constraint block is -B.  Its complex adjoint
                # counterpart is -B^H, so the imaginary assembly pass has
                # the opposite sign from the real pass.
                adjoint_sign = 1.0 if mode == "real" else -1.0
                block.SetBlock(0, lam, weak_transpose, -adjoint_sign)

        return {
            "operator": block,
            "energy_forms": energy_forms,
            "energy_matrices": energy_matrices,
            "derivative": derivative,
            "spaces": spaces,
            "descriptors": descriptors,
            "block_names": (
                ["E"]
                + [f"G_eta_{component}" for component in "xyz"]
                + [f"G_psi_{component}" for component in "xyz"]
                + [f"lambda_eta_{component}" for component in "xyz"]
                + [f"lambda_psi_{component}" for component in "xyz"]
            ),
            "offsets": offsets,
            "mode": mode,
            "ttmp_blocks": self.ttmp_blocks,
            "mixed_electron_blocks": self.mixed_electron_blocks,
            "base_matrix": base_matrix,
            "live": self._live,
        }


def make_toric_flr_block_vector(system, e_rhs=None, aux_rhs=None):
    """Create the 13-block RHS for a returned mixed FLR system.

    ``e_rhs`` is the ordinary Petra-M E-space RHS (so an impressed antenna
    current is placed in block 0).  ``aux_rhs`` may be a length-12 sequence
    in the order ``G_eta, G_psi, lambda_eta, lambda_psi`` or a mapping keyed
    by the names in ``system['block_names']``.  Missing auxiliary entries are
    zero.  The function uses true-DOF offsets, so the same contract works for
    serial MFEM and ``ParFiniteElementSpace`` systems.
    """

    offsets = list(system["offsets"])
    block = mfem.BlockVector(mfem.intArray(offsets))
    block.Assign(0.0)

    if e_rhs is not None:
        expected = offsets[1] - offsets[0]
        if int(e_rhs.Size()) != expected:
            raise ValueError(
                f"E RHS has size {e_rhs.Size()}, expected {expected}"
            )
        block.GetBlock(0).Assign(e_rhs)

    if aux_rhs is not None:
        names = list(system.get("block_names", []))
        if isinstance(aux_rhs, dict):
            values = [aux_rhs.get(name) for name in names[1:]]
        else:
            values = list(aux_rhs)
            if len(values) != len(offsets) - 2:
                raise ValueError(
                    "aux_rhs must contain one entry for each of the 12 "
                    "auxiliary blocks"
                )
        for block_index, value in enumerate(values, start=1):
            if value is None:
                continue
            expected = offsets[block_index + 1] - offsets[block_index]
            if int(value.Size()) != expected:
                raise ValueError(
                    f"aux RHS block {block_index} has size {value.Size()}, "
                    f"expected {expected}"
                )
            block.GetBlock(block_index).Assign(value)

    block.SyncFromBlocks()
    return block


def split_toric_flr_block_vector(block):
    """Return views of a mixed solution/RHS in the canonical block order."""

    block.SyncToBlocks()
    return [block.GetBlock(i) for i in range(block.NumBlocks())]


__all__ = [
    "cylindrical_auxiliary_basis",
    "cylindrical_auxiliary_basis_gradient",
    "Toric3DWeakDirectionalDerivativeIntegrator",
    "Toric3DWeakDirectionalDerivativeTransposeIntegrator",
    "Toric3DBoundaryFluxElementIntegrator",
    "Toric3DBoundaryFluxElementTransposeIntegrator",
    "Toric3DBoundaryDirectionalDerivativeIntegrator",
    "Toric3DFieldMassIntegrator",
    "Toric3DPhysicalMatrixMassIntegrator",
    "Toric3DDerivativeBlocks",
    "Toric3DAuxiliaryDerivativeAssembler",
    "Toric3DFLRMixedAssembler",
    "make_toric_flr_block_vector",
    "split_toric_flr_block_vector",
]
