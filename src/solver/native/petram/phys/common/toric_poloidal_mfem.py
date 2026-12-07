"""MFEM sampling bridge for the TORIC poloidal spectral operator.

The spectral material kernel acts on uniformly sampled poloidal rings. This
module builds the linear map from a serial MFEM H(curl) true-dof vector to
the local TORIC components at those samples,

    E_local(theta_l) = B_l E_FE.

The weak scatter is the exact conjugate transpose of the same matrix.  The
serial samplers materialize their true-dof sampling matrices.  The parallel
sampler keeps element-local sampling matrices, uses the MFEM prolongation and
its transpose, assigns every ring point to one MPI rank, and all-reduces the
sampled ring values.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np


def _mfem_serial():
    try:
        import mfem.ser as mfem
    except ImportError as exc:  # pragma: no cover - depends on runtime
        raise RuntimeError(
            "ToricNedelecRingSampler requires the serial PyMFEM runtime"
        ) from exc
    return mfem


def _mfem_parallel():
    try:
        import mfem.par as mfem
        from mpi4py import MPI
    except ImportError as exc:  # pragma: no cover - depends on runtime
        raise RuntimeError(
            "ToricParallelRadialStateRingSampler requires PyMFEM MPI"
        ) from exc
    return mfem, MPI


def _point_array(value: Any) -> np.ndarray:
    if hasattr(value, "GetDataArray"):
        value = value.GetDataArray()
    return np.asarray(value, dtype=float).reshape(-1).copy()


def _physical_vector_shape(mfem, fe, transformation, ip) -> np.ndarray:
    transformation.SetIntPoint(ip)
    shape = mfem.DenseMatrix(fe.GetDof(), transformation.GetSpaceDim())
    if hasattr(fe, "CalcPhysVShape"):
        fe.CalcPhysVShape(transformation, shape)
    else:  # pragma: no cover - compatibility with older PyMFEM
        fe.CalcVShape(transformation, shape)
    return np.asarray(shape.GetDataArray(), dtype=float).reshape(
        fe.GetDof(), transformation.GetSpaceDim()
    ).copy()


def _scalar_shape(mfem, fe, transformation, ip) -> np.ndarray:
    transformation.SetIntPoint(ip)
    shape = mfem.Vector(fe.GetDof())
    fe.CalcShape(ip, shape)
    return np.asarray(shape.GetDataArray(), dtype=float).copy()


def _decode_signed_vdofs(vdofs: Any) -> tuple[np.ndarray, np.ndarray]:
    encoded = np.asarray(list(vdofs), dtype=np.int64)
    indices = np.where(encoded < 0, -1 - encoded, encoded)
    signs = np.where(encoded < 0, -1.0, 1.0)
    return indices.astype(np.int64), signs.astype(float)


def _inverse_primal_matrix(mfem, transformation: Any, size: int) -> np.ndarray:
    """Return the element-local map used after signed global gathering."""

    result = np.eye(size, dtype=float)
    if transformation is None or transformation.IsIdentity():
        return result
    for column in range(size):
        vector = mfem.Vector(size)
        vector.GetDataArray()[:] = result[:, column]
        transformation.InvTransformPrimal(vector)
        result[:, column] = np.asarray(vector.GetDataArray(), dtype=float)
    return result


def _basis_values(
    local_basis: np.ndarray | Callable[[np.ndarray], np.ndarray],
    points: np.ndarray,
) -> np.ndarray:
    if callable(local_basis):
        values = np.stack(
            [np.asarray(local_basis(point), dtype=float) for point in points]
        )
    else:
        values = np.asarray(local_basis, dtype=float)
        if values.shape == (3, 3):
            values = np.repeat(values[None, :, :], points.shape[0], axis=0)
    expected = (points.shape[0], 3, 3)
    if values.shape != expected:
        raise ValueError(f"local_basis must have shape {expected}")
    if not np.isfinite(values).all():
        raise ValueError("local_basis must be finite")
    gram_error = np.max(
        np.abs(np.einsum("tki,tkj->tij", values, values) - np.eye(3))
    )
    if gram_error > 2.0e-10:
        raise ValueError(
            f"local_basis columns must be orthonormal; max error={gram_error}"
        )
    return values


def _serial_point_locations(mfem, mesh, points, point_locations):
    if point_locations is None:
        found, element_ids, integration_points = mesh.FindPoints(
            points.tolist(), warn=False
        )
        if int(found) != points.shape[0] or any(
            int(value) < 0 for value in element_ids
        ):
            missing = [
                index
                for index, value in enumerate(element_ids)
                if int(value) < 0
            ]
            raise ValueError(
                f"{points.shape[0] - int(found)} ring points are outside "
                f"the MFEM mesh; missing indices={missing[:12]}"
            )
        return np.asarray(element_ids, dtype=np.int64), integration_points, (
            "mfem_findpoints"
        )

    if len(point_locations) != 2:
        raise ValueError(
            "point_locations must be (element_ids, reference_coordinates)"
        )
    element_ids = np.asarray(point_locations[0], dtype=np.int64)
    coordinates = np.asarray(point_locations[1], dtype=float)
    if element_ids.shape != (points.shape[0],):
        raise ValueError("point location element_ids have the wrong shape")
    if coordinates.shape != (points.shape[0], 3):
        raise ValueError(
            "point location reference_coordinates must have shape (npoint,3)"
        )
    if not np.isfinite(coordinates).all():
        raise ValueError("point location reference coordinates must be finite")
    if np.any(element_ids < 0) or np.any(element_ids >= int(mesh.GetNE())):
        raise ValueError("point location element id lies outside the mesh")
    if np.any(coordinates < -2.0e-12) or np.any(
        coordinates > 1.0 + 2.0e-12
    ):
        raise ValueError("point location lies outside the reference hexahedron")

    integration_points = []
    for coordinate in coordinates:
        ip = mfem.IntegrationPoint()
        ip.x = float(coordinate[0])
        ip.y = float(coordinate[1])
        ip.z = float(coordinate[2])
        integration_points.append(ip)
    return element_ids, integration_points, "provided_reference_locations"


def toroidal_gauss_quadrature(
    phi_edges: np.ndarray, order: int = 3
) -> tuple[np.ndarray, np.ndarray]:
    """Return Gauss points and ``dphi`` weights for toroidal mesh slabs.

    ``phi_edges`` are the physical toroidal angles of consecutive mesh
    planes.  Keeping the quadrature split by slab makes the matrix-free
    material integration follow the same partition as the 3-D mesh.
    """

    edges = np.asarray(phi_edges, dtype=float)
    if edges.ndim != 1 or edges.size < 2:
        raise ValueError("phi_edges must be a one-dimensional array of length >= 2")
    if not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0.0):
        raise ValueError("phi_edges must be finite and strictly increasing")
    if int(order) != order or not 1 <= int(order) <= 8:
        raise ValueError("order must be an integer between 1 and 8")
    nodes, weights = np.polynomial.legendre.leggauss(int(order))
    centers = 0.5 * (edges[:-1] + edges[1:])
    half_widths = 0.5 * np.diff(edges)
    points = centers[:, None] + half_widths[:, None] * nodes[None, :]
    mapped_weights = half_widths[:, None] * weights[None, :]
    return points.reshape(-1), mapped_weights.reshape(-1)


def rotate_toroidal_geometry(
    points: np.ndarray,
    local_basis: np.ndarray,
    phi: float,
    *,
    reference_phi: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate a sampled ring and its local basis to a toroidal plane.

    The basis convention is ``E_local = Q.T @ E_cartesian``: columns of
    ``Q`` are the local ``(psi, eta, parallel)`` unit vectors.  Points and
    basis vectors therefore receive the same active Cartesian rotation.
    """

    points = np.asarray(points, dtype=float)
    bases = np.asarray(local_basis, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (npoint,3)")
    if bases.shape != (points.shape[0], 3, 3):
        raise ValueError("local_basis must have shape (npoint,3,3)")
    if not np.isfinite(points).all() or not np.isfinite(bases).all():
        raise ValueError("points and local_basis must be finite")
    angle = float(phi) - float(reference_phi)
    cosine = np.cos(angle)
    sine = np.sin(angle)
    rotation = np.asarray(
        [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]]
    )
    return points @ rotation.T, np.einsum("ij,tjk->tik", rotation, bases)


class ToricNedelecRingSampler:
    """Build the sampled local-field matrix for one poloidal ring.

    ``points`` are physical Cartesian coordinates ordered on the same theta
    grid as the spectral dielectric. Columns of ``local_basis[l]`` are the
    local ``(psi, eta, parallel)`` unit vectors in Cartesian coordinates.
    The finite-element space must be serial and conforming, so its VSize and
    TrueVSize agree. Signed Nedelec vdofs and nontrivial element-local
    ``DofTransformation`` objects are both included in the map.
    """

    def __init__(
        self,
        e_fes: Any,
        points: np.ndarray,
        local_basis: np.ndarray | Callable[[np.ndarray], np.ndarray],
        point_locations: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        mfem = _mfem_serial()
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("points must have shape (ntheta,3)")
        if not np.isfinite(points).all():
            raise ValueError("points must be finite")
        if int(e_fes.GetVSize()) != int(e_fes.GetTrueVSize()):
            raise NotImplementedError(
                "the reference ring sampler requires VSize == TrueVSize; "
                "parallel ownership needs the distributed bridge"
            )
        prolongation = e_fes.GetProlongationMatrix()
        if prolongation is not None:
            raise NotImplementedError(
                "nonconforming serial prolongation is not supported by the "
                "reference ring sampler"
            )

        mesh = e_fes.GetMesh()
        element_ids, integration_points, location_source = (
            _serial_point_locations(
                mfem, mesh, points, point_locations
            )
        )

        bases = _basis_values(local_basis, points)
        samples = np.zeros(
            (points.shape[0], 3, int(e_fes.GetTrueVSize())),
            dtype=np.complex128,
        )
        mapped_points = np.zeros_like(points)
        for sample_index, element_id in enumerate(element_ids):
            element_id = int(element_id)
            ip = integration_points[sample_index]
            fe = e_fes.GetFE(element_id)
            transformation = mesh.GetElementTransformation(element_id)
            physical_shape = _physical_vector_shape(
                mfem, fe, transformation, ip
            )
            mapped_points[sample_index] = _point_array(
                transformation.Transform(ip)
            )
            local_map = bases[sample_index].T @ physical_shape.T
            dof_transformation = e_fes.GetElementDofTransformation(element_id)
            local_map = local_map @ _inverse_primal_matrix(
                mfem, dof_transformation, fe.GetDof()
            )
            indices, signs = _decode_signed_vdofs(
                e_fes.GetElementVDofs(element_id)
            )
            if indices.size != fe.GetDof():
                raise RuntimeError(
                    "element vdof count does not match the Nedelec element"
                )
            for local_index, (global_index, sign) in enumerate(
                zip(indices, signs)
            ):
                samples[sample_index, :, global_index] += (
                    sign * local_map[:, local_index]
                )

        point_error = float(
            np.max(np.linalg.norm(mapped_points - points, axis=1))
        )
        if point_error > 2.0e-10:
            raise RuntimeError(
                "MFEM reference coordinates do not map back to ring points; "
                f"max error={point_error}"
            )
        self.points = points
        self.local_basis = bases
        self.element_ids = np.asarray(element_ids, dtype=np.int64)
        self.samples = samples
        self.maximum_point_mapping_error = point_error
        self.point_location_source = location_source

    @property
    def ntheta(self) -> int:
        return int(self.samples.shape[0])

    @property
    def ndof(self) -> int:
        return int(self.samples.shape[2])

    def sample(self, true_dofs: np.ndarray) -> np.ndarray:
        true_dofs = np.asarray(true_dofs, dtype=np.complex128)
        if true_dofs.shape != (self.ndof,):
            raise ValueError(f"true_dofs must have shape {(self.ndof,)}")
        return np.einsum("tcd,d->tc", self.samples, true_dofs)

    def adjoint(
        self, local_values: np.ndarray, weights: np.ndarray | float = 1.0
    ) -> np.ndarray:
        local_values = np.asarray(local_values, dtype=np.complex128)
        if local_values.shape != (self.ntheta, 3):
            raise ValueError(
                f"local_values must have shape {(self.ntheta, 3)}"
            )
        weight_array = np.asarray(weights, dtype=np.complex128)
        if weight_array.ndim == 0:
            weight_array = np.full(self.ntheta, weight_array)
        if weight_array.shape != (self.ntheta,):
            raise ValueError(f"weights must have shape {(self.ntheta,)}")
        return np.einsum(
            "tcd,tc,t->d",
            np.conjugate(self.samples),
            local_values,
            weight_array,
        )


class ToricScalarRingSampler:
    """Build the sampled scalar H1 map on the same physical ring."""

    def __init__(
        self,
        scalar_fes: Any,
        points: np.ndarray,
        point_locations: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        mfem = _mfem_serial()
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("points must have shape (ntheta,3)")
        if not np.isfinite(points).all():
            raise ValueError("points must be finite")
        if hasattr(scalar_fes, "GetVDim") and int(scalar_fes.GetVDim()) != 1:
            raise ValueError("scalar_fes must have vector dimension one")
        if int(scalar_fes.GetVSize()) != int(scalar_fes.GetTrueVSize()):
            raise NotImplementedError(
                "the reference scalar sampler requires VSize == TrueVSize"
            )
        if scalar_fes.GetProlongationMatrix() is not None:
            raise NotImplementedError(
                "nonconforming serial prolongation is not supported"
            )

        mesh = scalar_fes.GetMesh()
        element_ids, integration_points, location_source = (
            _serial_point_locations(
                mfem, mesh, points, point_locations
            )
        )

        samples = np.zeros(
            (points.shape[0], int(scalar_fes.GetTrueVSize())),
            dtype=np.complex128,
        )
        mapped_points = np.zeros_like(points)
        for sample_index, element_id in enumerate(element_ids):
            element_id = int(element_id)
            ip = integration_points[sample_index]
            fe = scalar_fes.GetFE(element_id)
            transformation = mesh.GetElementTransformation(element_id)
            shape = _scalar_shape(mfem, fe, transformation, ip)
            mapped_points[sample_index] = _point_array(
                transformation.Transform(ip)
            )
            local_map = shape @ _inverse_primal_matrix(
                mfem,
                scalar_fes.GetElementDofTransformation(element_id),
                fe.GetDof(),
            )
            indices, signs = _decode_signed_vdofs(
                scalar_fes.GetElementVDofs(element_id)
            )
            if indices.size != fe.GetDof():
                raise RuntimeError("element vdof count does not match scalar element")
            for local_index, (global_index, sign) in enumerate(zip(indices, signs)):
                samples[sample_index, global_index] += sign * local_map[local_index]

        point_error = float(np.max(np.linalg.norm(mapped_points - points, axis=1)))
        if point_error > 2.0e-10:
            raise RuntimeError(
                "MFEM scalar reference coordinates do not map to ring points; "
                f"max error={point_error}"
            )
        self.points = points
        self.element_ids = np.asarray(element_ids, dtype=np.int64)
        self.samples = samples
        self.maximum_point_mapping_error = point_error
        self.point_location_source = location_source

    @property
    def ntheta(self) -> int:
        return int(self.samples.shape[0])

    @property
    def ndof(self) -> int:
        return int(self.samples.shape[1])

    def sample(self, true_dofs: np.ndarray) -> np.ndarray:
        true_dofs = np.asarray(true_dofs, dtype=np.complex128)
        if true_dofs.shape != (self.ndof,):
            raise ValueError(f"true_dofs must have shape {(self.ndof,)}")
        return self.samples @ true_dofs

    def adjoint(
        self, values: np.ndarray, weights: np.ndarray | float = 1.0
    ) -> np.ndarray:
        values = np.asarray(values, dtype=np.complex128)
        if values.shape != (self.ntheta,):
            raise ValueError(f"values must have shape {(self.ntheta,)}")
        weight_array = np.asarray(weights, dtype=np.complex128)
        if weight_array.ndim == 0:
            weight_array = np.full(self.ntheta, weight_array)
        if weight_array.shape != (self.ntheta,):
            raise ValueError(f"weights must have shape {(self.ntheta,)}")
        return np.einsum(
            "td,t,t->d", np.conjugate(self.samples), values, weight_array
        )


class ToricRadialStateRingSampler:
    """Sample the exact six-channel ``(E,dE/dpsi)`` TORIC radial state.

    The algebraic vector consists of the H(curl) E true dofs followed by
    three independent copies of the scalar ``G_psi`` true dofs.  Channels are
    interleaved by local vector component to match TORIC's radial state.
    """

    def __init__(
        self,
        e_fes: Any,
        g_psi_fes: Any,
        points: np.ndarray,
        local_basis: np.ndarray | Callable[[np.ndarray], np.ndarray],
        point_locations: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        self.electric = ToricNedelecRingSampler(
            e_fes,
            points,
            local_basis,
            point_locations=point_locations,
        )
        self.radial = ToricScalarRingSampler(
            g_psi_fes,
            points,
            point_locations=point_locations,
        )
        if self.electric.ntheta != self.radial.ntheta:
            raise RuntimeError("electric and radial samplers use different rings")
        offsets = np.asarray(
            [
                0,
                self.electric.ndof,
                self.electric.ndof + self.radial.ndof,
                self.electric.ndof + 2 * self.radial.ndof,
                self.electric.ndof + 3 * self.radial.ndof,
            ],
            dtype=np.int64,
        )
        samples = np.zeros(
            (self.electric.ntheta, 6, int(offsets[-1])), dtype=np.complex128
        )
        for component in range(3):
            samples[:, 2 * component, :self.electric.ndof] = (
                self.electric.samples[:, component, :]
            )
            start = int(offsets[1 + component])
            stop = int(offsets[2 + component])
            samples[:, 2 * component + 1, start:stop] = self.radial.samples
        self.points = self.electric.points
        self.local_basis = self.electric.local_basis
        self.samples = samples
        self.block_offsets = offsets
        self.maximum_point_mapping_error = max(
            self.electric.maximum_point_mapping_error,
            self.radial.maximum_point_mapping_error,
        )
        self.point_location_source = self.electric.point_location_source
        if self.radial.point_location_source != self.point_location_source:
            raise RuntimeError("electric and scalar samplers locate points differently")

    @property
    def ntheta(self) -> int:
        return int(self.samples.shape[0])

    @property
    def ndof(self) -> int:
        return int(self.samples.shape[2])

    def sample(self, block_true_dofs: np.ndarray) -> np.ndarray:
        block_true_dofs = np.asarray(block_true_dofs, dtype=np.complex128)
        if block_true_dofs.shape != (self.ndof,):
            raise ValueError(f"block_true_dofs must have shape {(self.ndof,)}")
        return np.einsum("tcd,d->tc", self.samples, block_true_dofs)

    def adjoint(
        self, values: np.ndarray, weights: np.ndarray | float = 1.0
    ) -> np.ndarray:
        values = np.asarray(values, dtype=np.complex128)
        if values.shape != (self.ntheta, 6):
            raise ValueError(f"values must have shape {(self.ntheta, 6)}")
        weight_array = np.asarray(weights, dtype=np.complex128)
        if weight_array.ndim == 0:
            weight_array = np.full(self.ntheta, weight_array)
        if weight_array.shape != (self.ntheta,):
            raise ValueError(f"weights must have shape {(self.ntheta,)}")
        return np.einsum(
            "tcd,tc,t->d", np.conjugate(self.samples), values, weight_array
        )


def _serial_point_locations_2d(mfem, mesh, points, point_locations):
    """Locate physical ``(R,Z)`` points in a serial two-dimensional mesh."""

    if point_locations is None:
        found, element_ids, integration_points = mesh.FindPoints(
            points.tolist(), warn=False
        )
        if int(found) != points.shape[0] or any(
            int(value) < 0 for value in element_ids
        ):
            missing = [
                index
                for index, value in enumerate(element_ids)
                if int(value) < 0
            ]
            raise ValueError(
                f"{points.shape[0] - int(found)} ring points are outside "
                f"the two-dimensional MFEM mesh; missing indices={missing[:12]}"
            )
        return np.asarray(element_ids, dtype=np.int64), integration_points, (
            "mfem_findpoints"
        )

    if len(point_locations) != 2:
        raise ValueError(
            "point_locations must be (element_ids, reference_coordinates)"
        )
    element_ids = np.asarray(point_locations[0], dtype=np.int64)
    coordinates = np.asarray(point_locations[1], dtype=float)
    if element_ids.shape != (points.shape[0],):
        raise ValueError("point location element_ids have the wrong shape")
    if coordinates.shape != (points.shape[0], 2):
        raise ValueError(
            "two-dimensional point location reference_coordinates must have "
            "shape (npoint,2)"
        )
    if not np.isfinite(coordinates).all():
        raise ValueError("point location reference coordinates must be finite")
    if np.any(element_ids < 0) or np.any(element_ids >= int(mesh.GetNE())):
        raise ValueError("point location element id lies outside the mesh")
    if np.any(coordinates < -2.0e-12) or np.any(
        coordinates > 1.0 + 2.0e-12
    ):
        raise ValueError("point location lies outside the reference element")

    integration_points = []
    for coordinate in coordinates:
        ip = mfem.IntegrationPoint()
        ip.x = float(coordinate[0])
        ip.y = float(coordinate[1])
        integration_points.append(ip)
    return element_ids, integration_points, "provided_reference_locations"


class Toric2DaRadialStateRingSampler:
    """Sample the TORIC six-channel radial state from an EM2Da field.

    Petra-M's axisymmetric Fourier formulation stores the electric field in
    two finite-element spaces,

    ``Et = (E_R,E_Z)`` in a two-dimensional Nedelec space and
    ``rEf = R E_phi`` in a scalar H1 space.  TORIC instead uses the local
    ``(psi,eta,parallel)`` components and their radial derivatives.  This
    sampler is the exact linear map

    ``[Et,rEf,G_psi_x,G_psi_y,G_psi_z] ->``
    ``[E_x,G_x,E_y,G_y,E_z,G_z](theta)``.

    Columns of ``local_basis`` are the local ``(psi,eta,parallel)`` unit
    vectors expressed in cylindrical ``(R,phi,Z)`` components.  The
    ``1/R`` conversion of ``rEf`` is included in both the forward map and
    its Hermitian adjoint.  The three ``G_psi`` fields already represent
    local components and therefore require no additional basis rotation.
    """

    def __init__(
        self,
        et_fes: Any,
        ref_fes: Any,
        g_psi_fes: Any,
        points: np.ndarray,
        local_basis: np.ndarray | Callable[[np.ndarray], np.ndarray],
        point_locations: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        mfem = _mfem_serial()
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("points must have shape (ntheta,2) in (R,Z) order")
        if not np.isfinite(points).all():
            raise ValueError("points must be finite")
        if np.any(points[:, 0] <= 0.0):
            raise ValueError("all 2.5-D sample radii must be strictly positive")
        if int(et_fes.GetMesh().Dimension()) != 2:
            raise ValueError("Et must use a two-dimensional mesh")
        mesh = et_fes.GetMesh()
        for name, fes in (("rEf", ref_fes), ("G_psi", g_psi_fes)):
            other_mesh = fes.GetMesh()
            if (
                int(other_mesh.Dimension()) != 2
                or int(other_mesh.GetNE()) != int(mesh.GetNE())
            ):
                raise ValueError(
                    f"{name} uses a mesh incompatible with the Et mesh"
                )
        if hasattr(ref_fes, "GetVDim") and int(ref_fes.GetVDim()) != 1:
            raise ValueError("rEf must use a scalar finite-element space")
        if hasattr(g_psi_fes, "GetVDim") and int(g_psi_fes.GetVDim()) != 1:
            raise ValueError("G_psi must use a scalar finite-element space")
        for name, fes in (("Et", et_fes), ("rEf", ref_fes), ("G_psi", g_psi_fes)):
            if int(fes.GetVSize()) != int(fes.GetTrueVSize()):
                raise NotImplementedError(
                    f"the serial {name} sampler requires VSize == TrueVSize"
                )
            if fes.GetProlongationMatrix() is not None:
                raise NotImplementedError(
                    f"nonconforming serial prolongation is not supported for {name}"
                )

        element_ids, integration_points, location_source = (
            _serial_point_locations_2d(
                mfem, mesh, points, point_locations
            )
        )
        # _basis_values only uses the coordinates to determine ntheta and to
        # evaluate a callback; it does not assume Cartesian dimension three.
        bases = _basis_values(local_basis, points)
        et_size = int(et_fes.GetTrueVSize())
        ref_size = int(ref_fes.GetTrueVSize())
        g_size = int(g_psi_fes.GetTrueVSize())
        offsets = np.asarray(
            [
                0,
                et_size,
                et_size + ref_size,
                et_size + ref_size + g_size,
                et_size + ref_size + 2 * g_size,
                et_size + ref_size + 3 * g_size,
            ],
            dtype=np.int64,
        )
        samples = np.zeros(
            (points.shape[0], 6, int(offsets[-1])), dtype=np.complex128
        )
        mapped_points = np.zeros_like(points)

        for sample_index, element_id in enumerate(element_ids):
            element_id = int(element_id)
            ip = integration_points[sample_index]
            transformation = mesh.GetElementTransformation(element_id)
            mapped_points[sample_index] = _point_array(
                transformation.Transform(ip)
            )
            basis = bases[sample_index]
            radius = float(points[sample_index, 0])

            et_fe = et_fes.GetFE(element_id)
            physical_shape = _physical_vector_shape(
                mfem, et_fe, transformation, ip
            )
            if physical_shape.shape[1] != 2:
                raise RuntimeError("Et physical vector shape is not two-dimensional")
            # Embed (E_R,E_Z) in cylindrical (R,phi,Z), then project with Q.T.
            et_local_map = basis[[0, 2], :].T @ physical_shape.T
            et_local_map = et_local_map @ _inverse_primal_matrix(
                mfem,
                et_fes.GetElementDofTransformation(element_id),
                et_fe.GetDof(),
            )
            indices, signs = _decode_signed_vdofs(
                et_fes.GetElementVDofs(element_id)
            )
            if indices.size != et_fe.GetDof():
                raise RuntimeError("Et element vdof count does not match its FE")
            for local_index, (global_index, sign) in enumerate(zip(indices, signs)):
                samples[sample_index, 0::2, global_index] += (
                    sign * et_local_map[:, local_index]
                )

            ref_fe = ref_fes.GetFE(element_id)
            ref_shape = _scalar_shape(mfem, ref_fe, transformation, ip)
            ref_shape = ref_shape @ _inverse_primal_matrix(
                mfem,
                ref_fes.GetElementDofTransformation(element_id),
                ref_fe.GetDof(),
            )
            ref_local_map = basis[1, :, None] * ref_shape[None, :] / radius
            indices, signs = _decode_signed_vdofs(
                ref_fes.GetElementVDofs(element_id)
            )
            if indices.size != ref_fe.GetDof():
                raise RuntimeError("rEf element vdof count does not match its FE")
            ref_start = int(offsets[1])
            for local_index, (global_index, sign) in enumerate(zip(indices, signs)):
                samples[
                    sample_index, 0::2, ref_start + global_index
                ] += sign * ref_local_map[:, local_index]

            g_fe = g_psi_fes.GetFE(element_id)
            g_shape = _scalar_shape(mfem, g_fe, transformation, ip)
            g_shape = g_shape @ _inverse_primal_matrix(
                mfem,
                g_psi_fes.GetElementDofTransformation(element_id),
                g_fe.GetDof(),
            )
            indices, signs = _decode_signed_vdofs(
                g_psi_fes.GetElementVDofs(element_id)
            )
            if indices.size != g_fe.GetDof():
                raise RuntimeError("G_psi element vdof count does not match its FE")
            for component in range(3):
                start = int(offsets[2 + component])
                for local_index, (global_index, sign) in enumerate(zip(indices, signs)):
                    samples[
                        sample_index, 2 * component + 1, start + global_index
                    ] += sign * g_shape[local_index]

        point_error = float(
            np.max(np.linalg.norm(mapped_points - points, axis=1))
        )
        if point_error > 2.0e-10:
            raise RuntimeError(
                "MFEM reference coordinates do not map back to the R-Z ring; "
                f"max error={point_error}"
            )
        self.points = points
        self.local_basis = bases
        self.element_ids = np.asarray(element_ids, dtype=np.int64)
        self.samples = samples
        self.block_offsets = offsets
        self.maximum_point_mapping_error = point_error
        self.point_location_source = location_source

    @property
    def ntheta(self) -> int:
        return int(self.samples.shape[0])

    @property
    def ndof(self) -> int:
        return int(self.samples.shape[2])

    def sample(self, block_true_dofs: np.ndarray) -> np.ndarray:
        block_true_dofs = np.asarray(block_true_dofs, dtype=np.complex128)
        if block_true_dofs.shape != (self.ndof,):
            raise ValueError(f"block_true_dofs must have shape {(self.ndof,)}")
        return np.einsum("tcd,d->tc", self.samples, block_true_dofs)

    def adjoint(
        self, values: np.ndarray, weights: np.ndarray | float = 1.0
    ) -> np.ndarray:
        values = np.asarray(values, dtype=np.complex128)
        if values.shape != (self.ntheta, 6):
            raise ValueError(f"values must have shape {(self.ntheta, 6)}")
        weight_array = np.asarray(weights, dtype=np.complex128)
        if weight_array.ndim == 0:
            weight_array = np.full(self.ntheta, weight_array)
        if weight_array.shape != (self.ntheta,):
            raise ValueError(f"weights must have shape {(self.ntheta,)}")
        return np.einsum(
            "tcd,tc,t->d", np.conjugate(self.samples), values, weight_array
        )


def _parallel_point_ownership(mfem, MPI, mesh, points, comm):
    local_ids = np.full(points.shape[0], -1, dtype=np.int64)
    integration_points = [None] * points.shape[0]
    physical = mfem.Vector(points.shape[1])
    for point_index, point in enumerate(points):
        physical.GetDataArray()[:] = point
        for element_id in range(int(mesh.GetNE())):
            transformation = mesh.GetElementTransformation(element_id)
            inverse = mfem.InverseElementTransformation(transformation)
            ip = mfem.IntegrationPoint()
            status = inverse.Transform(physical, ip)
            if status == mfem.InverseElementTransformation.Inside:
                local_ids[point_index] = element_id
                integration_points[point_index] = ip
                break
    candidates = np.where(local_ids >= 0, comm.rank, comm.size).astype(np.int32)
    owners = np.empty_like(candidates)
    comm.Allreduce(candidates, owners, op=MPI.MIN)
    missing = np.flatnonzero(owners == comm.size)
    if missing.size:
        raise ValueError(
            f"{missing.size} ring points are outside the distributed mesh; "
            f"missing indices={missing[:12].tolist()}"
        )
    return owners.astype(np.int64), local_ids, integration_points


def _parallel_local_vector(mfem, fes, true_values):
    true_values = np.asarray(true_values, dtype=np.complex128)
    true_size = int(fes.GetTrueVSize())
    local_size = int(fes.GetVSize())
    if true_values.shape != (true_size,):
        raise ValueError(f"local true-dof vector must have shape {(true_size,)}")
    prolongation = fes.GetProlongationMatrix()
    if prolongation is None:
        if local_size != true_size:
            raise RuntimeError("missing prolongation for a nontrivial parallel space")
        return true_values.copy()
    result = np.empty(local_size, dtype=np.complex128)
    for is_imaginary, source in enumerate((true_values.real, true_values.imag)):
        x = mfem.Vector(true_size)
        x.GetDataArray()[:] = source
        y = mfem.Vector(local_size)
        prolongation.Mult(x, y)
        if is_imaginary:
            result.imag = np.asarray(y.GetDataArray(), dtype=float)
        else:
            result.real = np.asarray(y.GetDataArray(), dtype=float)
    return result


def _parallel_true_vector(mfem, fes, local_values):
    local_values = np.asarray(local_values, dtype=np.complex128)
    true_size = int(fes.GetTrueVSize())
    local_size = int(fes.GetVSize())
    if local_values.shape != (local_size,):
        raise ValueError(f"local finite-element vector must have shape {(local_size,)}")
    prolongation = fes.GetProlongationMatrix()
    if prolongation is None:
        if local_size != true_size:
            raise RuntimeError("missing prolongation for a nontrivial parallel space")
        return local_values.copy()
    result = np.empty(true_size, dtype=np.complex128)
    for is_imaginary, source in enumerate((local_values.real, local_values.imag)):
        x = mfem.Vector(local_size)
        x.GetDataArray()[:] = source
        y = mfem.Vector(true_size)
        prolongation.MultTranspose(x, y)
        if is_imaginary:
            result.imag = np.asarray(y.GetDataArray(), dtype=float)
        else:
            result.real = np.asarray(y.GetDataArray(), dtype=float)
    return result


class ToricParallelRadialStateRingSampler:
    """Distributed six-channel sampler with unique ring-point ownership.

    The local algebraic vector contains this rank's true dofs for ``E`` and
    three copies of ``G_psi``. ``sample`` returns a replicated complete ring;
    ``adjoint`` returns this rank's part of the conjugate-transpose scatter.
    """

    def __init__(
        self,
        e_fes: Any,
        g_psi_fes: Any,
        points: np.ndarray,
        local_basis: np.ndarray | Callable[[np.ndarray], np.ndarray],
        *,
        comm: Any = None,
    ) -> None:
        mfem, MPI = _mfem_parallel()
        if comm is None:
            comm = MPI.COMM_WORLD
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("points must have shape (ntheta,3)")
        if not np.isfinite(points).all():
            raise ValueError("points must be finite")
        mesh = e_fes.GetParMesh()
        radial_mesh = g_psi_fes.GetParMesh()
        if (
            int(mesh.Dimension()) != int(radial_mesh.Dimension())
            or int(mesh.GetNE()) != int(radial_mesh.GetNE())
        ):
            raise ValueError("electric and radial spaces use incompatible ParMesh data")
        owners, element_ids, integration_points = _parallel_point_ownership(
            mfem, MPI, mesh, points, comm
        )
        bases = _basis_values(local_basis, points)
        e_samples = np.zeros(
            (points.shape[0], 3, int(e_fes.GetVSize())), dtype=np.complex128
        )
        g_samples = np.zeros(
            (points.shape[0], int(g_psi_fes.GetVSize())), dtype=np.complex128
        )
        mapped_points = np.zeros_like(points)
        mapped_mask = np.zeros(points.shape[0], dtype=bool)
        for sample_index in np.flatnonzero(owners == comm.rank):
            element_id = int(element_ids[sample_index])
            if element_id < 0:
                raise RuntimeError("owner rank does not contain its assigned point")
            ip = integration_points[sample_index]
            transformation = mesh.GetElementTransformation(element_id)
            mapped_points[sample_index] = _point_array(transformation.Transform(ip))
            mapped_mask[sample_index] = True

            e_fe = e_fes.GetFE(element_id)
            physical_shape = _physical_vector_shape(mfem, e_fe, transformation, ip)
            local_map = bases[sample_index].T @ physical_shape.T
            e_dof_transform = e_fes.GetElementDofTransformation(element_id)
            local_map = local_map @ _inverse_primal_matrix(
                mfem,
                e_dof_transform,
                e_fe.GetDof(),
            )
            indices, signs = _decode_signed_vdofs(e_fes.GetElementVDofs(element_id))
            for local_index, (global_index, sign) in enumerate(zip(indices, signs)):
                e_samples[sample_index, :, global_index] += (
                    sign * local_map[:, local_index]
                )

            g_fe = g_psi_fes.GetFE(element_id)
            scalar_map = _scalar_shape(mfem, g_fe, transformation, ip)
            scalar_map = scalar_map @ _inverse_primal_matrix(
                mfem,
                g_psi_fes.GetElementDofTransformation(element_id),
                g_fe.GetDof(),
            )
            indices, signs = _decode_signed_vdofs(
                g_psi_fes.GetElementVDofs(element_id)
            )
            for local_index, (global_index, sign) in enumerate(zip(indices, signs)):
                g_samples[sample_index, global_index] += sign * scalar_map[local_index]

        local_error = 0.0
        if np.any(mapped_mask):
            local_error = float(
                np.max(
                    np.linalg.norm(
                        mapped_points[mapped_mask] - points[mapped_mask], axis=1
                    )
                )
            )
        point_error = float(comm.allreduce(local_error, op=MPI.MAX))
        if point_error > 2.0e-10:
            raise RuntimeError(
                "parallel MFEM reference coordinates do not map to ring points; "
                f"max error={point_error}"
            )

        self.comm = comm
        self._mfem = mfem
        self._MPI = MPI
        self.e_fes = e_fes
        self.g_psi_fes = g_psi_fes
        self.points = points
        self.local_basis = bases
        self.owners = owners
        self.element_ids = element_ids
        self.e_local_samples = e_samples
        self.g_local_samples = g_samples
        self.maximum_point_mapping_error = point_error
        e_true_size = int(e_fes.GetTrueVSize())
        g_true_size = int(g_psi_fes.GetTrueVSize())
        self.block_offsets = np.asarray(
            [
                0,
                e_true_size,
                e_true_size + g_true_size,
                e_true_size + 2 * g_true_size,
                e_true_size + 3 * g_true_size,
            ],
            dtype=np.int64,
        )

    @property
    def ntheta(self) -> int:
        return int(self.points.shape[0])

    @property
    def local_true_size(self) -> int:
        return int(self.block_offsets[-1])

    @property
    def global_true_size(self) -> int:
        return int(
            self.e_fes.GlobalTrueVSize() + 3 * self.g_psi_fes.GlobalTrueVSize()
        )

    def sample(self, local_true_dofs: np.ndarray) -> np.ndarray:
        local_true_dofs = np.asarray(local_true_dofs, dtype=np.complex128)
        if local_true_dofs.shape != (self.local_true_size,):
            raise ValueError(
                f"local_true_dofs must have shape {(self.local_true_size,)}"
            )
        e_local = _parallel_local_vector(
            self._mfem, self.e_fes, local_true_dofs[: self.block_offsets[1]]
        )
        values = np.zeros((self.ntheta, 6), dtype=np.complex128)
        values[:, 0::2] = np.einsum("tcd,d->tc", self.e_local_samples, e_local)
        for component in range(3):
            start = int(self.block_offsets[1 + component])
            stop = int(self.block_offsets[2 + component])
            g_local = _parallel_local_vector(
                self._mfem, self.g_psi_fes, local_true_dofs[start:stop]
            )
            values[:, 2 * component + 1] = self.g_local_samples @ g_local
        complete = np.empty_like(values)
        self.comm.Allreduce(values, complete, op=self._MPI.SUM)
        return complete

    def adjoint(
        self, values: np.ndarray, weights: np.ndarray | float = 1.0
    ) -> np.ndarray:
        values = np.asarray(values, dtype=np.complex128)
        if values.shape != (self.ntheta, 6):
            raise ValueError(f"values must have shape {(self.ntheta, 6)}")
        weight_array = np.asarray(weights, dtype=np.complex128)
        if weight_array.ndim == 0:
            weight_array = np.full(self.ntheta, weight_array)
        if weight_array.shape != (self.ntheta,):
            raise ValueError(f"weights must have shape {(self.ntheta,)}")
        result = np.zeros(self.local_true_size, dtype=np.complex128)
        e_local = np.einsum(
            "tcd,tc,t->d",
            np.conjugate(self.e_local_samples),
            values[:, 0::2],
            weight_array,
        )
        result[: self.block_offsets[1]] = _parallel_true_vector(
            self._mfem, self.e_fes, e_local
        )
        for component in range(3):
            g_local = np.einsum(
                "td,t,t->d",
                np.conjugate(self.g_local_samples),
                values[:, 2 * component + 1],
                weight_array,
            )
            start = int(self.block_offsets[1 + component])
            stop = int(self.block_offsets[2 + component])
            result[start:stop] = _parallel_true_vector(
                self._mfem, self.g_psi_fes, g_local
            )
        return result


class ToricParallel2DaRadialStateRingSampler:
    """Distributed EM2Da sampler for ``Et,rEf,G_psi[3]`` true dofs.

    Ring points are assigned to exactly one MPI rank.  The complete sampled
    ring is replicated by one all-reduction, while the adjoint scatter
    returns only the local true-dof rows owned by the calling rank.  This is
    the 2.5-D analogue of :class:`ToricParallelRadialStateRingSampler` and
    includes the ``rEf/R -> E_phi`` conversion in both directions.
    """

    def __init__(
        self,
        et_fes: Any,
        ref_fes: Any,
        g_psi_fes: Any,
        points: np.ndarray,
        local_basis: np.ndarray | Callable[[np.ndarray], np.ndarray],
        *,
        comm: Any = None,
    ) -> None:
        mfem, MPI = _mfem_parallel()
        if comm is None:
            comm = MPI.COMM_WORLD
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("points must have shape (ntheta,2) in (R,Z) order")
        if not np.isfinite(points).all() or np.any(points[:, 0] <= 0.0):
            raise ValueError("2.5-D ring points must be finite with R > 0")
        mesh = et_fes.GetParMesh()
        for name, fes in (("rEf", ref_fes), ("G_psi", g_psi_fes)):
            other = fes.GetParMesh()
            if (
                int(other.Dimension()) != 2
                or int(other.GetNE()) != int(mesh.GetNE())
            ):
                raise ValueError(f"{name} uses a mesh incompatible with Et")
        owners, element_ids, integration_points = _parallel_point_ownership(
            mfem, MPI, mesh, points, comm
        )
        bases = _basis_values(local_basis, points)
        et_samples = np.zeros(
            (points.shape[0], 3, int(et_fes.GetVSize())),
            dtype=np.complex128,
        )
        ref_samples = np.zeros(
            (points.shape[0], 3, int(ref_fes.GetVSize())),
            dtype=np.complex128,
        )
        g_samples = np.zeros(
            (points.shape[0], int(g_psi_fes.GetVSize())),
            dtype=np.complex128,
        )
        mapped_points = np.zeros_like(points)
        mapped_mask = np.zeros(points.shape[0], dtype=bool)
        for sample_index in np.flatnonzero(owners == comm.rank):
            element_id = int(element_ids[sample_index])
            if element_id < 0:
                raise RuntimeError("owner rank does not contain its assigned point")
            ip = integration_points[sample_index]
            transformation = mesh.GetElementTransformation(element_id)
            mapped_points[sample_index] = _point_array(
                transformation.Transform(ip)
            )
            mapped_mask[sample_index] = True
            basis = bases[sample_index]

            et_fe = et_fes.GetFE(element_id)
            physical_shape = _physical_vector_shape(
                mfem, et_fe, transformation, ip
            )
            if physical_shape.shape[1] != 2:
                raise RuntimeError("Et physical vector shape is not two-dimensional")
            local_map = basis[[0, 2], :].T @ physical_shape.T
            local_map = local_map @ _inverse_primal_matrix(
                mfem,
                et_fes.GetElementDofTransformation(element_id),
                et_fe.GetDof(),
            )
            indices, signs = _decode_signed_vdofs(
                et_fes.GetElementVDofs(element_id)
            )
            for local_index, (global_index, sign) in enumerate(zip(indices, signs)):
                et_samples[sample_index, :, global_index] += (
                    sign * local_map[:, local_index]
                )

            ref_fe = ref_fes.GetFE(element_id)
            scalar_map = _scalar_shape(mfem, ref_fe, transformation, ip)
            scalar_map = scalar_map @ _inverse_primal_matrix(
                mfem,
                ref_fes.GetElementDofTransformation(element_id),
                ref_fe.GetDof(),
            )
            local_map = (
                basis[1, :, None]
                * scalar_map[None, :]
                / float(points[sample_index, 0])
            )
            indices, signs = _decode_signed_vdofs(
                ref_fes.GetElementVDofs(element_id)
            )
            for local_index, (global_index, sign) in enumerate(zip(indices, signs)):
                ref_samples[sample_index, :, global_index] += (
                    sign * local_map[:, local_index]
                )

            g_fe = g_psi_fes.GetFE(element_id)
            scalar_map = _scalar_shape(mfem, g_fe, transformation, ip)
            scalar_map = scalar_map @ _inverse_primal_matrix(
                mfem,
                g_psi_fes.GetElementDofTransformation(element_id),
                g_fe.GetDof(),
            )
            indices, signs = _decode_signed_vdofs(
                g_psi_fes.GetElementVDofs(element_id)
            )
            for local_index, (global_index, sign) in enumerate(zip(indices, signs)):
                g_samples[sample_index, global_index] += sign * scalar_map[local_index]

        local_error = 0.0
        if np.any(mapped_mask):
            local_error = float(
                np.max(
                    np.linalg.norm(
                        mapped_points[mapped_mask] - points[mapped_mask], axis=1
                    )
                )
            )
        point_error = float(comm.allreduce(local_error, op=MPI.MAX))
        if point_error > 2.0e-10:
            raise RuntimeError(
                "parallel MFEM reference coordinates do not map to R-Z ring; "
                f"max error={point_error}"
            )

        self.comm = comm
        self._mfem = mfem
        self._MPI = MPI
        self.et_fes = et_fes
        self.ref_fes = ref_fes
        self.g_psi_fes = g_psi_fes
        self.points = points
        self.local_basis = bases
        self.owners = owners
        self.element_ids = element_ids
        # Preserve numeric reference coordinates for independent native
        # GridFunction audits.  Do not retain SWIG IntegrationPoint wrappers:
        # after the inverse transformation returns, their C++ ownership is
        # not guaranteed and a later GetVectorValue call can dereference a
        # stale pointer.  Production sampling continues to use the
        # preassembled maps below.
        self.integration_point_coordinates = np.asarray(
            [
                (float(ip.x), float(ip.y))
                if ip is not None
                else (np.nan, np.nan)
                for ip in integration_points
            ],
            dtype=float,
        )
        self.et_local_samples = et_samples
        self.ref_local_samples = ref_samples
        self.g_local_samples = g_samples
        self.maximum_point_mapping_error = point_error
        et_true = int(et_fes.GetTrueVSize())
        ref_true = int(ref_fes.GetTrueVSize())
        g_true = int(g_psi_fes.GetTrueVSize())
        self.block_offsets = np.asarray(
            (
                0,
                et_true,
                et_true + ref_true,
                et_true + ref_true + g_true,
                et_true + ref_true + 2 * g_true,
                et_true + ref_true + 3 * g_true,
            ),
            dtype=np.int64,
        )

    @property
    def ntheta(self) -> int:
        return int(self.points.shape[0])

    @property
    def local_true_size(self) -> int:
        return int(self.block_offsets[-1])

    @property
    def global_true_size(self) -> int:
        return int(
            self.et_fes.GlobalTrueVSize()
            + self.ref_fes.GlobalTrueVSize()
            + 3 * self.g_psi_fes.GlobalTrueVSize()
        )

    def sample(self, local_true_dofs: np.ndarray) -> np.ndarray:
        local_true_dofs = np.asarray(local_true_dofs, dtype=np.complex128)
        if local_true_dofs.shape != (self.local_true_size,):
            raise ValueError(
                f"local_true_dofs must have shape {(self.local_true_size,)}"
            )
        values = np.zeros((self.ntheta, 6), dtype=np.complex128)
        et_local = _parallel_local_vector(
            self._mfem,
            self.et_fes,
            local_true_dofs[: self.block_offsets[1]],
        )
        values[:, 0::2] += np.einsum(
            "tcd,d->tc", self.et_local_samples, et_local
        )
        ref_local = _parallel_local_vector(
            self._mfem,
            self.ref_fes,
            local_true_dofs[self.block_offsets[1] : self.block_offsets[2]],
        )
        values[:, 0::2] += np.einsum(
            "tcd,d->tc", self.ref_local_samples, ref_local
        )
        for component in range(3):
            start = int(self.block_offsets[2 + component])
            stop = int(self.block_offsets[3 + component])
            g_local = _parallel_local_vector(
                self._mfem, self.g_psi_fes, local_true_dofs[start:stop]
            )
            values[:, 2 * component + 1] = self.g_local_samples @ g_local
        complete = np.empty_like(values)
        self.comm.Allreduce(values, complete, op=self._MPI.SUM)
        return complete

    def adjoint(
        self, values: np.ndarray, weights: np.ndarray | float = 1.0
    ) -> np.ndarray:
        values = np.asarray(values, dtype=np.complex128)
        if values.shape != (self.ntheta, 6):
            raise ValueError(f"values must have shape {(self.ntheta, 6)}")
        weight_array = np.asarray(weights, dtype=np.complex128)
        if weight_array.ndim == 0:
            weight_array = np.full(self.ntheta, weight_array)
        if weight_array.shape != (self.ntheta,):
            raise ValueError(f"weights must have shape {(self.ntheta,)}")
        result = np.zeros(self.local_true_size, dtype=np.complex128)
        et_local = np.einsum(
            "tcd,tc,t->d",
            np.conjugate(self.et_local_samples),
            values[:, 0::2],
            weight_array,
        )
        result[: self.block_offsets[1]] = _parallel_true_vector(
            self._mfem, self.et_fes, et_local
        )
        ref_local = np.einsum(
            "tcd,tc,t->d",
            np.conjugate(self.ref_local_samples),
            values[:, 0::2],
            weight_array,
        )
        result[self.block_offsets[1] : self.block_offsets[2]] = (
            _parallel_true_vector(self._mfem, self.ref_fes, ref_local)
        )
        for component in range(3):
            g_local = np.einsum(
                "td,t,t->d",
                np.conjugate(self.g_local_samples),
                values[:, 2 * component + 1],
                weight_array,
            )
            start = int(self.block_offsets[2 + component])
            stop = int(self.block_offsets[3 + component])
            result[start:stop] = _parallel_true_vector(
                self._mfem, self.g_psi_fes, g_local
            )
        return result


class ToricDistributedPoloidalGalerkinBridge:
    """MPI matrix-free ``B^H K B`` bridge on distributed true dofs."""

    def __init__(self, operators, samplers, weights, *, sign=1.0):
        self.operators = tuple(operators)
        self.samplers = tuple(samplers)
        self.weights = tuple(np.asarray(value, dtype=float) for value in weights)
        self.sign = complex(sign)
        if not self.operators or not (
            len(self.operators) == len(self.samplers) == len(self.weights)
        ):
            raise ValueError("operators, samplers, and weights must be nonempty and equal")
        self.local_size = self.samplers[0].local_true_size
        for operator, sampler, weight in zip(
            self.operators, self.samplers, self.weights
        ):
            if sampler.local_true_size != self.local_size:
                raise ValueError("parallel samplers use inconsistent local states")
            if operator.input_size != 6 or operator.output_size != 6:
                raise ValueError("distributed radial-state bridge requires six channels")
            if operator.theta.size != sampler.ntheta:
                raise ValueError("operator and sampler theta grids differ")
            if weight.ndim > 0 and weight.shape != (sampler.ntheta,):
                raise ValueError("ring weights must be scalar or have shape (ntheta,)")

    @staticmethod
    def _selected_spectrum(field_theta, modes, theta):
        spectrum = np.fft.fft(field_theta, axis=0) / field_theta.shape[0]
        selected = np.stack(
            [spectrum[int(mode) % field_theta.shape[0]] for mode in modes]
        )
        # np.fft.fft assumes theta_j = 2*pi*j/N.  EM2Da deliberately uses
        # a half-cell-offset ring so that quadrature points do not lie on FE
        # element boundaries.  Restore the exact exp(-i*m*theta_j) analysis
        # phase.  The factor is one for the historical zero-offset grids.
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (field_theta.shape[0],):
            raise ValueError("theta and sampled ring sizes differ")
        return selected * np.exp(-1.0j * modes[:, None] * theta[0])

    def matvec(self, local_vector):
        local_vector = np.asarray(local_vector, dtype=np.complex128)
        if local_vector.shape != (self.local_size,):
            raise ValueError(f"local_vector must have shape {(self.local_size,)}")
        result = np.zeros(self.local_size, dtype=np.complex128)
        for operator, sampler, weight in zip(
            self.operators, self.samplers, self.weights
        ):
            field = sampler.sample(local_vector)
            modal = self._selected_spectrum(
                field, operator.modes, operator.theta
            )
            response = operator.apply_modal_to_theta(modal)
            result += self.sign * sampler.adjoint(response, weight)
        return result


__all__ = [
    "toroidal_gauss_quadrature",
    "rotate_toroidal_geometry",
    "ToricNedelecRingSampler",
    "ToricScalarRingSampler",
    "ToricRadialStateRingSampler",
    "Toric2DaRadialStateRingSampler",
    "ToricParallelRadialStateRingSampler",
    "ToricParallel2DaRadialStateRingSampler",
    "ToricDistributedPoloidalGalerkinBridge",
]
