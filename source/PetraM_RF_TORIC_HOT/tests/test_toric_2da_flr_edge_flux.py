"""Regression tests for the TORIC plasma-edge FLR approximation."""

from __future__ import annotations

import unittest

import numpy as np

try:
    import mfem.ser as mfem

    from petram.phys.common.toric_flr_2da_kernel import E_POLOIDAL
    from petram.phys.common.toric_flr_2da_mixed import (
        _iter_broken_face_matrices,
        _outward_scaled_normal,
    )

    MFEM_IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - environment dependent
    mfem = None
    MFEM_IMPORT_ERROR = exc


@unittest.skipIf(mfem is None, MFEM_IMPORT_ERROR)
class Toric2DaFLREdgeFluxTests(unittest.TestCase):
    def test_thin_curved_face_uses_local_outward_direction(self):
        mesh = mfem.Mesh.MakeCartesian2D(1, 1, mfem.Element.QUADRILATERAL, True, 1., 1.)
        mesh.SetCurvature(2)
        nodes = mesh.GetNodes()
        space = nodes.FESpace()
        for i in range(space.GetNDofs()):
            ix, iy = space.DofToVDof(i, 0), space.DofToVDof(i, 1)
            u, v = nodes[ix], nodes[iy]
            nodes[ix] = 2. + .01*u - .2*(v-.5)**2
        mesh.NodesUpdated()
        hits = 0
        for edge in mesh.GetElementEdges(0)[0]:
            face = mesh.GetFaceElementTransformations(int(edge))
            ip = mfem.IntegrationPoint()
            ip.x = .1
            face.SetAllIntPoints(ip)
            tr = face.GetElement1Transformation()
            local = face.GetElement1IntPoint()
            if abs(local.x) > 1e-12:
                continue
            tr.SetIntPoint(local)
            expected = np.array([-1., -.4*(local.y-.5)])
            face_point = tr.Transform(local)
            center = tr.Transform(mfem.Geometries.GetCenter(tr.GetGeometryType()))
            self.assertLess(np.dot(expected, face_point-center), 0.)
            tr.SetIntPoint(local)
            actual = _outward_scaled_normal(face.Face, tr)
            np.testing.assert_allclose(actual, expected, atol=1e-12)
            hits += 1
        self.assertEqual(hits, 1)

    def test_only_named_boundary_face_is_omitted(self):
        mesh = mfem.Mesh(2, 6, 2, 6, 2)
        for vertex in (
            (1.0, 0.0),
            (2.0, 0.0),
            (3.0, 0.0),
            (1.0, 1.0),
            (2.0, 1.0),
            (3.0, 1.0),
        ):
            mesh.AddVertex(vertex)
        mesh.AddQuad(0, 1, 4, 3, 1)
        mesh.AddQuad(1, 2, 5, 4, 1)
        mesh.AddBdrSegment(0, 1, 1)
        mesh.AddBdrSegment(1, 2, 1)
        mesh.AddBdrSegment(2, 5, 13)
        mesh.AddBdrSegment(5, 4, 3)
        mesh.AddBdrSegment(4, 3, 3)
        mesh.AddBdrSegment(3, 0, 4)
        mesh.FinalizeQuadMesh(1, 1, True)

        nd = mfem.ND_FECollection(1, 2)
        h1 = mfem.H1_FECollection(1, 2)
        e_fes = mfem.FiniteElementSpace(mesh, nd)
        aux_fes = mfem.FiniteElementSpace(mesh, h1)
        common = dict(
            direction=np.array([1.0, 0.0, 0.0]),
            component=0,
            trial_kind=E_POLOIDAL,
            direction_factor=1.0 + 0.0j,
            auxiliary_basis=None,
            constraint_sign=-1.0,
        )
        full = dict(
            _iter_broken_face_matrices(e_fes, aux_fes, **common)
        )
        omitted = dict(
            _iter_broken_face_matrices(
                e_fes,
                aux_fes,
                excluded_boundary_attributes=(13,),
                **common,
            )
        )

        self.assertEqual(set(full), {0, 1})
        self.assertEqual(set(omitted), {0, 1})
        # Element 0 does not touch boundary 13 and must be bitwise unchanged.
        np.testing.assert_array_equal(omitted[0], full[0])
        # Element 1 loses exactly one nonzero face contribution.
        self.assertGreater(np.linalg.norm(full[1] - omitted[1]), 0.0)
        self.assertGreater(np.linalg.norm(omitted[1]), 0.0)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
