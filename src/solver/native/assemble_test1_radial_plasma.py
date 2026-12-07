"""Production routines selected from assemble_test1_radial_plasma.py for the standalone distribution."""

import mfem.ser as mfem

import numpy as np

from test1_plasma_weak_operator import plasma_surface_blocks

def basis_at(fe, u, width):
    point = mfem.IntegrationPoint()
    point.x = float(u)
    count = fe.GetDof()
    values = mfem.Vector(count)
    gradient = mfem.DenseMatrix(count,1)
    fe.CalcShape(point,values)
    fe.CalcDShape(point,gradient)
    data = np.column_stack((values.GetDataArray(),gradient.GetDataArray().ravel()/width))
    coordinates = np.array([fe.GetNodes().IntPoint(j).x for j in range(count)])
    order = np.argsort(coordinates)
    data = data[order]
    coordinates = coordinates[order]
    # Verify the radial Jacobian only once and keep endpoint traces identifiable.
    np.testing.assert_allclose([data[:,0].sum(),width*data[:,1].sum(),coordinates@data[:,0],
                                coordinates@(width*data[:,1])],[1,0,u,1],rtol=0,atol=4e-14)
    return data, coordinates


def integrate(material, left, right, degree, nq):
    if not 0 < left < right <= 1:
        raise ValueError('This volume element requires two positive radii; the regular core has a separate lift.')
    collection = mfem.H1_FECollection(degree,1)
    fe = collection.FiniteElementForGeometry(mfem.Geometry.SEGMENT)
    nd = degree+1
    nm = 31
    nc = nm*3
    size = nd*nc
    names = ('curl','zero_order','flr','ttmp','mixed_electron')
    blocks = {name:np.zeros((nd,nc,nd,nc),complex) for name in names}
    rng = np.random.default_rng(19314)
    test,trial = [rng.standard_normal((nd,nc))+1j*rng.standard_normal((nd,nc)) for _ in range(2)]
    direct = {name:0j for name in names}
    width = right-left
    weights = np.polynomial.legendre.leggauss(nq)
    for x,w in zip(*weights):
        u = (x+1)/2
        shape, nodes = basis_at(fe,u,width)
        measure = w*width/2
        fields = [(a.T@shape).reshape(-1) for a in (test,trial)]
        terms = plasma_surface_blocks(material,left+width*u)
        for name in names:
            matrix = terms[name].reshape((nc,2,nc,2))
            direct[name] += measure*np.vdot(fields[0],terms[name].reshape(2*nc,2*nc)@fields[1])
            blocks[name] += measure*np.einsum('ai,pivj,bj->apbv',shape,matrix,shape,optimize=True)
    blocks = {k:v.reshape(size,size) for k,v in blocks.items()}
    check = {k:float(abs(np.vdot(test.ravel(),b@trial.ravel())-direct[k])/abs(direct[k])) for k,b in blocks.items()}
    if not all(np.isfinite(x) and x<1e-11 for x in check.values()):
        raise ArithmeticError(('Native FE test/trial work',check))
    hermitian = np.linalg.norm(blocks['curl']-blocks['curl'].conj().T)/np.linalg.norm(blocks['curl'])
    if hermitian>1e-13:
        raise ArithmeticError(('Curl test/trial adjoint',hermitian))
    return blocks, dict(work_replay=check,curl_hermitian_relative=hermitian,reference_nodes=nodes.tolist())

