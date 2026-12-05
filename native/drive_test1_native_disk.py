"""Production routines selected from drive_test1_native_disk.py for the standalone distribution."""

import numpy as np

from assemble_test1_radial_plasma import basis_at

M=np.arange(-15,16)


N=3*len(M)


def regular_frame(material):
    # At rho=0 the field is toroidal; evaluate the exact limiting shape tangent
    # from the linear Taylor term of the poloidal equilibrium map.
    mag=material.magnet
    derivatives=np.polynomial.chebyshev.chebval(-1.,mag.geometry.derivative)
    m=np.arange(1,(len(derivatives)-2)//4+1)
    theta=material.theta
    arg=m[:,None]*theta
    rt=-(derivatives[2::4]*m)@np.sin(arg)+(derivatives[4::4]*m)@np.cos(arg)
    zt=(derivatives[3::4]*m)@np.cos(arg)-(derivatives[5::4]*m)@np.sin(arg)
    tau=np.hypot(rt,zt)
    tr,tz=rt/tau,zt/tau
    frame=np.zeros((len(theta),3,3))
    frame[:,0,0],frame[:,0,2]=tz,-tr
    frame[:,1,0],frame[:,1,2]=tr,tz
    frame[:,2,1]=1.
    phase=np.exp(1j*M[:,None]*theta)
    projection=np.einsum('mt,tcj->mcj',phase.conj(),frame)/len(theta)
    represented=np.einsum('mt,mcj->tcj',phase,projection)
    loss=np.linalg.norm((represented-frame).reshape(-1,3),axis=0)/np.sqrt(len(theta))
    return projection.reshape(N,3),loss


def integrate_cell(operator,fe,left,right,points):
    # Gauss points stay strictly inside a closed element, including its first
    # positive-volume cell at the magnetic axis. Endpoint constants have a
    # separate Cartesian trace mapping before the global linear solve.
    blocks={}
    for x,w in zip(*np.polynomial.legendre.leggauss(points)):
        u=(1+x)/2
        shape,nodes=basis_at(fe,u,right-left)
        val=operator(left+u*(right-left))
        for k,v in val.items():
            a=v.reshape(N,2,N,2)
            term=np.einsum('ai,pivj,bj->apbv',shape,a,shape,optimize=True)
            if k not in blocks:
                blocks[k]=np.zeros((4*N,4*N),complex)
            blocks[k]+=w*(right-left)/2*term.reshape(4*N,4*N)
    return blocks,nodes


def vacuum_faces(vac,stride):
    mesh=vac.mesh
    stop=mesh.nelvac
    sheet=round((mesh.psiant_effective-1)/mesh.dpsvac)
    if abs(1+sheet*mesh.dpsvac-mesh.psiant_effective)>1e-14:
        raise ValueError('Actual source must be on a vacuum face')
    faces=sorted({0,1,sheet-1,sheet,sheet+1,stop-1,stop,*range(stride,stop,stride)})
    return np.array(faces),sheet

