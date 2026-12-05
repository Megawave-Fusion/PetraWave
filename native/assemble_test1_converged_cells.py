"""Production routines selected from assemble_test1_converged_cells.py for the standalone distribution."""

import mfem.ser as mfem

import numpy as np

from assemble_test1_radial_plasma import basis_at, integrate

def composite(material,left,right,panels):
    # Transform each child matrix back to the original four parent nodal
    # values. This refines only integration, not the trial/test space.
    family=mfem.H1_FECollection(3,1)
    fe=family.FiniteElementForGeometry(mfem.Geometry.SEGMENT)
    width=right-left
    result={}
    max_work=0.
    for j in range(panels):
        a=left+width*j/panels
        b=left+width*(j+1)/panels
        child,check=integrate(material,a,b,3,8)
        max_work=max(max_work,*check['work_replay'].values())
        transform=np.stack([basis_at(fe,(j+x)/panels,width)[0][:,0] for x in check['reference_nodes']])
        for name,block in child.items():
            if name not in result:
                result[name]=np.zeros_like(block)
            dim=31*3
            result[name]+=np.einsum('ax,apbq,by->xpyq',transform,
                                    block.reshape(4,dim,4,dim),transform,optimize=True).reshape(block.shape)
    return result,max_work

