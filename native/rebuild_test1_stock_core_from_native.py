"""Production routines selected from rebuild_test1_stock_core_from_native.py for the standalone distribution."""

import numpy as np

from resolve_test1_toric_core_rows import WIDTH

from separate_test1_core_quadrature_terms import hermite

from test1_plasma_weak_operator import plasma_surface_blocks

from test1_species_observer import M

def independent_rows(material,n,*,with_boundary=False,cell_count=None,operator=plasma_surface_blocks,first_cell_parts=1,dyadic=False,axis_phase=None):
    h=1/n
    nc=n//159 if cell_count is None else cell_count
    if not 1<=nc<=n//159:raise ValueError('Core cell count outside original interface')
    coords=np.arange(nc+1)*h
    if not isinstance(first_cell_parts,int) or first_cell_parts<1:raise ValueError('Invalid first-cell split')
    widths=np.full(nc,h)
    if first_cell_parts>1 or dyadic:
        if dyadic:
            if first_cell_parts<2 or first_cell_parts & (first_cell_parts-1):
                raise ValueError('Dyadic refinement needs a positive depth')
            fractions=np.r_[0.,np.exp2(np.arange(first_cell_parts.bit_length()-1))]/first_cell_parts
            widths=np.r_[h*np.diff(np.r_[fractions,1.]),widths[1:]]
            coords=np.r_[h*fractions,coords[1:]]
        else:
            coords=np.r_[np.arange(first_cell_parts)*(h/first_cell_parts),coords[1:]]
            widths=np.r_[np.full(first_cell_parts,h/first_cell_parts),widths[1:]]
        nc=len(coords)-1
    coords[0]=1e-4*h/first_cell_parts
    rows=np.zeros((nc,3,WIDTH,WIDTH),complex)
    gx,gw=np.polynomial.legendre.leggauss(3)
    for i in range(nc):
        width=widths[i]
        cell=np.zeros((2,2,WIDTH,WIDTH),complex)
        for u,w in zip((gx+1)/2,gw/2):
            mat=sum(operator(material,coords[i]+u*width).values()).reshape(93,2,93,2)
            H=np.stack((hermite(u,width),hermite(u-1,width)))
            cell+=w*width*np.einsum('ida,pdqe,jeb->ijpaqb',H,mat,H,optimize=True).reshape(cell.shape)
        rows[i,1]+=cell[0,0]
        rows[i,2]=cell[0,1]
        if i+1<nc:
            rows[i+1,0]=cell[1,0]
            rows[i+1,1]+=cell[1,1]
    if with_boundary:
        natural=rows[0].copy()
    if axis_phase is None:
        _,_,t,*_=material.magnet.geometry.sample([coords[0]],material.theta)
        rt,zt=t[0].T
        tangent=(zt+1j*rt)/np.hypot(rt,zt)
    else:
        tangent=axis_phase(coords[0])
    coeff=lambda x:np.fft.fft(x)/len(x)
    bminus,bplus=coeff(tangent.conj()),coeff(tangent)
    replaced=[]
    for im,m in enumerate(M):
        for c,keep in enumerate((-1,1,0)):
            if m==keep:continue
            row=6*im+2*c
            rows[0,:,row]=0
            if c==2:
                rows[0,1,row,row]=1.
            else:
                sign=1 if c==0 else -1
                weights=(bminus if c==0 else bplus)[(m+sign-M)%len(tangent)]
                rows[0,1,row,::6]=weights
                rows[0,1,row,2::6]=1j*sign*weights
            replaced.append(row)
    if with_boundary:
        return coords,rows,np.array(replaced),natural,cell[1].copy()
    return coords,rows,np.array(replaced)

