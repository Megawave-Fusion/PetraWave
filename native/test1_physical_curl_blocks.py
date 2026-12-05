"""Production routines selected from test1_physical_curl_blocks.py for the standalone distribution."""

import numpy as np

def curl_blocks(magnet, rho, theta, nphi):
    """Return (value, d/dtheta, d/drho) blocks in the local polar-vector frame, in m^-1."""
    rz,dr,dt,jac,*_=magnet.geometry.sample(rho,theta)
    _,frame=magnet.sample(rho,theta)
    (fr,ft,fp),_=magnet.frame_partials(rho,theta)
    zero=np.zeros_like(jac)
    gr=np.stack((dt[...,1],zero,-dt[...,0]),axis=-1)/jac[...,None]
    gt=np.stack((-dr[...,1],zero,dr[...,0]),axis=-1)/jac[...,None]
    gp=np.stack((zero,1/rz[...,0],zero),axis=-1)
    gr,gt,gp=(v[...,None,:] for v in (gr,gt,gp))
    val=np.cross(gr,fr)+np.cross(gt,ft)+np.cross(gp,fp+1j*nphi*frame)
    return tuple(np.einsum('...ic,...jc->...ij',frame,x) for x in (val,np.cross(gt,frame),np.cross(gr,frame)))

