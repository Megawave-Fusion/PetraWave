"""Production routines selected from build_field_aligned_c0_boundaries.py for the standalone distribution."""

import numpy as np

from build_shaped_modal_vacuum import bases

from field_aligned_c0_trial import angular_samples

def frame(g,r,theta):
    sn,cs = g._pitch(r)[:2]
    c,s = np.cos(theta),np.sin(theta)
    normal = np.stack((c,c*0,s),axis=1)
    pol = np.stack((-s,c*0,c),axis=1)
    tor = np.stack((c*0,c*0+1,c*0),axis=1)
    return np.stack((normal,cs*pol-sn*tor,sn*pol+cs*tor),axis=2)


def trace_map(g, geo, r, sectors, q, is_core, *, order=4, mode_factors=None):
    x,w = np.polynomial.legendre.leggauss(q)
    theta = (2*np.pi/sectors*(np.arange(sectors)[:,None]+(x+1)/2)).ravel()
    w = np.tile(w*np.pi/sectors,sectors)
    m = len(g.modes)
    wave = np.exp(1j*np.outer(theta,g.modes))
    a,R0 = g.physical.plasma_radius_m,g.physical.major_radius_m
    if is_core:
        theta_native = theta
        weight = w*(R0+a*r*np.cos(theta))*a*r
        # Output components for spin-Jacobi are radial, poloidal, toroidal;
        # its Fourier coordinates are ordered by spin family and then mode.
        sn,cs = g._pitch(r)[:2]
        pair = np.broadcast_to(np.array([[1,0,0],[0,cs,sn],[0,-sn,cs]]),(len(w),3,3))
        z = np.zeros_like(wave)
        H = np.stack([np.hstack([wave/2,wave/2,z]),np.hstack([wave/(2j),-wave/(2j),z]),
                      np.hstack([z,z,wave])],axis=1)
        mismatch = 0.
    else:
        met,Q,_,_ = bases(geo,g._pitch(r)[:2],r,theta)
        theta_native = np.arctan2(met['Z_m'],met['R_m']-R0)
        radii = np.hypot(met['Z_m'],met['R_m']-R0)/a
        mismatch = float(np.max(abs(radii-r)))
        weight = w*met['R_m']*np.hypot(met['R_theta_m'],met['Z_theta_m'])
        # Exact tangential trace in the vacuum's orthonormal eta/parallel frame.
        pair = np.swapaxes(Q[:,:,1:],1,2) @ frame(g,r,theta_native)
        H = np.stack([np.hstack([wave,np.zeros_like(wave)]),np.hstack([np.zeros_like(wave),wave])],axis=1)
    field,_ = angular_samples(g.modes,sectors,order,theta_native)
    if mode_factors is not None:
        factors = np.asarray(mode_factors)
        if factors.shape != (m,) or not np.isfinite(factors).all():
            raise ValueError('Expected one finite scaling per angular trial mode')
        field = field * factors
    Y = (pair[:,:,None,:]*field[:,None,:,None]).reshape(len(w),-1,3*m)
    H = (np.sqrt(weight)[:,None,None]*H).reshape(-1,H.shape[-1])
    Y = (np.sqrt(weight)[:,None,None]*Y).reshape(-1,3*m)
    gram = H.conj().T@H
    P = np.linalg.solve(gram,H.conj().T@Y)
    err = Y-H@P
    return P,Y.conj().T@Y,err.conj().T@err,mismatch

