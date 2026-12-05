"""Production routines selected from refine_p7_edge_angular_trial.py for the standalone distribution."""

import numpy as np

from scipy.constants import mu_0

from field_aligned_c0_trial import angular_rule, curl_trial, radial_lift, segment

def angular_change(modes,sectors,q=16):
    low=angular_rule(modes,sectors,4,q)
    high=angular_rule(modes,sectors,6,q)
    for j in (0,1):
        np.testing.assert_array_equal(low[j],high[j])
    # Summing equivalent sectors kills all off-diagonal modal differences.
    # Use its diagonal only after checking the full independently integrated map.
    ratio=np.diag(low[4])/np.diag(high[4])
    rel=float(np.linalg.norm(high[4]*ratio-low[4])/np.linalg.norm(low[4]))
    if not (np.ptp(modes)<sectors and min(abs(np.diag(high[4])))>.5 and rel<1e-12):
        raise ArithmeticError(('Poloidal projection',rel))
    return low, (high[2]*ratio,high[3]*ratio), ratio,rel


def curl_delta(g,left,right,selected,sectors,rule):
    low,high,ratio,proj_err=rule
    theta,wt,Y,dY,_=low
    nm=len(g.modes)
    n=len(selected)*3*nm
    mat=np.zeros((n,n),complex)
    x,wr=np.polynomial.legendre.leggauss(17)
    radii=left+(right-left)*(1+x)/2
    _,v,d=segment(len(selected)-1,(x+1)/2)
    d/=(right-left)
    # Independent directional replay integrates two actual complex trial fields.
    rng=np.random.default_rng(6831)
    probes=rng.normal(size=(n,2))+1j*rng.normal(size=(n,2))
    observed=0j
    unsigned=0.
    for j,r in enumerate(radii):
        lift=radial_lift(nm,v[j],d[j])
        changed=radial_lift(nm,v[j]*selected,d[j]*selected)
        c=curl_trial(g,r,theta,Y,dY).reshape(-1,6*nm)
        dc=curl_trial(g,r,theta,high[0]-Y,high[1]-dY).reshape(c.shape)
        a=g.physical.plasma_radius_m
        R=g.physical.major_radius_m+a*r*np.cos(theta)
        weight=np.repeat(2*np.pi*a*a*r*R*wt/mu_0,3)
        weights_dc=weight[:,None]*dc
        m=c.conj().T@weights_dc
        h=dc.conj().T@weights_dc
        cross=(lift.T@m)@changed
        mat+=wr[j]*(cross+cross.conj().T+(changed.T@h)@changed)
        # Evaluate directly in the two bases with the actual test and trial.
        lo=lift@probes
        hi=changed@probes
        old=c@lo
        cp=curl_trial(g,r,theta,*high).reshape(c.shape)
        new=c@(lo-hi)+cp@hi
        direct=weight*(new[:,0].conj()*new[:,1]-old[:,0].conj()*old[:,1])
        observed+=wr[j]*direct.sum()
        unsigned+=wr[j]*abs(direct).sum()
    half=(right-left)/2
    mat*=half
    observed*=half
    scale=max(abs(observed),half*unsigned*1e-5,1e-300)
    probe_error=float(abs(np.vdot(probes[:,0],mat@probes[:,1])-observed)/scale)
    herm=float(np.linalg.norm(mat-mat.conj().T)/np.linalg.norm(mat))
    if not (probe_error<2e-7 and herm<5e-12 and np.isfinite(mat).all()):
        raise ArithmeticError(('Mixed basis Maxwell action',probe_error,herm))
    return (mat+mat.conj().T)*.5,dict(probe=probe_error,hermitian=herm,retained_projection=proj_err)

