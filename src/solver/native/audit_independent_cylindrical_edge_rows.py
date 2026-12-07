"""Production routines selected from audit_independent_cylindrical_edge_rows.py for the standalone distribution."""

import numpy as np

from scipy.constants import epsilon_0, mu_0

from audit_toric_corote_physical_curl_20261111 import cylindrical_field_and_curl

def norm(x):return float(np.linalg.norm(x))


def curl_samples(g,psi,modes,theta):
    # Orthogonal chart lengths (a, a*psi, R), ordered radially, poloidally, toroidally.
    # Its frame is left-handed, hence the minus sign for physical curl components.
    a=g.physical.plasma_radius_m
    ct,st=np.cos(theta),np.sin(theta)
    R=(g.physical.major_radius_m+a*psi*ct)[:,None,None]
    sn,cs,_,bp=g._pitch(psi)
    qp=bp/g.minor_radius_norm*cs**2
    unit=np.eye(6)[None,None,:,:]
    er,dr,eta,deta,parallel,dparallel=[unit[...,i,:] for i in range(6)]
    pol=cs*eta+sn*parallel
    tor=-sn*eta+cs*parallel
    ppol=cs*deta+sn*dparallel+qp*tor
    ptor=-sn*deta+cs*dparallel-qp*pol
    m=1j*modes[None,:,None];n=1j*g.toroidal_mode
    rad_c=-(m*R*tor-a*psi*st[:,None,None]*tor-n*a*psi*pol)/(a*psi*R)
    pol_c=-(n*a*er-a*ct[:,None,None]*tor-R*ptor)/(a*R)
    tor_c=-(a*pol+a*psi*ppol-a*m*er)/(a*a*psi)+np.zeros_like(rad_c)
    cylindrical=np.stack((ct[:,None,None]*rad_c-st[:,None,None]*pol_c,
                           tor_c,st[:,None,None]*rad_c+ct[:,None,None]*pol_c),axis=1)
    return cylindrical


def ring_forms(g,psi,off,verify=False):
    modes=g.modes;theta=g.theta_nodes;nm=len(modes);nt=len(theta)
    curl=curl_samples(g,psi,modes,theta)
    check=0.
    if verify:
        probe=np.array([.3+.4j,-.27j,2.1,-1.3+.1j,.24j,.5])
        for iq,im in ((2,3),(7,nm//2),(13,nm-2)):
            _,v=cylindrical_field_and_curl(g,psi,theta[iq],modes[im],probe[::2],probe[1::2])
            check=max(check,norm(curl[iq,:,im,:]@probe-v)/norm(v))
        if check>1e-10:raise ValueError(f"cylindrical curl check {check}")
    phase=np.exp(1j*np.outer(theta,modes))
    radius=g.physical.major_radius_m+g.physical.plasma_radius_m*psi*np.cos(theta)
    w=radius*g.physical.plasma_radius_m**2*psi*g.jacobian_scale/(nt*mu_0*epsilon_0*g.omega**2)
    B=(np.sqrt(w)[:,None,None,None]*curl*phase[:,None,:,None]).reshape(nt*3,nm*6)
    K=B.conj().T@B
    comp=g.modal_components_at_psi(psi)
    bare=off.modal_matrix_at_psi(psi,component="zero_order").reshape(K.shape)
    delta=comp["zero_order"].reshape(K.shape)-bare
    ez=float(g.coefficient_arrays_at_psi(psi)["ezvacf"][0,0].real)
    measure=g.geometry_arrays_at_psi(psi)["trjac"]
    expected=-ez*(phase.conj().T @ (measure[:,None]*phase))/nt
    check2=norm(delta[4::6,4::6]-expected)/max(norm(expected),1.)
    mask=delta.copy();mask[4::6,4::6]=0.
    if check2>1e-10 or norm(mask)>1e-10*max(norm(delta),1.):raise ValueError("edge penalty channel mismatch")
    return [K,bare,delta,*[comp[key].reshape(K.shape) for key in ("flr","ttmp","mixed_electron")]],check,check2

