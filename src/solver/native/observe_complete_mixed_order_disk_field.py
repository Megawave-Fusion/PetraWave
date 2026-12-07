"""Production routines selected from observe_complete_mixed_order_disk_field.py for the standalone distribution."""

import numpy as np

from compare_field_aligned_c0_drive import core_modes, physical_slope, synth

from field_aligned_c0_trial import angular_samples, segment

def fields(g,nodes,coeff,masks,core,j,r):
    if j==-1:
        val,der=core_modes(g,r,nodes[0],core)
        return [(val,None,None),(der/g.physical.plasma_radius_m,None,None)]
    h=nodes[j+1]-nodes[j]
    _,v,d=segment(7,(r-nodes[j])/h)
    observed=[]
    for mask in (~masks[j],masks[j]):
        if not mask.any():
            observed.append((None,None));continue
        z=coeff[j,mask]
        u=np.einsum('ri,imc->rmc',v[:,mask],z)
        du=np.einsum('ri,imc->rmc',d[:,mask]/h,z)
        observed.append((u,physical_slope(g,r,u,du)/g.physical.plasma_radius_m))
    return [(sum(t for t in pair if t is not None),*pair) for pair in zip(*observed)]


def sample_field(values,th,m,degree,ratio):
    F=np.exp(1j*np.outer(th,m))
    low=angular_samples(m,128,4,th)[0]-F
    high=angular_samples(m,128,degree,th)[0]*ratio-F
    return sum(synth(B,v) for B,v in zip((F,low,high),values) if v is not None)

