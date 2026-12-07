"""Production routines selected from compare_field_aligned_c0_drive.py for the standalone distribution."""

import numpy as np

from build_regular_spin_core import radial

def synth(table, coefficients):
    return (coefficients.transpose(0,2,1)@table.T).transpose(0,2,1)


def core_modes(g, radius, edge, coefficients):
    data = coefficients.reshape(-1,3,len(g.modes))
    components = []
    for r in radius:
        v,d = radial(g.modes,r/edge,edge,len(data)-1)
        sn,cs = g._pitch(r)[:2]
        pair = []
        for h in (v,d):
            A,B,tor = np.sum(data*h.reshape(data.shape),axis=0)
            pol = (A-B)/(2j)
            pair.append(np.stack(((A+B)/2,cs*pol-sn*tor,sn*pol+cs*tor),axis=1))
        components.append(pair)
    return np.moveaxis(np.asarray(components),1,0)


def physical_slope(g,r,u,du):
    rate = np.array([b*c*c/g.minor_radius_norm for _,c,_,b in map(g._pitch,r)])[:,None]
    v = du.copy()
    v[:,:,1] += rate*u[:,:,2]
    v[:,:,2] -= rate*u[:,:,1]
    return v

