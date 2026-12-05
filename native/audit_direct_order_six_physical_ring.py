"""Production routines selected from audit_direct_order_six_physical_ring.py for the standalone distribution."""

import numpy as np

from field_aligned_c0_trial import element_forms

from run_field_aligned_c0_drive import CHANNELS

def direct_matrix(g,left,right,ratio):
    """Normalize q6 nodal coefficients to the common retained hot modes."""
    pts,terms=element_forms(g,left,right,128,6,7,16,17)
    if tuple(pts[:2])!=(0,1) or set(terms)!=set(CHANNELS):raise ValueError('Unknown MFEM DOF ordering or mechanism list')
    d=np.tile(np.repeat(ratio,3),len(pts))
    full=np.zeros((len(d),len(d)),dtype=np.clongdouble)
    for name in CHANNELS:
        part=terms.pop(name)
        np.multiply(part,d[None,:],out=part)
        np.multiply(part,d.conj()[:,None],out=part)
        full+=part
    g._modal_components_cache.clear()
    return full

