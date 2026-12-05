"""Production routines selected from check_test1_finest_species.py for the standalone distribution."""

import numpy as np

def panel_edges(rings,grids,step, *, relative_tol=False):
    edges=np.unique(np.r_[rings,np.arange(1,step+1)/step,2.**(np.arange(-400,1)/8)/1272,*grids])
    edges=edges[edges>=rings[0]]
    tol=32*np.finfo(float).eps*edges[1:] if relative_tol else 1e-14
    return edges[np.r_[True,np.diff(edges)>tol]]

