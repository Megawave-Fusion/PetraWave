"""Production routines selected from observe_free_angular_edge_power.py for the standalone distribution."""

import numpy as np

from scipy.constants import epsilon_0

from observe_field_aligned_c0_power import CHANNELS, synthesize

def signed_work(g,r,trials):
    """Perform each complete retained-mode operator action on multiple driven fields at once."""
    kernels=g.modal_components_at_psi(r)
    scale=-np.pi/g.omega * (epsilon_0*g.omega**2*2*np.pi/g.jacobian_scale)
    nt=len(g.theta_nodes)
    test=[synthesize(z,g.modes,nt).conj() for z in trials.T]
    result=[]
    for name in CHANNELS:
        action=kernels[name].reshape(len(trials),len(trials))@trials
        result.append([scale*np.sum(t*synthesize(a,g.modes,nt),axis=1).imag for t,a in zip(test,action.T)])
    g._modal_components_cache.pop(float(r))
    return np.swapaxes(result,0,1)

