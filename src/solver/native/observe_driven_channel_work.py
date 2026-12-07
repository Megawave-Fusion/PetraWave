"""Production routines selected from observe_driven_channel_work.py for the standalone distribution."""

import numpy as np

CHANNELS = ('zero_order','flr','ttmp','mixed_electron')


def radial_rule(a,b,order):
    x,w=np.polynomial.legendre.leggauss(order)
    return zip(a+(b-a)*(1+x)/2,(b-a)*w/2)

