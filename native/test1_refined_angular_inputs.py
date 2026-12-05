"""Production routines selected from test1_refined_angular_inputs.py for the standalone distribution."""

import numpy as np

from scipy.signal import resample

def configure_material(material, count):
    if count not in (64, 128, 256):
        raise ValueError(count)
    material.theta = np.arange(count) * (2*np.pi/count)
    material.radii = np.array([[material.tangent_radius(h*r) for h in (1, 2)]
                               for r in material.cycratio])
    return material


def configure_vacuum(vacuum, material):
    # Both bounding surfaces are finite Fourier series generated from the native
    # equilibrium. Retain the sheet RHS constructed on the original 64 angles.
    count = len(material.theta)
    initial = len(vacuum.theta)
    if initial != 64 or count % initial:
        raise ValueError((initial, count))
    wall = vacuum.edge + vacuum.offset
    for surface in (vacuum.edge, wall):
        if np.linalg.norm(np.fft.rfft(surface, axis=0)[-2:]) > 1e-11:
            raise ArithmeticError('Unresolved boundary shape')
    edge = resample(vacuum.edge, count, axis=0)
    wall = resample(wall, count, axis=0)
    np.testing.assert_allclose(edge, material.magnet.geometry.sample([1.],material.theta)[0][0],
                               rtol=0, atol=3e-13)
    np.testing.assert_allclose(wall[::count//initial], vacuum.edge+vacuum.offset, rtol=0, atol=3e-13)
    vacuum.theta = material.theta
    vacuum.edge, vacuum.offset = edge, wall-edge
    _, frame = material.magnet.sample([1.], material.theta)
    vacuum.s, vacuum.c = -frame[0,:,1,1], frame[0,:,2,1]
    _, (_, angle) = material.magnet.frame_partials([1.], material.theta)
    vacuum.pitch_theta = angle[0]

