# Uniform plasma regression result

Run date: 2026-08-18

The test uses a constant collisionless Maxwellian plasma on an 8-element
rectangular R-Z mesh:

- `B = (0, 0, 0.5) T`
- `n_e = n_i = 1e19 m^-3`
- `T_e = T_i = 100 eV`
- deuterium ion mass and unit charge
- complex local `n_parallel = 2 + 0.15i`

The WSL parallel-MFEM run completed successfully.  The important checks were:

| quantity | result |
|---|---:|
| cold tensor finite | true |
| local hot tensor finite | true |
| uniform response error between two mesh points | 0 |
| hot-minus-cold R-Z tensor norm | 2290.915270785336 |
| cold ND matrix nonzeros | 70 |
| hot ND matrix nonzeros | 70 |
| FLR ND matrix nonzeros | 54 |
| FLR H1-phi matrix nonzeros | 91 |
| FLR ND/H1-phi mixed nonzeros | 108 |
| FLR H1-phi/ND mixed nonzeros | 108 |
| combined hot+FLR matrix finite | true |
| native `copflr` block finite | true |

The FLR coefficients in this regression use a constant post-geometry `ctj`
proxy.  A physical mirror case must replace that proxy with the metric-derived
data carried by `MirrorToricFLRPoint`.
