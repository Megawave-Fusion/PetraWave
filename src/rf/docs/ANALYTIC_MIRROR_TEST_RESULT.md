# Analytic mirror-plasma test result

The test uses

\[
\psi(R,Z)=\frac{B_0R^2}{2}\left(1+aZ^2/L^2\right),
\]

with `B0=0.5 T`, `a=0.8`, `L=1`, and derives `B_R,B_Z` analytically.  The
density is Gaussian in R-Z and the temperature is a positive linear profile.
The local parallel index is also allowed to vary with R and has a small
imaginary part.

Run command:

```bash
python tools/run_analytic_mirror_test.py
```

The WSL parallel-MFEM run completed successfully:

| quantity | result |
|---|---:|
| analytic `max(|div B|)` | 0 |
| B magnitude range | 0.5 – 0.6209669878504009 T |
| density range | `1.6879884148789907e17` – `6.003730411984044e18 m^-3` |
| local hot tensor norm range | `18702.21669845625` – `665423.966190472` |
| hot matrix nonzeros | 175 |
| FLR matrix nonzeros | 175 |
| hot+FLR matrix nonzeros | 175 |
| hot/FLR/combined matrices finite | true |

The analytic test uses the direct quadrature-point hot mass integrator and
smooth post-geometry FLR coefficient functions.  It is therefore a spatial
variation test, not a claim that the analytic proxy replaces the metric
table of a particular experimental mirror equilibrium.
