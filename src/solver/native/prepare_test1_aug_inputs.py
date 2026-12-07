"""Production routines selected from prepare_test1_aug_inputs.py for the standalone distribution."""

import numpy as np

def read_equilibrium(path):
    blocks = {}
    for line in path.read_text().splitlines():
        s = line.strip()
        if s and s[0].isalpha():
            label = s
            blocks[label] = []
        elif s:
            blocks[label].extend(map(float, s.split()))
    rho = np.array(blocks["Radial mesh"])
    nm, = map(int, blocks["Number of poloidal modes"])
    nr, = map(int, blocks["Number of radial mesh points"])
    co = np.array(blocks["Fourier equilibrium coefficients"]).reshape(2 + 4 * nm, nr)
    if len(rho) != nr or rho[0] != 0 or rho[-1] != 1 or not np.all(np.diff(rho) > 0):
        raise ValueError("Invalid equilibrium radius")
    return rho, co


def surfaces(co, ntheta):
    theta = np.arange(ntheta) * (2*np.pi / ntheta)
    m = np.arange(1, 1 + (len(co)-2)//4)[:, None]
    c, s = np.cos(m*theta), np.sin(m*theta)
    r = co[0, :, None] + co[2::4].T @ c + co[4::4].T @ s
    z = co[1, :, None] + co[3::4].T @ s + co[5::4].T @ c
    return np.stack((r,z), axis=-1)


def profile_data(path):
    lines = path.read_text().splitlines()
    header = lines[0].split()
    if header != ["Profiles","201","2","1","1","1"] or [v.split() for v in lines[1:3]] != [["2","1"],["1","1"]]:
        raise ValueError("Unexpected species or profile format")
    labels, rows = [], []
    for line in lines[3:]:
        if line.strip() and line.strip()[0].isalpha():
            labels.append(line.strip())
            rows.append([])
        else:
            rows[-1].extend(map(float,line.split()))
    if labels != ["mesh","n_e","T_e","n_i","T_i","n_i","T_i"]:
        raise ValueError("Unexpected profile fields")
    rho, ne, te, _, td, nh, th = np.asarray(rows)
    # Test1 uses mainsp=1, Z_D=Z_H=1. TORIC enforces quasineutrality for D.
    profiles = dict(rho_pol=rho, ne_m3=ne*1e6, nH_m3=nh*1e6, nD_m3=(ne-nh)*1e6,
                    Te_eV=te*1e3, TD_eV=td*1e3, TH_eV=th*1e3)
    if len(rho)!=201 or rho[0]!=0 or rho[-1]!=1 or not np.all(np.diff(rho)>0):
        raise ValueError("Invalid profile radius")
    if not all(np.all(np.isfinite(v) & (v>0)) for k,v in profiles.items() if k!="rho_pol"):
        raise ValueError("Invalid profiles")
    return profiles

