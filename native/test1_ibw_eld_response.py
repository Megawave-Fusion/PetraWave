"""Production routines selected from test1_ibw_eld_response.py for the standalone distribution."""

import numpy as np

from independent_analytic_hot_provider import TORIC_ELMASS_G, toric_tbroic_x0, toric_ibw_eld_surface

from test1_constitutive_inputs import PROTON_MASS_KG, TORIC_ELCHAR_STATC, TORIC_PTMASS_G

def ibw_surface(material,rho,mode):
    table,broad,npar,(B,p,coeff)=material.surface(rho,mode,with_kinetic_state=True)
    am=p['ion_masses_kg']/PROTON_MASS_KG
    # Dimensionless inputs use TORIC's frozen constants for this code comparison.
    xh=4*np.pi*1e13*TORIC_ELCHAR_STATC**2/(TORIC_PTMASS_G*material.omega**2)
    vti=np.sqrt(TORIC_ELMASS_G*(2/511)/TORIC_PTMASS_G*p['ion_temperatures_ev']/(1e3*am))
    zci=material.cycratio[:,None]*B
    qlbd=.5*(vti[:,None]/zci)**2
    xcyc=np.empty_like(zci)
    for i in range(len(am)):
        for j,n in enumerate(npar):
            base=1/(max(abs(n),1e-9)*vti[i])
            width=toric_tbroic_x0(base,n_parallel=n,thermal_speed=vti[i],qtorkz=broad[i,0])
            xcyc[i,j]=width.real*(1-zci[i,j])
    # TEST1 D and H share the measured central temperature, while charge and mass differ.
    center=np.array([material.profiles[k].coefficients[0,0] for k in ('TD_eV','TH_eV')])
    R,L,P,fr,li,le,xe=table.T
    correction,diagnostic=toric_ibw_eld_surface(nparallel=npar,epsilon_r=R,epsilon_l=L,epsilon_p=P,
        rho=fr,lambda_i=li,lambda_e=le,xi_e=xe,qlbd=qlbd,homcy=1/zci,zci=zci,
        omega_pi2=xh*p['ion_charges_e']**2*p['ion_densities_m3']/(1e19*am),
        czi_fundamental=np.array([v.czi_fundamental for v in coeff]).T,
        czi_second=np.array([v.czi_second_harmonic for v in coeff]).T,
        xcyc_fundamental=xcyc,largest_larmor_species=int(np.argmax(am*center/p['ion_charges_e']**2)),
        lowest_cyclotron_species=int(np.argmin(material.cycratio)),
        hydrogen_plasma_ratio=xh*p['electron_density_m3']/1e19,up_down_symmetric=False)
    return table,correction,diagnostic

