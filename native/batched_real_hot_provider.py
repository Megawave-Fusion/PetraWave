"""Production routines selected from batched_real_hot_provider.py for the standalone distribution."""

import math

import numpy as np

from scipy.special import wofz

from factorized_full_hot_provider import FullModalHotProvider

from petram.phys.common import toric_dieltn as diel

from petram.phys.common.toric_ibw_eld import toric_ibw_eld_surface

def broaden(npar, thermal, qtorkz):
    amp = np.abs(npar)
    inverse = 1.0 / (np.maximum(amp, diel.ANPAR_MIN) * thermal)
    if qtorkz == 0:
        return inverse
    result = np.empty_like(inverse)
    nz = amp != 0
    gamma = inverse[nz]*qtorkz/amp[nz]
    result[nz] = inverse[nz]*(2.0/(np.sqrt(1+4*gamma)+1))
    result[~nz] = 1.0/np.sqrt(qtorkz*thermal)
    return result


def ion_response(x0, denominator):
    arg = x0*denominator
    far = np.abs(arg) > diel.X_Z_ASYM
    result = np.empty_like(arg, dtype=complex)
    result[far] = 1.0/np.broadcast_to(denominator,arg.shape)[far]
    result[~far] = -x0[~far]*(1j*np.sqrt(np.pi)*wofz(arg[~far].astype(complex)))
    return result


def electron_response(x):
    near = x <= diel.X_Z_ASYM
    z = 1j*np.sqrt(np.pi)*wofz(x[near].astype(complex))
    cf, cd = (np.ones(x.shape,complex) for _ in range(2))
    cf[near] = -x[near]*z
    cd[near] = x[near]**2*(-2*(1+x[near]*z))
    return cf, cd


class BatchedRealHotProvider(FullModalHotProvider):
    def coefficient_arrays_at_psi(self, psi):
        geom = self.geometry_arrays_at_psi(psi)
        profiles = self.profiles_at_psi(psi)
        qtor = self.toroidal_qtorkz_at_psi(psi)
        akn = np.array([m.akparn for m in geom['metrics']])
        akm = np.array([m.akparm for m in geom['metrics']])
        npar = akn + self.modes[:,None]*akm
        if np.iscomplexobj(npar):
            return super().coefficient_arrays_at_psi(psi)
        bmag = np.array([self.magnetic_field_t(psi,t) for t in self.theta_nodes])
        ne = profiles.electron_density_m3 / 1e19
        te = profiles.electron_temperature_ev / 1e3
        wp = 4e13*np.pi*diel.TORIC_ELCHAR_STATC**2/(diel.TORIC_ELMASS_G*self.omega**2)
        wc = 1e4*diel.TORIC_ELCHAR_STATC/(diel.TORIC_ELMASS_G*diel.TORIC_VLIGHT_CM_S*self.omega)
        beta = wp/(diel.TORIC_ELMCSQ_KEV*wc**2)
        be = beta*ne*te/(bmag*bmag)
        zce = wc*bmag
        cf, cd = electron_response(1/(np.maximum(np.abs(npar),diel.ANPAR_MIN)*np.sqrt(2*te/diel.TORIC_ELMCSQ_KEV)))
        def grid(v):
            return np.broadcast_to(v,npar.shape).astype(complex)
        result = dict(epsilon_R=grid(1-wp*ne/(1-zce)),epsilon_L=grid(1-wp*ne/(1+zce)),
                      epsilon_P=1-wp*ne*cd, rho=grid(be/(1-2*zce)),lambda_i=grid(be/(1+2*zce)),
                      clbe=be*cf,cxie=be*zce*cd,tnpar=grid(npar),akparn=grid(akn),akparm=grid(akm),
                      celdbw=grid(0),ezvacf=grid(0))
        first, second = [], []
        ions = zip(profiles.ion_masses_kg,profiles.ion_charges_e,profiles.ion_temperatures_ev,profiles.ion_densities_m3)
        for j,(mass,charge,temp,density) in enumerate(ions):
            am = mass*1e3/diel.TORIC_PTMASS_G
            ti, ni = temp/1e3, density/1e19
            zci = charge*(diel.TORIC_ELMASS_G*wc/diel.TORIC_PTMASS_G)*bmag/am
            pi2 = charge**2*(diel.TORIC_ELMASS_G*wp/diel.TORIC_PTMASS_G)*ni/am
            bi = beta*ni*ti/(bmag*bmag)
            vt = np.sqrt((diel.TORIC_ELMASS_G*(2/diel.TORIC_ELMCSQ_KEV)/diel.TORIC_PTMASS_G)*ti/am)
            first.append(ion_response(broaden(npar,vt,qtor[j,0]),1-zci))
            second.append(ion_response(broaden(npar,vt,qtor[j,1]),1-2*zci))
            result['epsilon_R'] -= pi2/(1+zci)
            result['epsilon_L'] -= pi2*first[-1]
            result['rho'] += bi/(1+2*zci)
            result['lambda_i'] += bi*second[-1]
            result['clbe'] += bi
        if self.ibw_eld_requested:
            species = self._ibw_species_state(psi,profiles)
            xcyc = np.stack([broaden(npar,v,qtor[j,0])*(1-species['zci'][j])
                             for j,v in enumerate(species['vti'])],axis=1)
            f1,f2 = np.stack(first,axis=1),np.stack(second,axis=1)
            ibw = {k:v for k,v in species.items() if k!='vti'}
            for i in range(len(self.modes)):
                result['celdbw'][i],_ = toric_ibw_eld_surface(
                    nparallel=npar[i],epsilon_r=result['epsilon_R'][i],epsilon_l=result['epsilon_L'][i],
                    epsilon_p=result['epsilon_P'][i],rho=result['rho'][i],lambda_i=result['lambda_i'][i],
                    lambda_e=result['clbe'][i],xi_e=result['cxie'][i],czi_fundamental=f1[i],
                    czi_second=f2[i],xcyc_fundamental=xcyc[i],**ibw)
        if int(self.values.get('iezvac',0)) and psi > 0.975:
            arg = 0.5*((1-0.975)/(psi-0.975)-1)
            outward = (psi-0.975)/(1-0.975)
            result['ezvacf'][:] = -1e12*outward*outward*math.exp(-arg*arg)
        return result

