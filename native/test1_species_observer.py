"""Production routines selected from test1_species_observer.py for the standalone distribution."""

import numpy as np

from drive_test1_native_disk import M

from independent_analytic_hot_provider import TORIC_ELMASS_G

from test1_constitutive_inputs import PROTON_MASS_KG, TORIC_ELCHAR_STATC, TORIC_LIGHT_SPEED_M_S, TORIC_PTMASS_G, TORIC_VLIGHT_CM_S, Test1ConstitutiveInputs

from test1_ibw_eld_response import ibw_surface

from test1_plasma_weak_operator import surface_geometry

class SpeciesMaterial(Test1ConstitutiveInputs):
    """Keep the per-species kinetic values from the same call that produces the IBW damping."""
    def surface(self, rho, mode, *, with_kinetic_state=False):
        data = super().surface(rho,mode,with_kinetic_state=with_kinetic_state)
        if with_kinetic_state:
            self.last_state = data[3]
        return data


class HeatingSurface:
    def __init__(self, material, rho, *, all_ions=False):
        self.all_ions = all_ions
        self.ctj,curl,_,kn,km = surface_geometry(material,rho)
        self.axial_curl = curl[:,2]
        self.kpar = kn + M[:,None]*km
        self.phase = np.exp(1j*M[:,None]*material.theta)
        xpe = 4e13*np.pi*TORIC_ELCHAR_STATC**2/(TORIC_ELMASS_G*material.omega**2)
        xce = 1e4*TORIC_ELCHAR_STATC/(TORIC_ELMASS_G*TORIC_VLIGHT_CM_S*material.omega)
        xbeta = xpe/(511.*xce**2)
        coefficients = []
        for mode in M:
            table,ibw,_ = ibw_surface(material,rho,mode)
            B,p,kin = material.last_state
            ion_density = p['ion_densities_m3']/1e19
            ion_mass = p['ion_masses_kg']/PROTON_MASS_KG
            ompi2 = xpe*TORIC_ELMASS_G/TORIC_PTMASS_G*ion_density*p['ion_charges_e']**2/ion_mass
            beta_D = xbeta*ion_density[0]*(p['ion_temperatures_ev'][0]/1e3)/B**2
            h1 = -ompi2[1]*np.array([v.czi_fundamental[1].imag for v in kin])
            d2 = beta_D*np.array([v.czi_second_harmonic[0].imag for v in kin])
            row=[h1,d2,table[:,2].imag,table[:,5].imag,table[:,6].imag,ibw.imag]
            if all_ions:
                beta_H=xbeta*ion_density[1]*(p['ion_temperatures_ev'][1]/1e3)/B**2
                row.extend([-ompi2[0]*np.array([v.czi_fundamental[0].imag for v in kin]),
                            beta_H*np.array([v.czi_second_harmonic[1].imag for v in kin])])
            coefficients.append(row)
        tables=np.transpose(coefficients,(1,0,2))
        self.h1,self.d2,self.eld,self.ttmp,self.mixed,self.ibw=tables[:6]
        if all_ions:
            self.d1,self.h2=tables[6:]
        self.scale = 4e-7*np.pi*TORIC_LIGHT_SPEED_M_S/(2*material.length**3)

    def __call__(self, electric, slope):
        """Positive-toroidal-mode convention and TORIC raw 1-kA field units, output MW/m³."""
        if electric.shape!=(len(M),3) or slope.shape!=electric.shape:
            raise ValueError('Expected all three physical components for every poloidal mode')
        def correlate(test,trial,coefficient):
            return np.real(test.sum(axis=0).conj()*(coefficient*trial).sum(axis=0))
        ep = (electric[:,0]+1j*electric[:,1])[:,None]*self.phase
        parallel = electric[:,2,None]*self.phase
        curl = self.axial_curl
        bpar = (np.einsum('tv,mv->mt',curl[...,0],electric) +
                M[:,None]*np.einsum('tv,mv->mt',curl[...,1],electric) +
                np.einsum('tv,mv->mt',curl[...,2],slope))*self.phase
        gradients = []
        for s,sign in enumerate((1,-1)):
            circular = (electric[:,0]+sign*1j*electric[:,1])[:,None]
            derivative = (slope[:,0]+sign*1j*slope[:,1])[:,None]
            ctj = self.ctj[:,s]
            gradients.append(((ctj[:,0]+M[:,None]*ctj[:,1])*circular+ctj[:,2]*derivative)*self.phase)
        kE = self.kpar*parallel
        fw = (correlate(parallel,parallel,self.eld)-2*correlate(bpar,bpar,self.ttmp)
              -correlate(bpar,kE,self.mixed)-correlate(kE,bpar,self.mixed))
        ibw = -.5*sum(correlate(h,h,self.ibw) for h in gradients)
        a = self.scale*np.stack([.5*correlate(ep,ep,self.h1),
                -.5*correlate(gradients[0],gradients[0],self.d2),fw,ibw],axis=-1)
        total=a.sum(axis=1)
        if self.all_ions:
            d1=self.scale*.5*correlate(ep,ep,self.d1)
            h2=-self.scale*.5*correlate(gradients[0],gradients[0],self.h2)
            return np.column_stack((a,total+d1+h2,d1,h2))
        return np.column_stack((a,total))

