"""Production routines selected from test1_constitutive_inputs.py for the standalone distribution."""

from pathlib import Path

import numpy as np

from scipy.optimize import brentq

from build_test1_native_domain import scalar

from independent_analytic_hot_provider import PROTON_MASS_KG, TORIC_ELCHAR_STATC, TORIC_LIGHT_SPEED_M_S, TORIC_PTMASS_G, TORIC_VLIGHT_CM_S, _ToricUniformSpline, toric_dieltn_coefficients

from prepare_test1_aug_inputs import profile_data

from test1_equilibrium_magnetic_field import Test1MagneticField

class Test1ConstitutiveInputs:
    def __init__(self, directory):
        directory=Path(directory)
        deck=directory/'torica.inp'
        text=deck.read_text()
        expected={'idprof':1,'iqtor':1,'icoll':0,'iflr':1,'igsmhd':1,'ibweld':1,'ntt':64,'nmod':31}
        if any(scalar(text,k)!=v for k,v in expected.items()):
            raise ValueError('Not the original TEST1 collisionless FLR deck')
        self.magnet=Test1MagneticField(deck,directory/'equigs_19314')
        self.omega=2*np.pi*scalar(text,'freqcy')
        self.length=TORIC_LIGHT_SPEED_M_S/self.omega
        self.nphi=int(scalar(text,'nphi'))
        self.theta=np.arange(64)*2*np.pi/64
        data=profile_data(directory/'profnt_19314a')
        self.grid=data.pop('rho_pol')
        self.step=1/(len(self.grid)-1)
        if np.max(abs(np.diff(self.grid)-self.step))>1e-5:
            raise ValueError('Requires nonuniform profile regridding')
        self.profiles={k:_ToricUniformSpline(v,self.step,zero_axis_slope=True) for k,v in data.items()}
        omega_p=1e4*TORIC_ELCHAR_STATC/(TORIC_PTMASS_G*TORIC_VLIGHT_CM_S)
        self.cycratio=omega_p/(self.omega*np.array([2.,1.]))
        self.radii=np.array([[self.tangent_radius(h*x) for h in (1,2)] for x in self.cycratio])

    def tangent_radius(self, ratio):
        def field(rho):
            return self.magnet.sample([rho],self.theta)[0][0]
        for idx in (np.argmax,np.argmin):
            def residual(rho):
                b=field(rho)
                return ratio*b[idx(b)]-1
            # Use a positive radius for the shaped coordinate limit at the magnetic axis.
            if residual(1e-7)*residual(1.) < 0:
                root=brentq(residual,1e-7,1.,xtol=5e-15)
                j=idx(field(root))
                return self.magnet.geometry.sample([root],self.theta[j:j+1])[0][0,0,0]
        return ratio*self.magnet.axis_field_input*self.magnet.geometry.axis[0]

    def plasma(self,rho):
        if not 0<rho<=1:
            raise ValueError('Radius outside the positive-radius plasma')
        i=min(int(np.floor(rho/self.step)),len(self.grid)-1)
        h=rho-self.grid[i]
        def interpolate(key):
            a,b,c,d=self.profiles[key].coefficients[i]
            return a+h*(b+h*(c/2+h*d/6))
        ions=np.array([interpolate('nD_m3'),interpolate('nH_m3')])
        ne=interpolate('ne_m3')
        if abs(ions.sum()/ne-1)>1e-12:
            raise ValueError('Density neutrality')
        return dict(electron_density_m3=max(ne,1e16),electron_temperature_ev=max(interpolate('Te_eV'),5),
                    ion_densities_m3=ions,ion_temperatures_ev=np.maximum([interpolate('TD_eV'),interpolate('TH_eV')],5.),
                    ion_masses_kg=PROTON_MASS_KG*np.array([2.,1.]),ion_charges_e=np.ones(2))

    def surface(self,rho,mode,*,with_kinetic_state=False):
        rz,_,dt,*_=self.magnet.geometry.sample([rho],self.theta)
        mag,frame=self.magnet.sample([rho],self.theta)
        radii=rz[0,:,0]
        b=mag[0]
        sinq=-frame[0,:,1,1]
        cosq=frame[0,:,2,1]
        npar=self.length*(self.nphi*cosq/radii+mode*sinq/np.linalg.norm(dt[0],axis=-1))
        broad=np.empty((2,2))
        mid=len(radii)//2
        for i,ratio in enumerate(self.cycratio):
            for j,radius in enumerate(self.radii[i]):
                nth=0
                if radii[mid]<radius<radii[0]:
                    lo,hi=0,mid
                    while hi-lo>1:
                        m=(hi+lo)//2
                        if ratio*b[m]<=1/(j+1):
                            lo=m
                        else:
                            hi=m
                    nth=lo
                broad[i,j]=abs(sinq[nth])*max(abs(np.sin(self.theta[nth])),.05)*self.length/(2*radius)
        plasma=self.plasma(rho)
        coeff=[toric_dieltn_coefficients(omega=self.omega,B=[0,0,value],n_parallel=n,
                    **plasma,include_flr=True,production_constants=True,toroidal_qtorkz=broad)
               for value,n in zip(b,npar)]
        tables=np.array([[v.R,v.L,v.P,v.flr.rho,v.flr.lambda_i,v.flr.lambda_e,v.flr.xi_e] for v in coeff])
        if with_kinetic_state:
            return tables,broad,npar,(b,plasma,coeff)
        return tables,broad,npar

