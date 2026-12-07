"""Production routines selected from factorized_full_hot_provider.py for the standalone distribution."""

import numpy as np

from independent_analytic_hot_provider import IndependentAnalyticHotProvider

from petram.phys.common.toric_poloidal_hot import toric_flr_modal_matrix, toric_local_dielectric, toric_radial_state_embedding

from petram.phys.common.toric_ttmp_weak_form import toric_channel_matrices_to_dense, toric_mixed_electron_channel_matrices, toric_ttmp_channel_matrices

def full_components(theta,modes,inputs):
    nt=len(theta)
    nm=len(modes)
    if not np.allclose(theta,2*np.pi*np.arange(nt)/nt,rtol=0,atol=2e-14) or nt<2*nm:
        raise ValueError('Expected the resolved equispaced physical angle grid')
    measure=inputs['coefficient_measure']
    cn,cm=inputs['akparn'],inputs['akparm']
    if not (np.array_equal(cn,np.broadcast_to(cn[:1],cn.shape))
            and np.array_equal(cm,np.broadcast_to(cm[:1],cm.shape))):
        raise ValueError('Parallel geometry coefficients depend on the trial mode')
    embeddings=np.stack([toric_radial_state_embedding(m) for m in modes])
    dielectrics=[toric_local_dielectric(*row) for row in np.eye(3)]
    ttmp=np.stack([toric_channel_matrices_to_dense(toric_ttmp_channel_matrices(C,1.,J))
                   for C,J in zip(inputs['corote'],measure)])
    mixed=np.stack([toric_channel_matrices_to_dense(toric_mixed_electron_channel_matrices(C,1.,kn,km,J))
                    for C,kn,km,J in zip(inputs['corote'],cn[0],cm[0],measure)])
    comp={name:np.zeros((nm,6,nm,6),complex) for name in ('zero_order','ttmp','mixed_electron')}
    for j,m in enumerate(modes):
        harmonics=(modes-m)%nt
        # Only field values enter the three-by-three dielectric block.
        dielectric=sum(inputs[name][j,:,None,None]*template for name,template in
                       zip(('epsilon_R','epsilon_L','epsilon_P'),dielectrics))
        comp['zero_order'][:,::2,j,::2]=(np.fft.fft(-measure[:,None,None]*dielectric,axis=0)/nt)[harmonics]
        for name,template,coeff in (('ttmp',ttmp,inputs['clbe']),('mixed_electron',mixed,inputs['cxie'])):
            fourier=np.fft.fft(coeff[j,:,None,None]*template,axis=0)/nt
            comp[name][:,:,j,:]=(embeddings.conj().transpose(0,2,1)@fourier[harmonics])@embeddings[j]
    comp['flr']=toric_flr_modal_matrix(theta,modes,**{k:inputs[k] for k in
                                      ('raw_ctj','lambda_i','rho','celdbw','coefficient_measure')})
    comp['total']=sum(comp[k] for k in ('zero_order','flr','ttmp','mixed_electron'))
    return comp


class FullModalHotProvider(IndependentAnalyticHotProvider):
    def modal_components_at_psi(self,psi):
        key=float(psi)
        if key in self._modal_components_cache:
            self._modal_components_cache_hits+=1
            return self._modal_components_cache[key]
        self._modal_components_cache_misses+=1
        inputs=self._modal_reconstruction_inputs_at_psi(psi)
        components=full_components(self.theta_nodes,self.modes,inputs)
        self._modal_components_cache[key]=components
        return components

