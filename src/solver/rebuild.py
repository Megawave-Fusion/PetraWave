"""Regenerate native FE operators from physical inputs and prescribed discretization."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from scipy import sparse
import mfem.ser as mfem
from run import ROOT, MATRIX_CASES as CASES, arrays

def save(path, **data):
    with path.with_suffix('.writing').open('wb') as stream:np.savez(stream,**data)
    path.with_suffix('.writing').replace(path)

def hd_provider(case):
    from batched_real_hot_provider import BatchedRealHotProvider
    from independent_analytic_input import parse_simple_namelist
    inp=ROOT/'cases'/case/'torica.inp'
    values=parse_simple_namelist(inp)
    nm=int(values['nmod'])
    modes=np.arange(-(nm//2),nm//2+1)
    return BatchedRealHotProvider(case=case,input_path=inp,modes=modes,ntheta=int(values['ntt']))

def hd_ring(g,left,right,mask,rule,corrected=False):
    from field_aligned_c0_trial import element_forms
    from audit_direct_order_six_physical_ring import direct_matrix
    from refine_p7_edge_angular_trial import curl_delta
    from solve_native_input_knot_annulus import equilibrated
    if mask.all():a=direct_matrix(g,left,right,rule[2])
    else:
        nodes,terms=element_forms(g,left,right,128,4,7,16,17)
        assert tuple(nodes[:2])==(0,1)
        a=np.zeros(next(iter(terms.values())).shape,np.clongdouble)
        for name in ('curl','zero_order','flr','ttmp','mixed_electron'):a+=terms.pop(name)
        g._modal_components_cache.clear()
        if mask.any():a+=curl_delta(g,left,right,mask,128,rule)[0]
    k=6*len(g.modes)
    b=np.asarray(a,complex)
    gain=-equilibrated(b[k:,k:])(b[k:,:k])
    data=dict(schur=b[:k,:k]+b[:k,k:]@gain,lift=gain)
    if corrected:
        from precise_trace import trace_correction
        data['delta']=trace_correction(a,gain,data['schur'])
    return data

def hd_boundary(g,case,mesh):
    from build_shaped_modal_vacuum import assemble, TORIC_C, build_input_only_toric_equivalent_source
    from build_regular_spin_core import disk_forms,condense
    from build_field_aligned_c0_boundaries import trace_map
    from build_native_input_driven_exterior import refined_columns
    case_dir=ROOT/'cases'/case
    settings=json.loads((case_dir/'vacuum.json').read_text())
    src=build_input_only_toric_equivalent_source(g,case,case_dir/'torica.inp',g.modes,source_ntt=256,mesh_theta_cells=128)
    radius=mesh['nodes'][0]
    P=trace_map(g,src.geometry,radius,128,24,True)[0]
    forms,_=disk_forms(g,radius,6,36)
    C,extend,_,_=condense(forms,P,6)
    del forms
    V=trace_map(g,src.geometry,1.,128,24,False)[0].astype(np.clongdouble)
    A,t,ant,_=assemble(src.geometry,g,settings['radial_degree'],settings['angular_quadrature'],settings['radial_factor'],
                       inner_only_antenna_band=True,jpw=True,first_cell_cuts=settings['first_cell_fractional_cuts'])
    J=1j*(2*np.pi*g.omega**3/(TORIC_C**2*g.jacobian_scale))*src.retained_coefficients
    rhs=np.zeros(A.shape[0],complex);rhs[ant]=J
    f=np.setdiff1d(np.arange(len(rhs)),t)
    x,err=refined_columns(A[f][:,f],np.column_stack((rhs[f],-A[f][:,t].toarray())))
    if err>=1e-8:raise ArithmeticError(('Vacuum columns',err))
    atf=A[t][:,f].astype(np.clongdouble)
    sheet=np.searchsorted(f,ant)
    np.testing.assert_array_equal(f[sheet],ant)
    return dict(C=C,extension=extend,V=V,S=A[t][:,t].toarray()+atf@x[:,1:],
                load=rhs[t]-atf@x[:,0],sheet_load=J,sheet0=x[sheet,0],sheetT=x[sheet,1:])

def native_geometry(case_dir,path):
    from prepare_test1_aug_inputs import read_equilibrium,surfaces
    from build_test1_native_domain import scalar,fitted_series
    deck=(case_dir/'torica.inp').read_text()
    rho,raw=read_equilibrium(case_dir/'equigs_19314')
    coef=fitted_series(rho,raw,int(scalar(deck,'intchb')))
    nt=int(scalar(deck,'ntt')); t=2*np.pi*np.arange(nt)/nt
    edge=surfaces(coef,nt)[-1]
    deriv=np.fft.ifft(np.fft.fft(edge,axis=0)*(1j*nt*np.fft.fftfreq(nt))[:,None],axis=0).real
    do,dt,di,db=[.01*scalar(deck,f'dist_plawall({i})') for i in range(1,5)]
    dist=(do+dt+di+db)/4+(do-di)/2*np.cos(t)+(do-dt+di-db)/4*np.cos(2*t)+(dt-db)/2*np.sin(t)
    normal=deriv[:,::-1]*[1,-1]/np.linalg.norm(deriv,axis=1)[:,None]
    axis=raw[:2,0]
    co=np.fft.rfft(edge+normal*dist[:,None]-axis,axis=0)
    co[(len(coef)-2)//4+1:]=0
    co[:,0]=co[:,0].real;co[:,1]=1j*co[:,1].imag
    wall=axis+np.fft.irfft(co,n=nt,axis=0)
    save(path,theta=t,edge=edge,wall=wall,antenna=edge+.01*scalar(deck,'dist_plaant')/do*(wall-edge),rho=rho,coeff_m=coef)

def test1_build(out,start,stop):
    from test1_constitutive_inputs import Test1ConstitutiveInputs
    from drive_test1_native_disk import integrate_cell,vacuum_faces
    from test1_vacuum_weak_operator import Test1Vacuum
    from test1_refined_angular_inputs import configure_material,configure_vacuum
    from test1_factored_axis_tangent import RegularAxisTangent
    from test1_discrete_hermite_core import DiscreteCore
    from test1_plasma_weak_operator import plasma_surface_blocks
    from assemble_test1_radial_plasma import basis_at
    from assemble_test1_converged_cells import composite
    from build_test1_native_domain import scalar
    case_dir=ROOT/'cases'/'TEST1'
    ann=np.array(json.loads((case_dir/'annulus.json').read_text()))
    inp=(case_dir/'torica.inp').read_bytes()
    with TemporaryDirectory() as tmp:
        p=Path(tmp); geom=p/'geometry.npz';native_geometry(case_dir,geom)
        import shutil
        for n in ('equigs_19314','profnt_19314a'):shutil.copyfile(case_dir/n,p/n)
        vac_inp=inp.replace(b'nptvac =  -1,',b'nptvac =  529,')
        if vac_inp==inp:raise ValueError('Unknown TEST1 vacuum deck')
        (p/'torica.inp').write_bytes(vac_inp)
        mat=Test1ConstitutiveInputs(case_dir);vac=Test1Vacuum(mat,p,geom)
    configure_material(mat,128);configure_vacuum(vac,mat)
    face,sheet=vacuum_faces(vac,32)
    vknots=1+face*vac.mesh.dpsvac
    family=mfem.H1_FECollection(3,1);fe=family.FiniteElementForGeometry(mfem.Geometry.SEGMENT)
    _,u=basis_at(fe,0.,1.)
    split=1/159; edge=ann[0,0]
    bridge=split+2.**np.arange(int(np.ceil(np.log2(edge*1272)))+1)/1272
    blend=np.r_[split,bridge[bridge<edge-1e-14],edge]
    pknots=np.r_[blend,ann[:,1]];npla=len(pknots)-1
    bulk=int(scalar(inp.decode(),'mxmvac'))//2
    cells=out/'elements';cells.mkdir(exist_ok=True)
    # Reserve every physical DOF in the production order even on a partial build.
    lookup={}
    jobs=list(zip(pknots[:-1],pknots[1:]))+list(zip(vknots[:-1],vknots[1:]))
    for j,(a,b) in enumerate(jobs):
        iv=j-npla
        keys=[]; rows=[]
        for k,ref in enumerate(u):
            if iv>=0:
                pos=(1-ref)*face[iv]+ref*face[iv+1]
                special=(0,sheet,face[-1]) if face[iv]<sheet else (0,face[-1])
                cutoff=15 if min(abs(pos-z) for z in special)<1-1e-12 else bulk
            for i,m in enumerate(range(-15,16)):
                if iv>=0 and abs(m)>cutoff:continue
                for c in range(3):
                    if iv==len(face)-2 and k==3 and c!=0:continue
                    if k in (0,3):
                        key=('face',j+int(k==3),c,m)
                        if iv>=0 and c==0 and k==0 and (iv==0 or face[iv]==sheet):key=('separate_normal',j,c,m)
                    else:key=('volume',j,k,c,m)
                    keys.append(lookup.setdefault(key,len(lookup)));rows.append(k*93+3*i+c)
        if not start<=j<stop:continue
        ix=np.unique(keys)
        t=sparse.coo_matrix((np.ones(len(keys)),(rows,np.searchsorted(ix,keys))),shape=(372,len(ix))).tocsr()
        save(cells/f'{j:03d}_map.npz',ix=ix,data=t.data,indices=t.indices,indptr=t.indptr,shape=t.shape)
        if iv>=0:parts=integrate_cell(vac.surface_terms,fe,a,b,6)[0]
        elif j<len(blend)-1:parts=integrate_cell(lambda r:plasma_surface_blocks(mat,r),fe,a,b,8)[0]
        else:parts=composite(mat,a,b,int(ann[j-len(blend)+1,2]))[0]
        np.savez_compressed(cells/f'{j:03d}.npz',**parts)
        print('TEST1 cell',j,flush=True)
    ids=np.array([lookup['face',npla+int(np.flatnonzero(face==sheet)[0]),1,m] for m in range(-15,16)])
    rhs=np.zeros(len(lookup),complex);rhs[ids]=vac.source['rhs_eta']
    save(out/'domain.npz',rhs=rhs,sheet_ids=ids,npla=npla,plasma_knots=pknots,vacuum_knots=vknots,radial_abscissae=u)
    if start==0:
        core=DiscreteCore(mat,1272,fe,blend[1]-blend[0],axis='stock',first_cell_parts=2**24,dyadic=True,
                          axis_phase=RegularAxisTangent(mat,case_dir).phase)
        save(out/'core_operator.npz',**{k:getattr(core,k) for k in ('rows','grid','edge','trace','natural','matrix','gains')})

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('case',choices=CASES);ap.add_argument('output',type=Path)
    ap.add_argument('--part',choices=['all','rings','boundary'],default='all')
    ap.add_argument('--first',type=int,default=0);ap.add_argument('--stop',type=int,default=1000000)
    args=ap.parse_args()
    if not 0<=args.first<args.stop:ap.error('Invalid element range')
    out=args.output.resolve()
    if ROOT==out or ROOT in out.parents:ap.error('Choose a scratch directory outside the released package.')
    out.mkdir(exist_ok=True,parents=True)
    if args.case=='TEST1':
        if args.part!='all':ap.error('For TEST1 use --first and --stop to choose cells.')
        test1_build(out,args.first,args.stop);return
    case=args.case;mesh=arrays(ROOT/'cases'/case/'mesh.npz');g=hd_provider(case)
    if args.part in ('boundary','all'):save(out/'boundaries.npz',**hd_boundary(g,case,mesh))
    if args.part in ('rings','all'):
        from refine_p7_edge_angular_trial import angular_change
        rule=angular_change(g.modes,128)
        np.testing.assert_allclose(rule[2],mesh['mode_factors'],atol=2e-13,rtol=0)
        cells=out/'elements';cells.mkdir(exist_ok=True)
        for j in range(args.first,min(args.stop,len(mesh['masks']))):
            term=hd_ring(g,*mesh['nodes'][j:j+2],mesh['masks'][j],rule,case=='HD07_N12')
            if 'delta' in term:
                extra=out/'trace_correction';extra.mkdir(exist_ok=True)
                save(extra/f'{j:04d}.npz',delta=term.pop('delta'))
            save(cells/f'{j:04d}.npz',**term)
            print(case,'cell',j,flush=True)
if __name__=='__main__':main()

