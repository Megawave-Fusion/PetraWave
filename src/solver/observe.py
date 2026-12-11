"""Recover spatial power from a newly solved field on the report observation grid."""
import argparse
import multiprocessing as mp
import numpy as np
from run import ROOT, CASES, arrays
from pathlib import Path

def initialize(case, output):
    global grid, state, provider, projection4, species_field
    grid = arrays(ROOT/'cases'/case/'observation_grid.npz')
    state = arrays(output/'electric.npz')
    if case == 'TEST1':
        from test1_species_observer import SpeciesMaterial
        from test1_refined_angular_inputs import configure_material
        from compare_test1_independent_drive import NativeCubic
        provider = configure_material(SpeciesMaterial(ROOT/'cases'/case),128)
        species_field = NativeCubic(state['plasma_knots'], state['radial_abscissae'], state['plasma_raw'])
    else:
        from rebuild import hd_provider
        from observe_field_aligned_c0_power import projection
        provider = hd_provider(case)
        projection4 = projection(provider.modes,128,4)
        np.testing.assert_allclose(grid['edges'],np.r_[0.,state['nodes']],rtol=0,atol=1e-12)

def hd_shell(i):
    from observe_field_aligned_c0_power import ring_points, radial_rule, state as local_state
    from observe_free_angular_edge_power import signed_work
    from build_regular_spin_core import radial, local_map
    g = provider
    def states():
        if i == 0:
            h = state['nodes'][0]
            for r,w in radial_rule(0.,h,36):
                yield r,w,local_map(g,r,*radial(g.modes,r/h,h,6))@state['core_coefficients']
        else:
            spec = dict(radii=state['nodes'][i-1:i+1],qradial=17,radial_order=7)
            for r,w,L,D in ring_points(spec):
                yield r,w,local_state(state['coefficients'][i-1],L,D,projection4)
    work = sum(w*signed_work(g,r,np.asarray(u,complex).reshape(-1,1))[0] for r,w,u in states())
    density = work/(len(g.theta_nodes)*grid['volume'][i])
    return np.vstack((density,density.sum(axis=0)))

def test1_shell(i):
    from compare_test1_dyadic_species import rule
    from test1_species_observer import HeatingSurface
    a,b = grid['edges'][i:i+2]
    panels = grid['panels']
    selection = (panels>=a-1e-15*abs(a)) & (panels<=b+1e-15*abs(b))
    edges = panels[selection]
    if len(edges)<2 or not np.allclose(edges[[0,-1]],[a,b],rtol=1e-14,atol=0):
        raise ValueError(('Shell edges',i))
    r,w = rule(edges,6)
    theta = provider.theta
    points = r.ravel()
    dv = provider.magnet.geometry.sample(points,theta)[4]*w.ravel()[:,None]*(2*np.pi)**2/len(theta)
    work = np.zeros((len(theta),7))
    for x,v in zip(points,dv):
        response = HeatingSurface(provider,x,all_ions=True)
        work += v[:,None]*response(species_field([x])[0],species_field([x],1)[0])
    return (work/grid['volume'][i,:,None]).T

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('case',choices=CASES)
    p.add_argument('output',type=Path,help='Directory of the newly solved electric.npz')
    p.add_argument('--shell',type=int,action='append',help='Zero-based shell; defaults to all shells')
    p.add_argument('--jobs',type=int,default=1)
    args=p.parse_args()
    import json
    if json.loads((args.output/'solve.json').read_text())['case']!=args.case:p.error('Field belongs to a different case')
    if args.case=='D3_N8':
        if args.shell is not None or args.jobs!=1:
            p.error('D3_N8 evaluates all native surfaces in one process.')
        from d3.observe_d3 import native_audit
        native_audit(args.output,args.output/'heating',256)
        return
    with np.load(ROOT/'cases'/args.case/'observation_grid.npz') as g:
        n=len(g['edges'])-1
        s=sorted(set(args.shell)) if args.shell else list(range(n))
        if not s or s[0]<0 or s[-1]>=n or args.jobs<1:p.error('Invalid shell or worker count')
        volume=g['volume'][s]
    path=args.output/('power.npz' if len(s)==n else 'power_shell_'+'_'.join(map(str,s))+'.npz')
    if path.exists():p.error('Output already exists: '+str(path))
    worker=test1_shell if args.case=='TEST1' else hd_shell
    def collect(rows):
        answer=[]
        for i,row in enumerate(rows,1):
            answer.append(row)
            if i==len(s) or i%20==0:
                print(f'{args.case}: {i}/{len(s)} power shells',flush=True)
        return answer
    if args.jobs==1:
        initialize(args.case,args.output)
        data=collect(map(worker,s))
    else:
        with mp.get_context('spawn').Pool(args.jobs,initializer=initialize,initargs=(args.case,args.output)) as pool:
            data=collect(pool.imap(worker,s,chunksize=1))
    channels=(['H_fundamental','D_second','electron_FW','electron_IBW','total','D_fundamental','H_second']
              if args.case=='TEST1' else ['zero_order','flr','ttmp','mixed_electron','total'])
    values=np.asarray(data)
    if not np.isfinite(values).all():raise ArithmeticError('Nonfinite power')
    np.savez_compressed(path,density=values,shells=s,volume=volume,channels=channels,
                        units='MW/m3 at 1 kA' if args.case=='TEST1' else 'W/m3 at 1 A')
    print(path)

if __name__=='__main__':main()

