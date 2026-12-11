"""Solve a PetraWave benchmark at its prescribed antenna current."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from scipy import sparse
from scipy.interpolate import CubicHermiteSpline

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'native'))
__version__ = '1.1'
MATRIX_CASES=('HD28_N8','HD07_N12','TEST1')
CASES=(*MATRIX_CASES,'D3_N8')

def arrays(p):
    with np.load(p,allow_pickle=False) as data:
        return {k:data[k] for k in data}

def norm(v):
    return float(np.linalg.norm(v))

def hd(case, data, out):
    from drive_p7_vacuum_trace_pair import drive
    from audit_shorted_port_work_20261119 import port
    from independent_analytic_input import parse_simple_namelist
    mesh=arrays(ROOT/'cases'/case/'mesh.npz')
    deck=parse_simple_namelist(ROOT/'cases'/case/'torica.inp')
    omega=2*np.pi*float(deck['freqcy'])
    boundaries=arrays(data/'boundaries.npz')
    paths=[data/'elements'/f'{j:04d}.npz' for j in range(len(mesh['nodes'])-1)]
    blocks=[]
    for file in paths:
        with np.load(file) as a:blocks.append(a['schur'])
    b=boundaries
    corrections=[]
    if case=='HD07_N12':
        from precise_trace import drive_corrected
        for path in paths:
            with np.load(data/'trace_correction'/path.name) as c:corrections.append(c['delta'])
        y,h=drive_corrected(blocks,corrections,b['C'],b['V'],b['S'],b['load'])
    else:
        y,h=drive(blocks,b['C'],b['V'],b['S'],b['load'])
    ext=b['V']@y[-1]
    work=port(omega,1.,b['sheet0']+b['sheetT']@ext,b['sheet_load'])
    field=[]
    for i,p in enumerate(paths):
        ends=y[i:i+2].reshape(-1)
        with np.load(p) as a:
            bubbles=a['lift']@np.asarray(ends,complex)
        field.append(np.r_[ends,bubbles].reshape(8,-1,3))
    core=b['extension']@y[0]
    # Internal plasma work uses only its source-free original condensed blocks.
    plasma=np.vdot(y[0],b['C']@y[0])
    for i,block in enumerate(blocks):
        ends=y[i:i+2].ravel()
        plasma+=np.vdot(ends,block@ends)
        if corrections:plasma+=np.vdot(ends,corrections[i]@ends)
    heat=float((-np.pi*plasma/(1j*omega)).real)
    gap=float(abs(heat/work.real-1))
    np.savez_compressed(out/'electric.npz',**mesh,coefficients=np.asarray(field,complex),trace=np.asarray(y,complex),
                        core_coefficients=np.asarray(core,complex))
    return dict(case=case,port_W=float(work.real),reactive_var=float(work.imag),input_A=1,
                condensed_residual=h[-1],condensed_plasma_work_W=heat,condensed_power_gap=gap,
                rings=len(paths),modes=len(mesh['mode_factors']))

def test1(data,out):
    from solve_test1_native_exterior_once import Exterior
    mesh=arrays(data/'domain.npz')
    core=arrays(data/'core_operator.npz')
    files=sorted((data/'elements').glob('*_map.npz'))
    maps=[];matrices=[]
    for j,file in enumerate(files):
        info=arrays(file)
        lift=sparse.csr_matrix((info['data'],info['indices'],info['indptr']),shape=info['shape'])
        terms=arrays(data/'elements'/f'{j:03d}.npz')
        maps.append((info['ix'],lift))
        matrices.append(np.asarray((lift.conj().T@sum(terms.values()))@lift))
    rhs=mesh['rhs']
    lift=maps[0][1]
    disk=np.asarray((lift.conj().T@core['matrix'])@lift)
    inverse=Exterior().attach(maps,matrices,rhs,disk)
    matrices[0]+=disk
    extended=[m.astype(np.clongdouble) for m in matrices]
    def defect(x):
        row=rhs.astype(np.clongdouble)
        for (ix,_),a in zip(maps,extended):row[ix]-=a@x[ix]
        return row
    x=inverse(rhs)
    err=defect(x)
    for _ in range(6):
        trial=x+inverse(err); e=defect(trial)
        if norm(e)>=norm(err):break
        x,err=trial,e
        if norm(err)/norm(rhs)<1e-12:break
    f=[(t@x[ix]).astype(np.clongdouble) for ix,t in maps]
    npla=int(mesh['npla'])
    grid=core['grid']
    inner=np.empty((len(grid),186),np.clongdouble)
    inner[-1]=core['trace']@f[0]
    for i in reversed(range(len(grid)-1)):
        inner[i]=-core['gains'][i].astype(np.clongdouble)@inner[i+1]
    spline=CubicHermiteSpline(grid,np.asarray(inner[:,::2],complex),np.asarray(inner[:,1::2],complex),axis=0)
    absc=mesh['radial_abscissae']
    rg=grid[:-1,None]+np.diff(grid)[:,None]*absc
    volume=np.array(f,complex).reshape(-1,4,31,3)
    plasma=np.concatenate((spline(rg).reshape(-1,4,31,3),volume[:npla]))
    rows=core['rows'].astype(np.clongdouble)
    ci=rows[:,1]@inner[:-1,:,None]+rows[:,2]@inner[1:,:,None]
    ci[1:]+=rows[1:,0]@inner[:-2,:,None]
    ci=ci[:,:,0]
    edge=core['edge'].astype(np.clongdouble)
    flux=edge[0]@inner[-2]+edge[1]@inner[-1]
    reaction=core['natural'][1].astype(np.clongdouble)@inner[0]+core['natural'][2].astype(np.clongdouble)@inner[1]-ci[0]
    inner_work=np.vdot(inner[:-1],ci)+np.vdot(inner[-1],flux)+np.vdot(inner[0],reaction)
    heat=inner_work.imag
    replay=np.zeros(len(rhs),np.clongdouble)
    for j,((ix,t),local) in enumerate(zip(maps,f)):
        terms=arrays(data/'elements'/f'{j:03d}.npz')
        actions={k:a.astype(np.clongdouble)@local for k,a in terms.items()}
        if j<npla:heat+=sum(np.vdot(local,a).imag for k,a in actions.items() if k!='curl')
        force=sum(actions.values())
        if j==0:force+=core['trace'].T@flux
        replay[ix]+=t.conj().T@force
    residual=float(np.hypot(norm(rhs-replay),norm(ci))/norm(rhs))
    sw=np.vdot(x,rhs)
    from independent_analytic_input import TORIC_LIGHT_SPEED_M_S
    work=2j*np.pi**2*4e-7*np.pi*TORIC_LIGHT_SPEED_M_S*sw
    gap=float(abs(heat-sw.imag)/max(abs(heat),abs(sw.imag)))
    np.savez_compressed(out/'electric.npz',plasma_knots=np.r_[grid[:-1],mesh['plasma_knots']],plasma_raw=plasma,
                        vacuum_raw=volume[npla:],vacuum_knots=mesh['vacuum_knots'],radial_abscissae=absc,
                        modes=np.arange(-15,16),sheet_state=x[mesh['sheet_ids']],source_rhs_eta=rhs[mesh['sheet_ids']])
    return dict(case='TEST1',input_A=1000,port_W=float(work.real*1e6),reactive_var=float(work.imag*1e6),
                original_row_residual=residual,physical_volume_gap=gap,plasma_cells=len(plasma),modes=31)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--version', action='version', version=f'PetraWave v{__version__}')
    ap.add_argument('case',choices=CASES)
    ap.add_argument('output',type=Path)
    ap.add_argument('--assembled',type=Path,help='Read native FE blocks regenerated with rebuild.py')
    args=ap.parse_args()
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):ap.error('Choose an empty output directory.')
    if args.case=='D3_N8':
        if args.assembled: ap.error('D3_N8 assembles its operator directly from the case inputs.')
        from d3.solve_d3_disk import run_case
        result=run_case(ROOT/'cases'/args.case/'d3.profnt',out)
        print(json.dumps(result,indent=2,allow_nan=False))
        if not result['free_residual'] < 1e-9: raise ArithmeticError(result)
        return
    data=args.assembled or ROOT/'cases'/args.case
    result=test1(data,out) if args.case=='TEST1' else hd(args.case,data,out)
    numeric=list(v for v in result.values() if isinstance(v,(float,int)))
    if not np.isfinite(numeric).all():raise ArithmeticError(result)
    (out/'solve.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2))
    if result.get('condensed_residual',result.get('original_row_residual'))>=1e-9:raise ArithmeticError(result)
if __name__=='__main__':main()

