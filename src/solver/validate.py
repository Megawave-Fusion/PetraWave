"""Compare a new solution to the sealed Petra-M report baseline, without fitting."""
import argparse
import json
from pathlib import Path
import numpy as np
from run import ROOT, CASES

def relative(a, b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),np.finfo(float).tiny))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('case',choices=CASES)
    p.add_argument('output',type=Path)
    p.add_argument('--power',type=Path,help='Full or selected-shell output from observe.py')
    args=p.parse_args()
    baseline=ROOT/'validation'/args.case
    original=json.loads((baseline/'expected.json').read_text())
    solve=json.loads((args.output/'solve.json').read_text())
    if args.case=='D3_N8':
        if solve['case']!=args.case or solve['input_A']!=1000:raise ValueError('Incompatible case or source')
        for key in ('nelm','nmod','ntt','source_ntt','mxmvac','effective_icosig','effective_ibweld','profile_sha256'):
            if solve[key]!=original[key]:raise ValueError('D3 input mismatch: '+key)
        with np.load(baseline/'field.npz') as ref,np.load(args.output/'field.npz') as result:
            for key in ('m','psi','plasma_edge','sheet'):
                np.testing.assert_array_equal(ref[key],result[key])
            errors={}
            for key in ('state','antenna'):
                if result[key].shape!=ref[key].shape: raise ValueError(key)
                errors[key]=relative(result[key],ref[key])
        errors['antenna_work']=abs(solve['antenna_work_W']/original['antenna_work_W']-1)
        if args.power:
            expected=json.loads((baseline/'power.json').read_text())
            observed=json.loads(args.power.read_text())
            for key in ('theta_count','radial_points'):
                if observed[key]!=expected[key]: raise ValueError('D3 observation grid mismatch')
            for key in ('D3_W','electron_W','antenna_W'):
                errors[key]=abs(observed[key]/expected[key]-1)
            errors['closure_absolute_difference']=abs(observed['relative_balance']-expected['relative_balance'])
        ok=all(v<1e-7 for v in errors.values()) and 0<=solve['free_residual']<1e-9
        print(json.dumps(dict(case=args.case,pass_replay=ok,errors=errors,
                              true_residual=solve['free_residual']),indent=2,allow_nan=False))
        if not ok: raise SystemExit(2)
        return
    if solve['case']!=args.case or solve['input_A']!=original['input_A']:raise ValueError('Incompatible case or source')
    with np.load(baseline/'field.npz') as ref,np.load(args.output/'electric.npz') as result:
        errors={}
        for key in ref.files:
            if result[key].shape!=ref[key].shape:raise ValueError(key)
            errors[key]=relative(result[key],ref[key])
    metrics=dict(case=args.case,field_relative_L2=errors,
                 port_relative_error=abs(solve['port_W']/original['port_W']-1),
                 reactive_relative_error=abs(solve['reactive_var']/original['reactive_var']-1))
    ok=max(errors.values())<1e-7 and max(metrics[k] for k in ('port_relative_error','reactive_relative_error'))<1e-7
    if args.case=='TEST1':
        metrics['relative_equation_residual']=solve['original_row_residual']
        metrics['physical_volume_gap']=solve['physical_volume_gap']
        metrics['gap_difference_from_accepted_run']=abs(solve['physical_volume_gap']-original['production_closure'])
        ok=ok and metrics['gap_difference_from_accepted_run']<2e-8
    else:
        metrics['relative_equation_residual']=solve['condensed_residual']
        metrics['condensed_power_gap']=solve['condensed_power_gap']
        ok=ok and metrics['condensed_power_gap']<2e-8
    ok=ok and metrics['relative_equation_residual']<1e-9
    if args.power:
        with np.load(baseline/'power.npz') as gold,np.load(args.power) as z:
            s=z['shells']
            expected_channels=(['H_fundamental','D_second','electron_FW','electron_IBW','total','D_fundamental','H_second']
                               if args.case=='TEST1' else gold['channels'].tolist())
            if z['channels'].tolist()!=expected_channels:raise ValueError('Heating channels or their order changed')
            expected_unit='MW/m3 at 1 kA' if args.case=='TEST1' else 'W/m3 at 1 A'
            if str(z['units'])!=expected_unit:raise ValueError('Heating units or antenna current changed')
            if np.any(z['volume']<=0):raise ValueError('Positive cell volumes required')
            ref=gold['density'][s]
            if args.case=='TEST1':ref=np.concatenate((ref,gold['extras'][s]),axis=-1).transpose(0,2,1)
            if z['density'].shape!=ref.shape:raise ValueError('Observation-grid mismatch')
            np.testing.assert_allclose(z['volume'],gold['volume'][s],rtol=1e-12,atol=0)
            weights=np.sqrt(z['volume'])[:,None,:]
            # Tiny channels may carry negligible absolute work; report both norms.
            diff=np.linalg.norm(weights*(z['density']-ref),axis=(0,2))
            norms=np.linalg.norm(weights*ref,axis=(0,2))
            ratios=diff/np.maximum(norms,1e-300)
            metrics['observed_shells']=s.tolist()
            metrics['channel_relative_L2']=dict(zip(z['channels'].tolist(),ratios.tolist()))
            metrics['channel_absolute_weighted_L2']=dict(zip(z['channels'].tolist(),diff.tolist()))
            ok=ok and np.all(ratios<1e-5)
    metrics['pass']=bool(ok)
    print(json.dumps(metrics,indent=2,allow_nan=False))
    if not ok:raise SystemExit(2)

if __name__=='__main__':main()
