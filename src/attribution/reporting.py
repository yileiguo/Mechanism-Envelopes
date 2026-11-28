import csv,json,zipfile
from pathlib import Path
import numpy as np
from common import plan,key,counts,app_hash

def statistic(a):
    """[seed, calibration_budget, rotation_repeat, object, environment]."""
    # Each rotation is a separately trained predictor; never average its predictions/losses before max.
    return float(a.mean(axis=-2).max(axis=-1).mean())
def paired_bootstrap(arrays,reps=2000,seed=337119):
    names=list(arrays);S,O=arrays[names[0]].shape[0],arrays[names[0]].shape[-2]
    for a in arrays.values():
        if a.shape[0]!=S or a.shape[-2]!=O:raise RuntimeError('Unpaired resampling units')
    gen=np.random.default_rng(seed);draws={n:np.empty(reps) for n in names}
    for j in range(reps):
        ss=gen.integers(S,size=S);oo=gen.integers(O,size=O)
        for n,a in arrays.items():draws[n][j]=statistic(np.take(a[ss],oo,axis=-2))
    base=draws['REFERENCE_LIMIT'];rows=[]
    for n,a in arrays.items():
        point=statistic(a);lo,hi=np.quantile(draws[n],[.025,.975]);diff=draws[n]-base
        dlo,dhi=np.quantile(diff,[.025,.975])
        rows.append(dict(method=n,worst_risk=point,ci_low=float(lo),ci_high=float(hi),
            difference_vs_limit=point-statistic(arrays['REFERENCE_LIMIT']),difference_ci_low=float(dlo),difference_ci_high=float(dhi)))
    return rows
def write_csv(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load_condition(io,out,ds,fold,nd):
    arrays={n:[] for n in ['REFERENCE_LIMIT','MECH_ENV','ISO_KTRACE_ENV','ROT_ENV_MEAN','TASK_GROUP_L2_FIXED']};objects=None;details=[];diagnostics=[]
    for seed in range(92000,92010):
        c=dict(dataset=ds,fold=fold,seed=seed,nd=nd);folder=out/'heads'/key(c)
        from experiment import verify_record
        verify_record(io,folder,'done.json')
        with np.load(folder/'evaluation.npz',allow_pickle=False) as p:
            new=p['loss'].copy();old=p['old_loss'].copy();names=list(p['old_methods'].astype(str));obj=p['objects'].copy()
        if objects is None:objects=obj
        if not np.array_equal(objects,obj):raise RuntimeError('Objects differ across seeds')
        arrays['REFERENCE_LIMIT'].append(new[None,None])
        for method in ['MECH_ENV','ISO_KTRACE_ENV','TASK_GROUP_L2_FIXED']:
            arrays[method].append(old[:,[names.index(method)]])
        rot=[names.index('ROT_ENV_'+str(j)) for j in range(5)];arrays['ROT_ENV_MEAN'].append(old[:,rot])
        scale=400 if ds=='smallnorb' else 1
        details.append(dict(dataset=ds,fold=fold,seed=seed,nd=nd,nc='shared_4_8',method='REFERENCE_LIMIT',worst_risk=float(new.mean(0).max()*scale)))
        for nc,L in zip([4,8],old):
            for method in ['MECH_ENV','ISO_KTRACE_ENV','TASK_GROUP_L2_FIXED']:
                details.append(dict(dataset=ds,fold=fold,seed=seed,nd=nd,nc=nc,method=method,worst_risk=float(L[names.index(method)].mean(0).max()*scale)))
            details.append(dict(dataset=ds,fold=fold,seed=seed,nd=nd,nc=nc,method='ROT_ENV_MEAN',worst_risk=float(np.mean([L[i].mean(0).max() for i in rot])*scale)))
        fit=io.read(folder/'fit.json');ev=io.read(folder/'evaluation.json');au=fit['audit']
        for order in ev['training_order']:
            diagnostics.append(dict(dataset=ds,fold=fold,seed=seed,nd=nd,**order,
                limit_gap_relative=au.get('independent_gap_relative',au['gap_relative']),
                limit_stationarity=au.get('independent_stationarity',au['stationarity']),
                limit_feasibility=au.get('independent_feasibility',au['feasibility'])))
    return {n:np.stack(a)*(400 if ds=='smallnorb' else 1) for n,a in arrays.items()},details,diagnostics

def plots(folder,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'serif','mathtext.fontset':'stix','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.bbox':'tight','pdf.fonttype':42,'ps.fonttype':42})
    palette={'MECH_ENV':'#173F5F','REFERENCE_LIMIT':'#C06A42','TASK_GROUP_L2_FIXED':'#8C949C','ISO_KTRACE_ENV':'#6A8E7F','ROT_ENV_MEAN':'#A68BA5'}
    labels={'MECH_ENV':'Mechanism envelope','REFERENCE_LIMIT':'Reference limit','TASK_GROUP_L2_FIXED':'GroupDRO + L2','ISO_KTRACE_ENV':'Isotropic envelope','ROT_ENV_MEAN':'Rotated envelope'}
    def save(fig,name):
        for ext in ['pdf','svg','png']:fig.savefig(folder/(name+'.'+ext),dpi=300)
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(7.2,2.7))
    for ax,ds in zip(axes,['mpi3d','smallnorb']):
        for method in ['TASK_GROUP_L2_FIXED','REFERENCE_LIMIT','MECH_ENV']:
            rr=sorted([r for r in rows if r['dataset']==ds and r['fold']==0 and r['method']==method],key=lambda r:r['nd'])
            ax.plot([r['nd'] for r in rr],[r['worst_risk'] for r in rr],marker='o',ms=3.5,lw=1.5,color=palette[method],label=labels[method])
        ax.set(title='MPI3D' if ds=='mpi3d' else 'SmallNORB',xlabel='Task blocks',ylabel='Worst-environment MSE' if ds=='mpi3d' else r'Worst-light MSE (degree$^2$)')
        ax.set_xticks([16,32,64,128]);ax.grid(axis='y',alpha=.15)
    axes[0].legend(frameon=False,fontsize=8);fig.tight_layout();save(fig,'attribution_budget_fold0')
    fig,axes=plt.subplots(1,2,figsize=(7.2,2.7))
    for ax,ds in zip(axes,['mpi3d','smallnorb']):
        for fold in range(3):
            rr=sorted([r for r in rows if r['dataset']==ds and r['fold']==fold and r['method']=='MECH_ENV'],key=lambda r:r['nd']);offset=(fold-1)*2.5
            yy=np.array([r['difference_vs_limit'] for r in rr]);lo=np.array([r['difference_ci_low'] for r in rr]);hi=np.array([r['difference_ci_high'] for r in rr]);xx=np.array([r['nd'] for r in rr])+offset
            ax.errorbar(xx,yy,yerr=np.stack([np.maximum(0,yy-lo),np.maximum(0,hi-yy)]),fmt='o',capsize=2,ms=3,label=f'Split {fold}',alpha=.85)
        ax.axhline(0,color='#555555',lw=.8);ax.set(title='MPI3D' if ds=='mpi3d' else 'SmallNORB',xlabel='Task blocks',ylabel='Mechanism minus reference limit');ax.set_xticks([16,32,64,128]);ax.grid(axis='y',alpha=.15)
    axes[0].legend(frameon=False,fontsize=8);fig.tight_layout();save(fig,'attribution_paired_difference')

def report(io,out):
    if not counts(io,out)['complete'] or not (out/'completion.json').exists():raise RuntimeError('Final report requires 240 evaluated heads; do not report selected completed subsets')
    if io.read(out/'study_lock.json')['attribution_code']!=app_hash(io):raise RuntimeError('Attribution code differs from frozen run')
    folder=out/'report';folder.mkdir(parents=True,exist_ok=True);rows=[];details=[];diagnostics=[]
    for ds in ['mpi3d','smallnorb']:
        for fold in range(3):
            for nd in [16,32,64,128]:
                arrays,d,g=load_condition(io,out,ds,fold,nd);details+=d;diagnostics+=g
                for r in paired_bootstrap(arrays):rows.append(dict(dataset=ds,fold=fold,nd=nd,unit='degree2' if ds=='smallnorb' else 'MSE',**r))
    write_csv(folder/'paired_attribution_all_conditions.csv',rows)
    primary=[r for r in rows if r['fold']==0 and r['nd']==64];write_csv(folder/'primary_fold0_nd64.csv',primary)
    write_csv(folder/'per_seed_and_calibration_budget.csv',details);write_csv(folder/'training_nesting_and_solver_checks.csv',diagnostics)
    plots(folder,rows)
    summary=dict(complete=True,unique_heads=240,matched_original_cases=480,bootstrap_repetitions=2000,bootstrap_seed=337119,
        original_inputs_unchanged=io.read(out/'completion.json')['original_inputs_unchanged'],
        max_abs_gap_relative=max(abs(r['limit_gap_relative']) for r in diagnostics),
        max_stationarity=max(r['limit_stationarity'] or 0. for r in diagnostics),
        max_feasibility=max(r['limit_feasibility'] for r in diagnostics),
        max_training_order_violation=max(r['max_order_violation'] for r in diagnostics),primary=primary)
    io.write(folder/'summary.json',summary)
    text=['# Reference-limit attribution diagnostic','',
        'This is a post-hoc diagnostic motivated by the previously observed geometry, with a fixed candidate and no new tuning.',
        'All 240 new weights were frozen before T evaluation. Calibration budgets 4 and 8 reuse the same limit head; they are not independent repeats.',
        'The estimand averages separately evaluated worst-environment risks across the two calibration budgets (and five rotations for ROT_ENV_MEAN).',
        'Bootstrap jointly resamples the 10 seeds and test object IDs within each split. Environments remain paired; object families and held-out objects define the scope of these intervals.',
        'Difference is finite MECH_ENV minus REFERENCE_LIMIT: negative favors the finite envelope. An interval containing zero is not a proof of equivalence.',
        'The new baseline uses reference R statistics and task D labels; it does not use C, Bhat, M, or validation scores. It is the closed limit of large finite envelopes; a finite G is not claimed.',
        '', '| Dataset | Method | Worst risk | Difference versus limit | Paired 95% interval |','|---|---|---:|---:|---|']
    for r in primary:text.append(f"| {r['dataset']} | {r['method']} | {r['worst_risk']:.6g} | {r['difference_vs_limit']:.6g} | [{r['difference_ci_low']:.6g}, {r['difference_ci_high']:.6g}] |")
    text+=['','Interpretation: a negative paired interval supports an incremental contribution of the finite envelope in that condition. Similar point estimates localize the observed gain to shared reference-induced restrictions; they do not identify every causal component. Preserve all budgets and splits in the final paper.']
    (folder/'RESULTS.md').write_text('\n'.join(text)+'\n',encoding='utf-8');print('[REPORT] '+str(folder),flush=True)
def export_results(io,out):
    if not counts(io,out)['complete']:raise RuntimeError('Only a complete 240-head diagnostic may be exported as final results')
    p=out.parent/(out.name+'_RESULTS.zip');temp=p.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in sorted(out.rglob('*')):
            if f.is_file() and not f.name.startswith('.') and not f.name.endswith('.tmp'):z.write(f,str(Path(out.name)/f.relative_to(out)))
    temp.replace(p);print('[EXPORT] '+str(p),flush=True);return p
