from __future__ import annotations
import traceback,time,csv,shutil
from pathlib import Path
import numpy as np
from . import io
from .geometry import Space,envelope,estimate_envelope
from .methods import core_baselines,constrained,external,check_order
from .data import RealData,evaluate
from .solvers import predict_params,risk
from . import synthetic
PROTOCOL=io.read(io.ROOT/'config/scientific_protocol.json')
if io.fingerprint(PROTOCOL)!='ba003d678ff3afb57f888a2b112e6b6e1a7bed9714e56123f78dd04a1af62a14':raise RuntimeError('Scientific protocol changed. This fixed-release runner requires a new implementation/version; edit paths.json for paths only.')
def expected(stage,smoke=False):
    if stage in ['mpi3d','smallnorb']:
        return [dict(stage=stage,fold=f,seed=s,nc=c,nd=n) for f in ([0] if smoke else range(3)) for s in ([92000] if smoke else range(92000,92010)) for c in ([4] if smoke else [4,8]) for n in ([64] if smoke else [16,32,64,128])]
    if stage=='gaussian':return [dict(stage=stage,seed=s,spectrum=sp,m=m,nd=n) for s in ([91000] if smoke else range(91000,91040)) for sp in (['rank2'] if smoke else ['rank2','fast']) for m in ([16] if smoke else [16,32]) for n in ([64] if smoke else [16,32,64,128])]
    if stage=='modern':return [dict(stage=stage,seed=s) for s in ([93000] if smoke else range(93000,93040))]
    raise ValueError(stage)
def key(c):return '_'.join(f'{k}-{v}' for k,v in c.items())
def _commit_selected(folder,c,models,context,trace):
    if c['stage'] in ['mpi3d','smallnorb']:
        planned=set(PROTOCOL['core_methods'])
        if c['fold']==0 and c['nd']==64:planned.update(PROTOCOL['primary_external_comparators']['methods'])
    else:planned=set(next(r for r in PROTOCOL['experiment_registry'] if r['id']==('E06' if c['stage']=='modern' else 'E05'))['methods'])
    if set(models)!=planned:raise RuntimeError(f'Missing or extra methods: expected {planned}, got {set(models)}')
    names=list(models);W=[];bias=[];records=[];geometry_arrays={}
    for name,m in models.items():
        free=name.endswith('_FREE');w,b=predict_params(np.asarray(m['w']),context['xm'],context['ym'],free);W.append(w);bias.append(b)
        params=dict(m.get('params',{}))
        for array_name in ['M','realizer_G']:
            if array_name in params:
                geometry_arrays[name+'__'+array_name]=np.asarray(params.pop(array_name));params[array_name+'_stored']='geometry.npz:'+name+'__'+array_name
        records.append(dict(method=name,params=params,audit=m['audit'],selection_loss=m.get('selection_loss')))
    io.npz(folder/'selected.npz',W=np.array(W),bias=np.array(bias))
    if geometry_arrays:io.npz(folder/'geometry.npz',**geometry_arrays)
    io.write(folder/'selection.json',dict(case=c,models=records,context={k:v for k,v in context.items() if k not in ['test','truth']},trace=trace,
        weights_sha=io.digest(folder/'selected.npz'),frozen_before_test=True))

def _evaluate_real(folder,data):
    selected=io.read(folder/'selection.json')
    if io.digest(folder/'selected.npz')!=selected['weights_sha']:raise RuntimeError('Selected weights changed')
    a=np.load(folder/'selected.npz',allow_pickle=False);s=data.slice('T');rows=[];loss=[];objects=None
    for m,w,b in zip(selected['models'],a['W'],a['bias']):
        scores,perobj,objects=evaluate(s['z'],s['y'],s['obj'],w,b,data.dataset);loss.append(perobj)
        rows.append(dict(**selected['case'],method=m['method'],**scores))
    io.npz(folder/'test_losses.npz',loss=np.array(loss),objects=objects,methods=np.array([m['method'] for m in selected['models']]))
    io.write(folder/'metrics.json',rows)

def _case_real(folder,c,data,out):
    d=data.case(c['seed'],c['nc'],c['nd']);d.update(dataset_id=1 if data.dataset=='mpi3d' else 2,fold=c['fold'],seed=c['seed'])
    base=out/'fit_cache'/f"{data.dataset}_f{c['fold']}_s{c['seed']}_n{c['nd']}.json"
    if base.exists():a=io.read(base);models=a['models'];trace=a['trace']
    else:
        models,trace=core_baselines(d);io.write(base,dict(models=models,trace=trace))
    M,cal=estimate_envelope(d['C']['z']);models={**models,**constrained(d,M)};traces={'baselines':trace}
    if c['fold']==0 and c['nd']==64:
        ext,tr=external(d);models.update(ext);traces['external_candidates']=tr
    order=check_order(models,d)
    context=dict(xm=d['xm'],ym=d['ym'],K=d['K'],b=d['b'],M=M,calibration=cal,sampling=d['audit'],order=order,reference_info_sha=io.fingerprint(data.info))
    _commit_selected(folder,c,models,context,traces)


def _case_gaussian(folder,c,out,modern_iters):
    modern=c['stage']=='modern';m=32 if modern else c['m'];nd=64 if modern else c['nd'];sp='rank2' if modern else c['spectrum']
    d,Bh,t=synthetic.observed(c['seed'],sp,m,nd,modern);dim=len(d['b']);k=Bh.shape[1]
    xi=.8/np.sqrt(m)*(np.sqrt(dim)+np.sqrt(k)+np.sqrt(2*np.log(40)))
    M=envelope(Bh,xi);models,trace=core_baselines(d)
    if modern:models.pop('REF_ERM');models.pop('TASK_ERM_FIXED')
    else:models.pop('TASK_ERM_FIXED')
    models.update(constrained(d,M,rotations=False))
    if modern:
        from .lossaware import run_official
        models['LOSS_AWARE_DRO_OFFICIAL_ADAPTED']=run_official(d,folder/'official',modern_iters)
    context=dict(xm=d['xm'],ym=d['ym'],K=d['K'],b=d['b'],M=M,Bhat=Bh,xi=xi,
        sampling={'task_base_blocks':nd,'selection_base_blocks':128,'antithetic':False,'C_model':'orthogonal-design OLS Gaussian sufficient statistic' if modern else 'independent Gaussian matrix observation'})
    _commit_selected(folder,c,models,context,trace)
    # Population information becomes available only after all heads have been frozen.
    selected=io.read(folder/'selection.json');a=np.load(folder/'selected.npz',allow_pickle=False);pop=synthetic.popmoments(t,free=True)
    rows=[]
    oracle_un=None;oracle_con=None
    if not modern:
        oracle_path=out/'fit_cache'/f"oracle_s{c['seed']}_{sp}.json"
        if oracle_path.exists():oracle_un=io.read(oracle_path)
        else:
            w,au=synthetic.oracle(t);oracle_un={'value':float(risk(w,*synthetic.popmoments(t)).max()),'audit':au};io.write(oracle_path,oracle_un)
        wc,ac=synthetic.oracle(t,Space(d['K'],d['b'],M,d['eps']));oracle_con={'value':float(risk(wc,*synthetic.popmoments(t)).max()),'audit':ac}
        io.write(folder/'population_oracles.json',{'unconstrained':oracle_un,'constrained':oracle_con})
    for mm,w,bias in zip(selected['models'],a['W'],a['bias']):
        risks=risk(np.r_[w,bias],*pop);row=dict(**c,method=mm['method'],test_worst_mse=float(risks.max()),test_mean_mse=float(risks.mean()),test_nominal_mse=float(risks[0]))
        if not modern:
            u=oracle_un['value'];v=oracle_con['value'];row.update(population_oracle=u,constrained_oracle=v,
                approximation_error=v-u,total_excess=float(risks.max()-u),
                estimation_excess=float(risks.max()-v) if mm['method']=='MECH_ENV' else None,
                envelope_covers_A=bool(np.linalg.eigvalsh(M-t['B']@t['B'].T).min()>=-1e-8))
        rows.append(row)
    io.write(folder/'metrics.json',rows)

def run_stage(paths,stage,profile='formal',modern_iters=None,max_cases=None):
    smoke=profile!='formal';out=paths['runs']/profile;out.mkdir(parents=True,exist_ok=True)
    if modern_iters is None:modern_iters=3 if smoke else 1000000
    if not smoke and modern_iters!=1000000:raise ValueError('Changed official iteration cap requires smoke profile')
    cases=expected(stage,smoke);subset=cases[:max_cases] if max_cases else cases
    lock=dict(protocol=io.fingerprint(PROTOCOL),code=io.code_hash(),versions=io.versions(),profile=profile,paper_results=not smoke,
        paths={k:str(v.resolve()) for k,v in paths.items()},modern_iterations=modern_iters)
    with io.Lock(out/'.running.lock'):
        io.lock_spec(out/'study_lock.json',lock);io.write(out/(stage+'_plan.json'),{'cases':cases,'count':len(cases)})
        data=None
        for i,c in enumerate(subset):
            folder=out/'cases'/key(c);folder.mkdir(parents=True,exist_ok=True)
            if (folder/'done.json').exists():
                done=io.read(folder/'done.json')
                if all(io.digest(folder/p)==sha for p,sha in done['files'].items()):print('[RESUME]',key(c),flush=True);continue
                raise RuntimeError('Completed case output checksum mismatch')
            try:
                if stage in ['mpi3d','smallnorb']:
                    if data is None or data.fold!=c['fold']:
                        data=RealData(paths,stage,c['fold']);io.lock_spec(out/f'{stage}_fold{data.fold}_asset_lock.json',io.clean(data.info))
                    if not (folder/'selection.json').exists():_case_real(folder,c,data,out)
                    _evaluate_real(folder,data)
                else:_case_gaussian(folder,c,out,modern_iters)
                files={str(p.relative_to(folder)):io.digest(p) for p in folder.rglob('*') if p.is_file() and p.name not in ['done.json','failure.json']}
                io.write(folder/'done.json',{'case':c,'files':files,'paper_results':not smoke})
                if (folder/'failure.json').exists():(folder/'failure.json').unlink()
                print(f'[DONE] {stage} {i+1}/{len(cases)} {key(c)}',flush=True)
            except Exception as e:
                io.write(folder/'failure.json',dict(case=c,error=str(e),traceback=traceback.format_exc()));print('[FAILED]',key(c),str(e),flush=True);raise
        io.write(out/(stage+'_status.json'),{'planned':len(cases),'completed':sum((out/'cases'/key(c)/'done.json').exists() for c in cases),'requested_this_call':len(subset)})
    return out
