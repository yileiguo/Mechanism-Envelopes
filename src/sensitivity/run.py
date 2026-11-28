#!/usr/bin/env python3
"""Frozen-cache CPU sensitivity study. No encoder, resampling, or model selection."""
from __future__ import annotations
import os,sys
sys.dont_write_bytecode=True
os.environ['CUDA_VISIBLE_DEVICES']=''
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[name]='1'
import argparse,contextlib,csv,fcntl,hashlib,importlib.metadata,json,platform,time,traceback,zipfile
from pathlib import Path
import numpy as np

APP=Path(__file__).resolve().parent
CONFIGS=['gamma9_xi1','gamma2_xi1','gamma_adaptive_xi1','gamma9_xi0p5','gamma9_xi2']
LABELS=['gamma 9','gamma 2','adaptive gamma','xi x 0.5','xi x 2']

def read(p):return json.loads(Path(p).read_text())
def clean(v):
    if isinstance(v,np.ndarray):return clean(v.tolist())
    if isinstance(v,np.generic):return clean(v.item())
    if isinstance(v,Path):return str(v)
    if isinstance(v,dict):return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)):return [clean(x) for x in v]
    if isinstance(v,float) and not np.isfinite(v):raise ValueError('Nonfinite JSON number')
    return v
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    with tmp.open('w') as f:json.dump(clean(v),f,ensure_ascii=False,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
def save_npz(p,**v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**v);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
def load(p):
    with np.load(p,allow_pickle=False) as a:return {k:a[k].copy() for k in a.files}
def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def fingerprint(v):return hashlib.sha256(json.dumps(clean(v),sort_keys=True,separators=(',',':')).encode()).hexdigest()
def manifest_check():
    m=read(APP/'MANIFEST.json')
    for n,h in m.items():
        p=(APP/n).resolve()
        if not p.is_relative_to(APP) or not p.is_file() or digest(p)!=h:raise RuntimeError('Package checksum mismatch: '+n)
    return m
def versions():
    v={'python':sys.version.split()[0],'platform':platform.platform()}
    for n in ['numpy','scipy','cvxpy','clarabel','matplotlib']:
        try:v[n]=importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError:v[n]=None
    return v
def cases():return read(APP/'snapshots/cases.json')['cases']
def key(c):return f"{c['dataset']}_f0_s{c['seed']}_nc{c['nc']}_n64"
def folder(out,c,config):return out/'heads'/key(c)/config
def source(c):
    a=load(APP/'snapshots'/c['snapshot']);m=read(APP/'snapshots'/f'{key(c)}.json')
    return a,m
def seal(p,name,files,**extra):write(p/name,dict(files={n:digest(p/n) for n in files},**extra))
def verify(p,name):
    r=read(p/name)
    for n,h in r['files'].items():
        f=(p/n).resolve()
        if not f.is_relative_to(p.resolve()) or digest(f)!=h:raise RuntimeError('Output checksum mismatch: '+str(f))
    return r
@contextlib.contextmanager
def lock(out):
    out.mkdir(parents=True,exist_ok=True)
    with (out/'.running.lock').open('a+') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another sensitivity process is running')
        try:yield
        finally:fcntl.flock(f,fcntl.LOCK_UN)

def protocol():
    return dict(study='envelope_sensitivity_cpu_v1',datasets=['mpi3d','smallnorb'],fold=0,nD=64,
        calibration_budgets=[4,8],seeds=list(range(92000,92010)),configurations=CONFIGS,
        plan_count=200,reused_original_heads=40,new_heads=160,epsilon=1.0,
        adaptive_gamma='1 + xi / (norm(Bhat,2) + xi)',xi_multipliers=[0.5,1.0,2.0],
        test_selection=False,validation_selection=False,encoder_training=False,
        protocol_classification='post-hoc sensitivity analysis of frozen primary conditions',
        real_image_xi_confidence_certificate=False,all_heads_frozen_before_new_test_evaluation=True,
        bootstrap=dict(replicates=2000,seed=337119,units=['sampling seed','held-out object'],paired_across_configurations=True),
        source_provenance_sha256=digest(APP/'source_provenance.json'),
        package=fingerprint(manifest_check()),independent_gap_tolerance=1e-6,stationarity_tolerance=1e-5)

def prepare(out):
    spec=protocol();p=out/'protocol.json'
    if p.exists() and read(p)!=clean(spec):raise RuntimeError('Changed protocol/code: use a new output directory')
    if not p.exists():write(p,spec)
    v=versions();orig=read(APP/'original_versions.json')
    runv={'current':v,'original':orig,'differences':{k:{'original':orig.get(k),'current':v.get(k)} for k in v if v[k]!=orig.get(k)}}
    vp=out/'runtime.json'
    if vp.exists() and read(vp)!=clean(runv):raise RuntimeError('Runtime changed during resumable study; use the original environment or a new output directory')
    if not vp.exists():write(vp,runv)
    return spec

def shape_checks(c,a,m):
    ds=c['dataset'];E=9 if ds=='mpi3d' else 6
    expected={'K':(64,64),'b':(64,),'xm':(64,),'Q':(E,64,64),'cross':(E,64),'q':(E,),'Bhat':(64,E-1)}
    for n,s in expected.items():
        if a[n].shape!=s or not np.isfinite(a[n]).all():raise RuntimeError('Invalid frozen statistic '+n)
    np.linalg.cholesky(a['K']);np.linalg.cholesky(a['M_original'])
    if float(a['xi'])<=0:raise RuntimeError('Zero empirical radius requires an explicit singular-envelope protocol')
    s=m['sampling']
    if len(s['D']['ids'])!=64 or len(s['C']['ids'])!=c['nc']:raise RuntimeError('Original sample budget mismatch')
    if len(set(s['D']['ids']))!=64 or len(set(s['C']['ids']))!=c['nc']:raise RuntimeError('Duplicate original sampling IDs')
    ref=read(APP/'snapshots'/f'{ds}_reference.json')
    if fingerprint(ref)!=m['reference_info_sha']:raise RuntimeError('Reference fingerprint mismatch')
    if abs(float(a['bias_original'])-(float(a['ym'])-a['xm']@a['w_original']))>1e-10:raise RuntimeError('Original intercept differs from frozen affine rule')

def params(a,config):
    x=float(a['xi']);B=a['Bhat'];mult=1.
    if config=='gamma_adaptive_xi1':gamma=1+x/(np.linalg.norm(B,2)+x)
    else:gamma=2. if config=='gamma2_xi1' else 9.
    if config=='gamma9_xi0p5':mult=.5
    if config=='gamma9_xi2':mult=2.
    if not gamma>1:raise RuntimeError('Invalid adaptive gamma')
    xi=x*mult
    M=gamma*(B@B.T)+(gamma/(gamma-1))*xi*xi*np.eye(len(B))
    return float(gamma),mult,xi,(M+M.T)/2

def independent_audit(a,w,space,audit):
    from vendor.numeric.solvers import risk
    if space.singleton:return {'independent_relative_gap':0.,'independent_stationarity':0.,'independent_feasibility':0.}
    pi=np.asarray(audit['environment_dual_weights'],float);lam=float(audit['geometry_multiplier_normalized'])
    if pi.shape!=a['q'].shape or pi.min()<-1e-10 or abs(pi.sum()-1)>1e-8 or lam<0:raise RuntimeError('Invalid dual multipliers')
    H=np.einsum('e,eij->ij',pi,a['Q'])+lam*space.Pn;H=(H+H.T)/2
    h=pi@a['cross']+lam*space.hn
    ev,U=np.linalg.eigh(H);cut=1e-12*max(1.,float(abs(ev).max()));use=ev>cut;proj=U.T@h
    if ev.min()<-1e-9 or np.linalg.norm(proj[~use])>1e-7*max(1.,np.linalg.norm(h)):raise RuntimeError('Independent dual PSD/range check failed')
    dual=float(pi@a['q']+lam*space.rn-np.sum(proj[use]**2/ev[use]));primal=float(risk(w,a['Q'],a['cross'],a['q']).max())
    gap=(primal-dual)/max(1.,abs(primal));stat=float(np.linalg.norm(H@w-h)/max(1.,np.linalg.norm(h)));feas=max(0.,space.constraint(w))
    if abs(gap)>1e-6 or stat>1e-5 or feas>1e-6:raise RuntimeError(f'Independent certificate failed: gap={gap}, stationarity={stat}, feasibility={feas}')
    return dict(independent_relative_gap=gap,independent_stationarity=stat,independent_feasibility=feas,independent_dual_value=dual,train_worst=primal)

def fit_one(out,c,config):
    from vendor.numeric.geometry import Space
    from vendor.numeric.solvers import maxquad,risk
    p=folder(out,c,config)
    if (p/'fit_done.json').exists():verify(p,'fit_done.json');return False
    start=time.monotonic();a,m=source(c);shape_checks(c,a,m);gamma,mult,xi,M=params(a,config)
    space=Space(a['K'],a['b'],M,1.)
    if config=='gamma9_xi1':
        if not np.allclose(M,a['M_original'],atol=1e-11,rtol=1e-12):raise RuntimeError('Original gamma=9 envelope mismatch')
        w=a['w_original'].copy();au=m['original_audit'];reused=True
    else:w,au=maxquad(a['Q'],a['cross'],a['q'],space=space);reused=False
    G,recovery=space.recover(w);independent=independent_audit(a,w,space,au)
    bias=float(a['ym']-a['xm']@w)
    f=lambda u:float(risk(u,a['Q'],a['cross'],a['q']).max())
    vals=[f(a['w_group']),f(a['w_limit']),f(w),f(np.linalg.solve(a['K'],a['b']))]
    tol=3e-6*max(1.,max(abs(x) for x in vals))
    if any(vals[i]>vals[i+1]+tol for i in range(3)):raise RuntimeError('Nested training objective violation')
    evals,U=np.linalg.eigh(a['K']);inv=(U/np.sqrt(evals))@U.T;T=inv@M@inv;rho=float(np.linalg.eigvalsh((T+T.T)/2).min())
    geometry=dict(minimum_whitened_eigenvalue=rho,normalized_Hausdorff_upper_bound=1/(1+rho),
        isotropic_trace_fraction=float((gamma/(gamma-1)*xi*xi*64)/np.trace(M)),
        task_width_proxy=space.width(a['Q'].mean(0),64),M_trace=float(np.trace(M)),
        normalized_ellipsoid_constraint=float(space.constraint(w)))
    save_npz(p/'fit.npz',w=w,bias=bias,M=M,realizer_G=G,gamma=gamma,xi=xi,xi_multiplier=mult)
    write(p/'fit.json',dict(case=c,configuration=config,gamma=gamma,xi=xi,xi_multiplier=mult,reused_original=reused,
        source_snapshot_sha256=digest(APP/'snapshots'/c['snapshot']),sampling_sha256=fingerprint(m['sampling']),
        audit=au,recovery=recovery,independent=independent,geometry=geometry,
        training_order=dict(zip(['task_unconstrained','reference_limit','finite_envelope','reference_ERM'],vals)),
        seconds=time.monotonic()-start,uses_test_for_fitting=False,uses_validation_for_selection=False))
    seal(p,'fit_done.json',['fit.npz','fit.json'],frozen_without_new_test_evaluation=True)
    return True

def fit_all(out,max_new=None):
    prepare(out);nnew=0
    for c in cases():
        for config in CONFIGS:
            if max_new is not None and nnew>=max_new:print('[PAUSED] Fit-only checkpoint; test gate closed',flush=True);return
            try:changed=fit_one(out,c,config)
            except Exception as e:raise RuntimeError(f'Fitting {key(c)} {config}: {e}') from e
            if changed:
                nnew+=int(config!='gamma9_xi1');print(f'[FIT] {status(out)["fitted"]}/200 {key(c)} {config}',flush=True)
    files={}
    for c in cases():
        for config in CONFIGS:
            p=folder(out,c,config);verify(p,'fit_done.json');files[f'{key(c)}/{config}']=digest(p/'fit_done.json')
    # Nested xi classes must have nonincreasing training minima, not necessarily test risks.
    for c in cases():
        v=[read(folder(out,c,n)/'fit.json')['independent']['train_worst'] for n in ['gamma9_xi0p5','gamma9_xi1','gamma9_xi2']]
        if v[2]>v[1]+3e-6*max(1,*map(abs,v)) or v[1]>v[0]+3e-6*max(1,*map(abs,v)):raise RuntimeError('Xi nesting objective check failed')
    frozen=dict(heads=200,fit_done_sha256=files,selection_uses_new_test_scores=False)
    p=out/'all_heads_frozen.json'
    if p.exists() and read(p)!=frozen:raise RuntimeError('Frozen fit list changed')
    if not p.exists():write(p,frozen)
    print('[FROZEN] All 200 heads fixed; 40 reused and 160 newly optimized',flush=True)

def status(out):
    fitted=evaluated=0
    for c in cases():
        for conf in CONFIGS:
            p=folder(out,c,conf);fitted+=(p/'fit_done.json').exists();evaluated+=(p/'done.json').exists()
    return dict(planned=200,fitted=fitted,evaluated=evaluated,complete=evaluated==200,output=str(out))

class ReaderIO:
    read=staticmethod(read);digest=staticmethod(digest)
def paths(project):
    fp=project/'config/paths.json'
    if fp.is_file():v=read(fp)
    else:v={'mpi3d_root':str(APP.parents[1]/'data/mpi3d'),'cache':str(project/'cache')}
    out={}
    for k in ['mpi3d_root','cache']:
        p=Path(v[k]).expanduser();out[k]=p if p.is_absolute() else project/p
    return out
def feature_store(project):
    from vendor.frozen_store import FrozenFeatureStore
    assets={(ds,0):read(APP/'snapshots'/f'{ds}_reference.json') for ds in ['mpi3d','smallnorb']}
    return FrozenFeatureStore(ReaderIO(),paths(project),assets)
def doctor(out,project,verify_features=True):
    manifest_check();vc=versions()
    for n in ['numpy','scipy','cvxpy','clarabel','matplotlib']:
        if not vc[n]:raise RuntimeError('Missing CPU dependency: '+n)
    for c in cases():a,m=source(c);shape_checks(c,a,m)
    result=dict(source_cases=40,planned_heads=200,device='CPU',versions=vc,project=str(project),paths=paths(project))
    if verify_features:
        print('[CHECK] Hashing original frozen feature caches; no image encoder',flush=True)
        store=feature_store(project);result['feature_inputs']=store.inputs
    write(out/'doctor.json',result)
    print(json.dumps(clean(result),ensure_ascii=False,indent=2),flush=True)

def per_object_moments(T):
    z=T['z'];y=T['y'];obj=T['obj'];objects=np.unique(obj);theta_dim=z.shape[-1]+1;E=z.shape[1]
    Q=np.empty((len(objects),E,theta_dim,theta_dim));C=np.empty((len(objects),E,theta_dim));q=np.empty(len(objects))
    for j,o in enumerate(objects):
        ix=obj==o;X=np.concatenate([z[ix],np.ones((*z[ix].shape[:2],1))],axis=2);t=y[ix];n=len(t)
        Q[j]=np.einsum('nej,nek->ejk',X,X)/n;C[j]=np.einsum('nej,n->ej',X,t)/n;q[j]=np.mean(t*t)
    return objects,Q,C,q
def losses(w,bias,mom):
    objects,Q,C,q=mom;t=np.r_[w,bias]
    L=np.einsum('i,oeij,j->oe',t,Q,t)-2*np.einsum('oei,i->oe',C,t)+q[:,None]
    if L.min()<-1e-8:raise RuntimeError('Negative quadratic squared loss')
    return np.maximum(L,0)
def evaluate_all(out,project):
    if status(out)['fitted']!=200 or not (out/'all_heads_frozen.json').is_file():raise RuntimeError('All 200 heads must be frozen before evaluation')
    frozen=read(out/'all_heads_frozen.json')
    for c in cases():
        for conf in CONFIGS:
            p=folder(out,c,conf);verify(p,'fit_done.json')
            if digest(p/'fit_done.json')!=frozen['fit_done_sha256'][f'{key(c)}/{conf}']:raise RuntimeError('Fit changed after freeze')
    store=feature_store(project)
    inputs=out/'feature_inputs.json'
    if inputs.exists() and read(inputs)!=store.inputs:raise RuntimeError('Feature inputs changed')
    if not inputs.exists():write(inputs,store.inputs)
    store.enable_test(True)
    for ds in ['mpi3d','smallnorb']:
        T=store.role(ds,0,'T');mom=per_object_moments(T)
        for c in [c for c in cases() if c['dataset']==ds]:
            old=load(APP/'original_evaluation'/f'{key(c)}.npz');a,_=source(c)
            if not np.array_equal(old['objects'],mom[0]):raise RuntimeError('Original held-out object IDs differ')
            # Two original rules verify the frozen projection, reference intercept,
            # target transform, object weighting and environment ordering.
            for w,bias,name in [(a['w_original'],a['bias_original'],'original'),(a['w_limit'],a['bias_limit'],'reference_limit')]:
                L=losses(w,float(bias),mom)
                if not np.allclose(L,old[name],rtol=1e-8,atol=1e-8):raise RuntimeError('Original test losses not reproduced: '+key(c)+' '+name)
            for conf in CONFIGS:
                p=folder(out,c,conf)
                if (p/'done.json').exists():verify(p,'done.json');continue
                aout=load(p/'fit.npz');L=losses(aout['w'],float(aout['bias']),mom)
                # Direct predictions independently check each evaluated head.
                pred=T['z']@aout['w']+float(aout['bias']);err=(pred-T['y'][:,None])**2
                direct=np.stack([err[T['obj']==o].mean(0) for o in mom[0]])
                diff=float(np.max(abs(L-direct)))
                if not np.allclose(L,direct,atol=1e-8,rtol=1e-8):raise RuntimeError('Direct/object-quadratic evaluation mismatch')
                if conf=='gamma9_xi1' and not np.allclose(L,old['original'],rtol=1e-8,atol=1e-8):raise RuntimeError('Default baseline reproduction failed')
                ev=L.mean(0);scale=400. if ds=='smallnorb' else 1.
                save_npz(p/'evaluation.npz',loss=L,objects=mom[0])
                write(p/'evaluation.json',dict(case=c,configuration=conf,worst_mse=float(ev.max()),mean_mse=float(ev.mean()),nominal_mse=float(ev[0]),
                    reported_worst_risk=float(ev.max()*scale),risk_unit='degree^2' if ds=='smallnorb' else 'MSE',direct_check_max_abs=diff,
                    fit_done_sha256=digest(p/'fit_done.json'),all_200_heads_frozen=True))
                seal(p,'done.json',['fit_done.json','fit.npz','fit.json','evaluation.npz','evaluation.json'],sensitivity_results=True)
                print(f'[EVAL] {status(out)["evaluated"]}/200 {key(c)} {conf}',flush=True)
        del T,mom

def statistic(a):return float(a.mean(axis=-2).max(axis=-1).mean())
def csv_write(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def report(out,reps=2000):
    if not status(out)['complete']:raise RuntimeError('Report requires all 200 evaluations')
    reportdir=out/'report';reportdir.mkdir(exist_ok=True);summary=[];geomrows=[];checks=[];full_rows=[]
    for c in cases():
        for conf in CONFIGS:
            p=folder(out,c,conf);verify(p,'done.json');f=read(p/'fit.json');e=read(p/'evaluation.json')
            geomrows.append(dict(dataset=c['dataset'],seed=c['seed'],nc=c['nc'],configuration=conf,gamma=f['gamma'],xi_multiplier=f['xi_multiplier'],xi=f['xi'],**f['geometry']))
            checks.append(dict(dataset=c['dataset'],seed=c['seed'],nc=c['nc'],configuration=conf,reused_original=f['reused_original'],**f['independent'],**f['recovery']))
            full_rows.append({k:e[k] for k in ['configuration','worst_mse','mean_mse','nominal_mse','reported_worst_risk','risk_unit']}|{'dataset':c['dataset'],'seed':c['seed'],'nc':c['nc']})
    for ds in ['mpi3d','smallnorb']:
        arrays={conf:[] for conf in CONFIGS};arrays.update(reference_limit=[],l2_selected=[])
        for seed in range(92000,92010):
            for conf in CONFIGS:
                arrays[conf].append(np.stack([load(folder(out,dict(dataset=ds,seed=seed,nc=nc),conf)/'evaluation.npz')['loss'] for nc in [4,8]]))
            for name,sn in [('reference_limit','reference_limit'),('l2_selected','l2')]:arrays[name].append(np.stack([load(APP/'original_evaluation'/f'{key(dict(dataset=ds,seed=seed,nc=nc))}.npz')[sn] for nc in [4,8]]))
        arrays={n:np.stack(v) for n,v in arrays.items()};ns,nc,no,E=next(iter(arrays.values())).shape;scale=400. if ds=='smallnorb' else 1.
        gen=np.random.default_rng(337119);draws={n:np.empty((reps,3)) for n in arrays}
        for b in range(reps):
            si=gen.integers(ns,size=ns);oi=gen.integers(no,size=no)
            for n,a in arrays.items():
                res=np.take(a[si],oi,axis=-2);draws[n][b]=[statistic(res),statistic(res[:,0:1]),statistic(res[:,1:2])]
        for n,a in arrays.items():
            for j,label in enumerate(['both','4','8']):
                point=statistic(a if j==0 else a[:,j-1:j]);dr=draws[n][:,j]
                base=arrays['gamma9_xi1'];ref=arrays['reference_limit'];bp=statistic(base if j==0 else base[:,j-1:j]);rp=statistic(ref if j==0 else ref[:,j-1:j])
                lo,hi=np.quantile(dr,[.025,.975]);bd=dr-draws['gamma9_xi1'][:,j];rd=dr-draws['reference_limit'][:,j]
                bl,bh=np.quantile(bd,[.025,.975]);rl,rh=np.quantile(rd,[.025,.975])
                summary.append(dict(dataset=ds,nc=label,configuration=n,risk_unit='degree^2' if ds=='smallnorb' else 'MSE',worst_risk=point*scale,ci_low=lo*scale,ci_high=hi*scale,
                    delta_vs_gamma9=(point-bp)*scale,delta9_ci_low=bl*scale,delta9_ci_high=bh*scale,delta_vs_reference_limit=(point-rp)*scale,delta_limit_ci_low=rl*scale,delta_limit_ci_high=rh*scale))
    csv_write(reportdir/'sensitivity_summary.csv',summary);csv_write(reportdir/'geometry_diagnostics.csv',geomrows);csv_write(reportdir/'solver_checks.csv',checks);csv_write(reportdir/'head_metrics.csv',full_rows)
    write(reportdir/'summary.json',summary)
    plots(reportdir,summary)
    text=['# CPU 参数敏感性实验','', '范围：两个数据集，split 0，nD=64，nC=4/8，十个原采样种子。','这是既有主实验条件下的事后敏感性分析，不是新对象划分或新的覆盖定理。',
          '40 个 gamma=9/xi 原预测头直接复用；其余 160 个头使用相同的冻结参考、校准统计和任务损失矩阵。','所有 200 个头固定后才开始新增测试评估；没有以测试结果选择 gamma 或半径。',
          'SmallNORB 风险和差值以 degree^2 展示，MPI3D 以 MSE 展示。区间为配对种子与对象 bootstrap 的逐项95%区间，不作同时覆盖解释。',
          '自适应 gamma 使用经验 xi，只是敏感性配置，不据此声称真实图像高概率覆盖。',
          '表中差值为当前配置减去比较配置；负值表示当前配置风险较低。']
    (reportdir/'READ_RESULTS_ZH.md').write_text('\n\n'.join(text)+'\n')
    write(out/'completion.json',dict(**status(out),reused=40,newly_optimized=160,source_inputs='frozen sufficient statistics from original completed study',versions=versions()))

def plots(reportdir,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'text.color':'black','axes.labelcolor':'black','xtick.color':'black','ytick.color':'black','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    for ds in ['mpi3d','smallnorb']:
        r={x['configuration']:x for x in rows if x['dataset']==ds and x['nc']=='both'}
        fig,ax=plt.subplots(figsize=(6,3.4));x=np.arange(5);val=np.array([r[n]['delta_vs_reference_limit'] for n in CONFIGS]);lo=np.array([r[n]['delta_limit_ci_low'] for n in CONFIGS]);hi=np.array([r[n]['delta_limit_ci_high'] for n in CONFIGS])
        # Percentile intervals need not contain the point estimate; draw endpoints directly.
        ax.vlines(x,lo,hi,color='black',linewidth=1);ax.scatter(x,val,color='black',s=16,zorder=3);ax.axhline(0,color='black',linestyle='--',linewidth=.8)
        ax.set_xticks(x,LABELS);ax.set_ylabel('Worst-environment risk minus reference limit'+(' (degree²)' if ds=='smallnorb' else ' (MSE)'));ax.set_title('SmallNORB' if ds=='smallnorb' else 'MPI3D-real');fig.tight_layout()
        fig.savefig(reportdir/f'{ds}_sensitivity.pdf');fig.savefig(reportdir/f'{ds}_sensitivity.png',dpi=200);plt.close(fig)

def export(out):
    dest=out.parent/'Sensitivity_CPU_v1_RESULTS.zip';tmp=dest.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and p.name!='.running.lock' and not p.name.endswith('.tmp'):z.write(p,'sensitivity_cpu_v1/'+str(p.relative_to(out)))
        for name in sorted([*read(APP/'MANIFEST.json'),'MANIFEST.json']):
            p=APP/name
            if p.is_file():z.write(p,'study_code/'+name)
    os.replace(tmp,dest);print('[EXPORT]',dest,flush=True);return dest

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['doctor','fit','run','status','report','export'])
    p.add_argument('--project',type=Path,default=APP.parent/'formal')
    p.add_argument('--out',type=Path,default=APP.parents[1]/'generated/sensitivity');p.add_argument('--max-new',type=int,help='Fit-only interruption; does not evaluate any new test scores')
    p.add_argument('--skip-feature-check',action='store_true',help='doctor only: inspect frozen fitting statistics without original T cache')
    a=p.parse_args();out=a.out.expanduser().resolve();project=a.project.expanduser().resolve()
    if out==APP or out.is_relative_to(APP/'snapshots') or out.is_relative_to(project):raise RuntimeError('Output must be outside original project and frozen source inputs')
    if a.command=='status':print(json.dumps(status(out),ensure_ascii=False,indent=2));return
    if a.command=='doctor':doctor(out,project,not a.skip_feature_check);return
    with lock(out):
        try:
            if a.command in ['fit','run']:
                if a.command=='run':doctor(out,project,True)
                fit_all(out,a.max_new)
                if a.command=='run' and status(out)['fitted']==200:evaluate_all(out,project);report(out);export(out)
            elif a.command=='report':prepare(out);report(out);export(out)
            elif a.command=='export':export(out)
            failure=out/'last_failure.json'
            if failure.exists():failure.unlink()
        except Exception as e:
            write(out/'last_failure.json',dict(command=a.command,error=repr(e),traceback=traceback.format_exc(),state=status(out)))
            try:export(out)
            except Exception:pass
            raise
    print(json.dumps(status(out),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
