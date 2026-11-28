from pathlib import Path
import time
import numpy as np
from common import plan,key,old_folder,protocol_inputs,counts
from data_adapter import FrozenFeatureStore
from limit_solver import fit_limit

def verify_record(io,folder,name):
    record=io.read(folder/name)
    for f,sha in record['files'].items():
        p=(folder/f).resolve()
        if not p.is_relative_to(folder.resolve()) or io.digest(p)!=sha:raise RuntimeError('Attribution result hash mismatch: '+str(p))
    return record
def seal(io,folder,name,files,**extra):
    io.write(folder/name,dict(files={f:io.digest(folder/f) for f in files},**extra))
def prepare(io,paths,formal,original_lock,out):
    spec,assets,samples=protocol_inputs(io,paths,formal,original_lock)
    print('[CHECK] Verifying frozen feature hashes and metadata (no encoder)',flush=True)
    store=FrozenFeatureStore(io,paths,assets);spec['source_features_sha256']=store.inputs
    out.mkdir(parents=True,exist_ok=True);io.lock_spec(out/'study_lock.json',spec)
    for (ds,f),a in assets.items():io.lock_spec(out/'references'/f'{ds}_fold{f}.json',a)
    return spec,assets,samples,store
def original_inputs_unchanged(io,spec):
    inputs=dict(spec['source_case_and_reference_sha256']);inputs.update(spec['source_features_sha256'])
    for p,sha in inputs.items():
        if io.digest(Path(p))!=sha:raise RuntimeError('Original source changed during run: '+p)
    if io.code_hash()!=spec['source_code']:raise RuntimeError('Original source code changed during run')

def fit_one(io,out,c,a,sample,store):
    from mdlab.data import observed_moments
    from mdlab.solvers import maxquad
    folder=out/'heads'/key(c)
    if (folder/'fit_done.json').exists():verify_record(io,folder,'fit_done.json');return False
    started=time.monotonic();D=store.sample(c['dataset'],c['fold'],sample)
    K=np.asarray(a['K'],float);b=np.asarray(a['b'],float);xm=np.asarray(a['xm'],float);ym=float(a['ym'])
    Q,cross,q=observed_moments(D,xm,ym)
    # This call receives only R moments and D moments. No C, V, M, or test scores.
    w,audit=fit_limit(K,b,Q,cross,q,maxquad);bias=float(ym-xm@w)
    io.npz(folder/'fit.npz',w=w,bias=bias,K=K,b=b,xm=xm,ym=ym,Q=Q,cross=cross,q=q)
    io.write(folder/'fit.json',dict(case=c,method='REFERENCE_LIMIT',audit=audit,task_sample=sample,
        fitting_inputs=['frozen R projection and moments','saved D paired blocks and labels'],
        hyperparameter_search=False,finite_mechanism_recovery=False,seconds=time.monotonic()-started))
    seal(io,folder,'fit_done.json',['fit.npz','fit.json'],case=c,frozen_without_test=True)
    return True

def old_comparisons(io,formal,c,z,y,obj,objects,Q,cross,q,wlimit):
    from mdlab.solvers import risk
    all_losses=[];all_w=[];all_bias=[];methods=None;checks=[]
    for nc in [4,8]:
        old=old_folder(formal,c,nc);sel=io.read(old/'selection.json')
        with np.load(old/'selected.npz',allow_pickle=False) as p:W=p['W'].copy();bias=p['bias'].copy()
        with np.load(old/'test_losses.npz',allow_pickle=False) as p:
            names=p['methods'].astype(str);loss=p['loss'].copy();oo=p['objects'].copy()
        if methods is None:methods=names
        if not np.array_equal(names,methods) or not np.array_equal(oo,objects):raise RuntimeError('Original test method/object order mismatch')
        if [m['method'] for m in sel['models']]!=list(names):raise RuntimeError('Original model order mismatch')
        # Re-evaluate selected mechanism predictions on the new adapter's frozen T.
        mi=list(names).index('MECH_ENV');pred=z@W[mi]+float(bias[mi]);err=(pred-y[:,None])**2
        fresh=np.stack([err[obj==o].mean(0) for o in objects])
        if not np.allclose(fresh,loss[mi],atol=1e-8,rtol=1e-8):raise RuntimeError('Frozen test loss reproduction failed (PCA/labels/objects)')
        group=list(names).index('TASK_GROUP_FIXED');ref=list(names).index('REF_ERM')
        train=np.array([risk(w,Q,cross,q).max() for w in W]);fl=float(risk(wlimit,Q,cross,q).max())
        tol=3e-6*max(1.,abs(fl),abs(train[ref]))
        order=sel['context']['order']['MECH_ENV']
        for actual,recorded in [(train[group],order['unconstrained']),(train[mi],order['constrained']),(train[ref],order['reference'])]:
            if abs(actual-recorded)>1e-8*max(1,abs(actual)):raise RuntimeError('D moment/object weighting reproduction failed')
        violations=[max(0.,float(train[group]-fl)),max(0.,float(fl-train[mi])),max(0.,float(train[mi]-train[ref]))]
        if max(violations)>tol:raise RuntimeError('Nested training objectives violated beyond solver tolerance')
        checks.append(dict(nc=nc,group=float(train[group]),limit=fl,mech=float(train[mi]),reference=float(train[ref]),
            max_order_violation=max(violations),order_tolerance=tol,test_reproduction_max_abs=float(abs(fresh-loss[mi]).max())))
        all_losses.append(loss);all_w.append(W);all_bias.append(bias)
    return methods,np.stack(all_losses),np.stack(all_w),np.stack(all_bias),checks

def evaluate_cached(store,c,T,w,bias):
    """Direct predictions checked against object quadratics, computed once per frozen T role."""
    from mdlab.data import observed_moments
    from mdlab.solvers import risk
    objects=np.unique(T['obj']);pred=T['z']@w+bias;err=(pred-T['y'][:,None])**2
    loss=np.stack([err[T['obj']==o].mean(0) for o in objects])
    if not hasattr(store,'evaluation_moments'):store.evaluation_moments={}
    ck=(c['dataset'],c['fold'])
    if ck not in store.evaluation_moments:
        store.evaluation_moments[ck]=[observed_moments(dict(z=T['z'][T['obj']==o],y=T['y'][T['obj']==o],obj=T['obj'][T['obj']==o]),np.zeros(len(w)),0,True) for o in objects]
    direct_check=np.stack([risk(np.r_[w,bias],*m) for m in store.evaluation_moments[ck]])
    if not np.allclose(loss,direct_check,atol=1e-8,rtol=1e-8):raise RuntimeError('Direct versus cached quadratic evaluation mismatch')
    ev=loss.mean(0);metrics=dict(test_worst_mse=float(ev.max()),test_mean_mse=float(ev.mean()),test_nominal_mse=float(ev[0]))
    if c['dataset']=='smallnorb':metrics.update({k.replace('mse','degree2'):v*400 for k,v in list(metrics.items())})
    else:
        acc=np.stack([((pred[T['obj']==o]>=0)==(T['y'][T['obj']==o,None]>0)).mean(0) for o in objects]).mean(0)
        metrics['test_worst_accuracy']=float(acc.min())
    return metrics,loss,objects

def evaluate_one(io,out,formal,c,a,store):
    folder=out/'heads'/key(c);verify_record(io,folder,'fit_done.json')
    if (folder/'done.json').exists():verify_record(io,folder,'done.json');return False
    with np.load(folder/'fit.npz',allow_pickle=False) as p:
        w=p['w'].copy();bias=float(p['bias']);Q=p['Q'].copy();cross=p['cross'].copy();q=p['q'].copy()
    T=store.role(c['dataset'],c['fold'],'T');metrics,loss,objects=evaluate_cached(store,c,T,w,bias)
    methods,oldloss,oldW,oldbias,checks=old_comparisons(io,formal,c,T['z'],T['y'],T['obj'],objects,Q,cross,q,w)
    io.npz(folder/'evaluation.npz',loss=loss,objects=objects,old_methods=methods,old_loss=oldloss,old_W=oldW,old_bias=oldbias)
    io.write(folder/'evaluation.json',dict(case=c,metrics=metrics,training_order=checks,
        all_240_heads_frozen_before_test=True,fit_sha256=io.digest(folder/'fit_done.json')))
    seal(io,folder,'done.json',['fit_done.json','fit.json','fit.npz','evaluation.npz','evaluation.json'],case=c,paper_results=True)
    return True

def run(io,paths,formal,original_lock,out,max_heads=None):
    from reporting import report,export_results
    with io.Lock(out/'.run.lock'):
        spec,assets,samples,store=prepare(io,paths,formal,original_lock,out);totalfit=0
        for c in plan():
            if max_heads is not None and totalfit>=max_heads:break
            try:
                changed=fit_one(io,out,c,assets[c['dataset'],c['fold']],samples[key(c)],store)
                if changed:totalfit+=1;print(f"[FIT] {counts(io,out)['fitted']}/240 {key(c)}",flush=True)
            except Exception as e:
                io.write(out/'last_failure.json',dict(phase='fit',case=c,error=repr(e)));raise
        if counts(io,out)['fitted']!=240:
            original_inputs_unchanged(io,spec);print('[PAUSED] Pilot fit only; T remains closed. Resume with run (without --max-heads).',flush=True);return
        # Verify every frozen weight archive before opening the test gate.
        fits={}
        for c in plan():
            folder=out/'heads'/key(c);verify_record(io,folder,'fit_done.json');fits[key(c)]=io.digest(folder/'fit_done.json')
        io.lock_spec(out/'all_heads_frozen.json',dict(count=240,fit_record_sha256=fits,selection_uses_test=False))
        store.enable_test(True)
        for c in plan():
            try:
                if evaluate_one(io,out,formal,c,assets[c['dataset'],c['fold']],store):print(f"[EVAL] {counts(io,out)['evaluated']}/240 {key(c)}",flush=True)
            except Exception as e:
                io.write(out/'last_failure.json',dict(phase='evaluation',case=c,error=repr(e)));raise
        original_inputs_unchanged(io,spec)
        io.write(out/'completion.json',dict(**counts(io,out),original_inputs_unchanged=True,source_code_unchanged=True,
            analysis_status='post-hoc attribution diagnostic; no new hyperparameter selection'))
        if (out/'last_failure.json').exists():(out/'last_failure.json').unlink()
        report(io,out);export_results(io,out)
