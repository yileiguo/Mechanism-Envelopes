from __future__ import annotations
import csv,hashlib,json,os,time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def code_hash():
    h=hashlib.sha256()
    h.update((ROOT/'run.py').read_bytes())
    for folder in ['confirm','vendor/ecdro']:
        for p in sorted((ROOT/folder).glob('*.py')):h.update(str(p.relative_to(ROOT)).encode());h.update(p.read_bytes())
    return h.hexdigest()
def atomic_json(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp')
    t.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8');os.replace(t,p)
def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def csv_write(path,rows):
    if not rows:return
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def csv_read(path):
    with Path(path).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def lock(out,plan):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    settings={'protocol':plan,'code_sha256':code_hash()}
    fp=hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()
    path=out/'study_lock.json'
    if path.exists():
        if read_json(path)['fingerprint']!=fp:raise ValueError('Protocol/code/input changed. Choose a NEW output directory.')
    else:atomic_json(path,{'fingerprint':fp,'settings':settings})
    return fp
def save_selected(out,case_id,selected,audit,context,fp):
    out=Path(out)/'selected';out.mkdir(exist_ok=True)
    arrays={'w':np.stack([r['head'].w for r in selected]),'b':np.array([r['head'].b for r in selected])}
    if 'true_B' in context:arrays['true_B']=context.pop('true_B')
    path=out/(case_id+'.npz');tmp=path.with_name(path.stem+'.tmp.npz')
    np.savez_compressed(tmp,**arrays);os.replace(tmp,path)
    rows=[]
    for r in selected:rows.append({**{k:v for k,v in r.items() if k!='head'},'params':r['head'].params})
    atomic_json(out/(case_id+'.json'),{'fingerprint':fp,'models':rows,'audit':audit,
        'context':context,'weights_sha256':digest(path),'test_opened_during_selection':False})
def load_selected(out,case_id,fp):
    path=Path(out)/'selected'/(case_id+'.json');r=read_json(path)
    p=path.with_suffix('.npz')
    if r['fingerprint']!=fp or digest(p)!=r['weights_sha256']:raise ValueError('Selected artifact mismatch')
    return r,np.load(p,allow_pickle=False)
def status(out,stage,done,total):
    atomic_json(Path(out)/'status.json',{'stage':stage,'completed':done,'total':total,'updated_unix':time.time()})


def measured_observation(z,y,groups,roles,n_fit,seed,epsilon=1.,n_prediction=300,n_mechanism=64):
    """Grouped z=(poses,environments,d), scalar labels, disjoint role masks."""
    from .core import Head
    k=z.shape[1]-1;d=z.shape[-1]
    rng=np.random.default_rng(np.random.SeedSequence([seed,7781]))
    cal=rng.permutation(np.flatnonzero(roles=='calibration'))
    val=rng.permutation(np.flatnonzero(roles=='validation'))
    if len(cal)<n_fit or len(val)<n_prediction+n_mechanism:raise ValueError('Insufficient independent paired groups for fixed protocol')
    fit=cal[:n_fit];pv=val[:n_prediction];mv=val[n_prediction:n_prediction+n_mechanism]
    nominal=np.r_[z[roles=='train',0],z[fit,0]];target=np.r_[y[roles=='train'],y[fit]]
    D=(z[fit,1:]-z[fit,0,None,:]).reshape(-1,d);Z=np.tile(np.eye(k),(n_fit,1))
    Dv=(z[mv,1:]-z[mv,0,None,:]).reshape(-1,d);Zv=np.tile(np.eye(k),(n_mechanism,1))
    Bhat=D.reshape(n_fit,k,d).mean(0).T
    def nominal_score(m):return float(np.mean((m.predict(z[pv,0])-y[pv])**2))
    def score(m):return max([nominal_score(m)]+[float(np.mean((m.predict(z[mv,j])-y[mv])**2)) for j in range(1,k+1)])
    def reconstruction(B):return float(np.mean((Zv@B.T-Dv)**2))
    residual=D-Z@Bhat.T
    sigma2=float(np.sum(residual**2)/(d*k*(n_fit-1))) if n_fit>1 else float(np.mean(D**2))
    paired=z[fit,1:].reshape(-1,d);py=np.repeat(y[fit],k)
    obs={'x':nominal,'y':target,'Bhat':Bhat,'score':score,'nominal_score':nominal_score,
        'reconstruction_score':reconstruction,'cal_x':paired,'cal_y':py,'cal_z':Z,
        'epsilon':epsilon,'noise_entry_sd':np.sqrt(max(sigma2,0)/n_fit),
        'noise_kind':'within-pose residual proxy, white-noise optimality not assumed',
        'groups':[(nominal,target)]+[(z[fit,j],y[fit]) for j in range(1,k+1)]}
    audit={'fit_independent_poses':n_fit,'fit_pairs':k*n_fit,'mechanism_validation_poses':n_mechanism,
        'mechanism_validation_pairs':k*n_mechanism,'prediction_validation_poses':n_prediction,
        'fit_indices':fit.tolist(),'prediction_validation_indices':pv.tolist(),'mechanism_validation_indices':mv.tolist(),
        'noise_proxy_entry_sd':obs['noise_entry_sd'],'known_environment_count':k+1}
    return obs,audit


def evaluate_measured(z,y,objects,records,W,b,scale=1.):
    """Max AFTER averaging objects for each model, preserving shared environments."""
    object_ids=np.unique(objects);M=len(records);L=z.shape[1]
    mse=np.empty((M,len(object_ids),L))
    for j,o in enumerate(object_ids):
        ix=objects==o
        for e in range(L):
            r=z[ix,e]@W.T+b-y[ix,None];mse[:,j,e]=np.mean(r*r,axis=0)
    all_lights=mse.mean(axis=1);rows=[]
    base=next(i for i,r in enumerate(records) if r['method']=='ERM' and r['tau'] is None)
    for i,r in enumerate(records):
        tau=r['tau'];nom=float(all_lights[i,0]);worst=float(all_lights[i].max())
        rows.append({k:v for k,v in r.items() if k not in ['params']}|{
            'nominal_mse':scale*nom,'average_mse':scale*float(all_lights[i].mean()),'worst_mse':scale*worst,
            'test_nominal_budget_violated':bool(tau is not None and nom>(1+tau)*all_lights[base,0]+1e-10)})
    return rows,scale*mse,object_ids
