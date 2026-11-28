"""Fitters see observed R/C/D only; independent V is used by choose()."""
import numpy as np
from . import io
from .geometry import Space,estimate_envelope,controls
from .solvers import maxquad,risk,choose,pooled,weighted_rows,moments,anchor,w2,predict_params
from .data import observed_moments
RIDGE=np.r_[0.,10.**np.linspace(-6,2,13)]
def candidate(w,audit,strength=0.,params=None):return dict(w=w,audit=audit,strength=float(strength),params=params or {})
def core_baselines(d):
    D=observed_moments(d['D'],d['xm'],d['ym']);V=observed_moments(d['V'],d['xm'],d['ym']);dim=len(d['b'])
    w=np.linalg.solve(d['K'],d['b']);out={'REF_ERM':candidate(w,{'solver':'reference_normal_equation'})}
    w,a=maxquad(*pooled(D));out['TASK_ERM_FIXED']=candidate(w,a)
    candidates=[]
    for lam in RIDGE:
        w,a=maxquad(*D,penalty=float(lam)*np.eye(dim));candidates.append(candidate(w,a,lam,{'lambda':lam}))
    out['TASK_GROUP_FIXED']=candidates[0];out['TASK_GROUP_L2_FIXED'],trace=choose(candidates,V)
    return out,{'ridge_candidates':trace}
def constrained(d,M,rotations=True,gaussian=False):
    mats={'MECH_ENV':M};iso=controls(d['K'],M,io.rng(d.get('dataset_id',0),d.get('fold',0),d.get('seed',0),888),5 if rotations else 0);mats.update(iso)
    D=observed_moments(d['D'],d['xm'],d['ym']);out={}
    for name,m in mats.items():
        space=Space(d['K'],d['b'],m,d['eps']);w,a=maxquad(*D,space=space);G,rec=space.recover(w);a.update(rec)
        a['complexity_proxy']=space.width(D[0].mean(0),len(d['D']['y']));a['geometry_center_norm']=float(np.linalg.norm(space.center));a['geometry_radius_squared']=space.s2
        out[name]=candidate(w,a,params={'epsilon':d['eps'],'M':m,'realizer_G':G})
    return out

def external(d):
    D=observed_moments(d['D'],d['xm'],d['ym'],True);V=observed_moments(d['V'],d['xm'],d['ym'],True)
    C=observed_moments(d['C'],d['xm'],d['ym'],True);dim=len(d['b']);pen=np.diag(np.r_[np.ones(dim),0.])
    out={};traces={}
    cand=[]
    for lam in RIDGE:
        w,a=maxquad(*D,penalty=lam*pen,free_intercept=True);cand.append(candidate(w,a,lam,{'lambda':lam}))
    out['TASK_GROUP_L2_FREE'],traces['TASK_GROUP_L2_FREE']=choose(cand,V)
    # Free intercept is a separate coordinate and is never penalized.
    X,y,wt=weighted_rows(d['D']['z'],d['D']['y'],d['D']['obj'],True)
    cand=[]
    for rho in np.r_[0.,10.**np.linspace(-5,1,13)]:
        if rho==0:w,a=maxquad(*pooled(D),free_intercept=True)
        else:w,a=w2(X,y,wt,rho)
        cand.append(candidate(w,a,rho,{'rho':rho}))
    out['TASK_W2_FREE'],traces['TASK_W2_FREE']=choose(cand,V)
    cand=[]
    for extra in np.r_[0.,10.**np.linspace(-3,4,13)]:
        w,a=maxquad(*anchor(X,y,wt,extra),free_intercept=True);cand.append(candidate(w,a,extra,{'gamma_anchor':1+extra}))
    out['TASK_ANCHOR_FREE'],traces['TASK_ANCHOR_FREE']=choose(cand,V)
    cand=[];DP=pooled(D);CP=pooled(C)
    for alpha in [0.,.1,1.,10.]:
        for lam in RIDGE:
            m=tuple(a+alpha*b for a,b in zip(DP,CP));w,a=maxquad(*m,penalty=lam*pen,free_intercept=True)
            cand.append(candidate(w,a,lam,{'C_weight':alpha,'lambda':lam}))
    out['PAIRED_AUGMENT_FREE'],traces['PAIRED_AUGMENT_FREE']=choose(cand,V)
    return out,traces

def check_order(models,d):
    D=observed_moments(d['D'],d['xm'],d['ym']);f=lambda w:float(risk(np.asarray(w),*D).max())
    uncon=f(models['TASK_GROUP_FIXED']['w']);ref=f(models['REF_ERM']['w'])
    vals={}
    for name,m in models.items():
        if name.endswith('_ENV') or name.startswith('ROT_ENV_'):
            val=f(m['w']);tol=2e-6*max(1,abs(ref),abs(val))
            if val < uncon-tol or val>ref+tol:raise RuntimeError(f'Nested optimization order failed: {name}')
            vals[name]=dict(unconstrained=uncon,constrained=val,reference=ref)
    return vals
