"""Closed large-envelope limit; only reference moments and task moments enter fitting."""
from __future__ import annotations
import numpy as np
class LimitSpace:
    def __init__(self,K,b):
        self.K=(np.asarray(K,float)+np.asarray(K,float).T)/2;self.b=np.asarray(b,float)
        np.linalg.cholesky(self.K);self.erm=np.linalg.solve(self.K,self.b);self.center=self.erm/2
        self.s2=float(self.erm@self.K@self.erm/4);self.singleton=bool(np.linalg.norm(self.b)==0)
        if not self.singleton and self.s2<=0:raise ValueError('Reference limit radius is numerically zero')
        self.P=self.K;self.Pn=self.K/(1. if self.singleton else self.s2);self.hn=self.Pn@self.center
        self.rn=float(self.center@self.Pn@self.center-1);self.L=np.linalg.cholesky(self.Pn)
    def constraint(self,w):
        if self.singleton:return float(np.linalg.norm(w))
        z=w-self.center;return float(z@self.Pn@z-1)

def fit_limit(K,b,Q,cross,q,solve_maxquad):
    K=np.asarray(K,float);b=np.asarray(b,float);Q=np.asarray(Q,float);cross=np.asarray(cross,float);q=np.asarray(q,float)
    if Q.shape!=(len(q),len(b),len(b)) or cross.shape!=(len(q),len(b)):raise ValueError('Task moment shape mismatch')
    space=LimitSpace(K,b)
    if space.singleton:
        return np.zeros_like(b),{'solver':'exact_singleton','primary_objective':float(q.max()),'signed_gap':0.,'gap_relative':0.,'feasibility':0.,'stationarity':None,'stationarity_scope':'not applicable to degenerate singleton constraint','finite_realizer':'not applicable: limit closure'}
    w,audit=solve_maxquad(Q,cross,q,space=space)
    pi=np.asarray(audit['environment_dual_weights']);lam=float(audit['geometry_multiplier_normalized'])
    if pi.min() < -1e-10 or abs(pi.sum()-1)>1e-8 or lam<0:raise RuntimeError('Invalid multipliers')
    H=np.einsum('e,eij->ij',pi,Q)+lam*space.Pn;H=(H+H.T)/2;h=pi@cross+lam*space.hn
    e,U=np.linalg.eigh(H);cut=1e-12*max(1,float(abs(e).max()));keep=e>cut;hb=U.T@h
    if e.min()<-1e-9 or np.linalg.norm(hb[~keep])>1e-7*max(1,np.linalg.norm(h)):raise RuntimeError('Independent dual range check failed')
    dual=float(pi@q+lam*space.rn-np.sum(hb[keep]**2/e[keep]));risk=np.einsum('i,eij,j->e',w,Q,w)-2*cross@w+q;primal=float(risk.max())
    gap=(primal-dual)/max(1,abs(primal));station=float(np.linalg.norm(H@w-h)/max(1,np.linalg.norm(h)));feas=max(0.,space.constraint(w))
    if abs(gap)>1e-6 or station>1e-5 or feas>1e-6:raise RuntimeError(f'Independent limit check failed: gap={gap}, stationarity={station}, feasibility={feas}')
    audit=dict(audit);audit.update(independent_dual_objective=dual,independent_signed_gap=primal-dual,independent_gap_relative=gap,
        independent_stationarity=station,independent_feasibility=feas,original_limit_constraint=float(w@K@w-b@w),
        finite_realizer='not applicable: closed large-envelope limit; no finite G claimed',fit_uses_calibration=False,fit_uses_validation=False)
    return w,audit
