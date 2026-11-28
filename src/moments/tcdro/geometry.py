from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq

def sym(a):return (np.asarray(a,float)+np.asarray(a,float).T)/2

@dataclass
class Attainable:
    K: np.ndarray
    b: np.ndarray
    M: np.ndarray
    epsilon: float

    def __post_init__(self):
        self.K=sym(self.K);self.M=sym(self.M);self.b=np.asarray(self.b,float)
        if self.epsilon<=0:raise ValueError('epsilon must be positive')
        np.linalg.cholesky(self.K);np.linalg.cholesky(self.M)
        self.erm=np.linalg.solve(self.K,self.b)
        self.P=sym(self.K@np.linalg.solve(self.M,self.K)+self.epsilon**2*self.K)
        self.h=self.K@np.linalg.solve(self.M,self.b)+self.epsilon**2*self.b/2
        self.r=float(self.b@np.linalg.solve(self.M,self.b))
        self.center=np.linalg.solve(self.P,self.h)
        self.radius2=float(self.h@self.center-self.r)
        self.singleton=bool(np.linalg.norm(self.b)==0)
        if not self.singleton and self.radius2<=0:raise ValueError('Numerically degenerate ellipsoid')
        self.scale=max(self.radius2,np.finfo(float).tiny)
        self.Pn=self.P/self.scale;self.hn=self.h/self.scale;self.rn=self.r/self.scale
        self.L=np.linalg.cholesky(self.P/self.scale)

    def constraint(self,w):
        if self.singleton:return float(np.linalg.norm(w))
        d=np.asarray(w)-self.center
        return float(np.dot(self.L.T@d,self.L.T@d)-1)

    def recover(self,w,tol=3e-6):
        w=np.asarray(w,float);a=self.b-self.K@w
        if np.linalg.norm(a)<=1e-10*max(1,np.linalg.norm(self.b)):
            G=np.zeros_like(self.K)
        else:
            den=self.epsilon**2*float(w@a)
            if den<=0:raise RuntimeError('Nonpositive realizer denominator at a nonzero action')
            G=np.outer(a,a)/den
        ew,ev=np.linalg.eigh(self.M)
        root=(ev/np.sqrt(ew))@ev.T
        top=float(np.linalg.eigvalsh(sym(root@G@root)).max())
        recovered=np.linalg.solve(self.K+self.epsilon**2*G,self.b)
        audit={'feasibility_residual':max(0.,self.constraint(w)),
            'envelope_relative_eigenvalue':top,'realizer_error':float(np.linalg.norm(recovered-w)/max(1,np.linalg.norm(w))),
            'realizer_rank':int(np.linalg.matrix_rank(G,tol=1e-8))}
        if audit['feasibility_residual']>tol or top>1+tol or audit['realizer_error']>tol:
            raise RuntimeError(f'Realizer check failed: {audit}')
        return G,audit

def envelope(Bhat,xi,gamma=9.):
    if gamma<=1 or xi<=0:raise ValueError('gamma>1 and xi>0 required')
    return sym(gamma*(Bhat@Bhat.T)+(gamma/(gamma-1))*xi**2*np.eye(len(Bhat)))

def stable_hessian(H,K):
    floor=float(np.linalg.eigvalsh(K).min())/2
    shift=max(0.,floor-float(np.linalg.eigvalsh(sym(H)).min()))
    return sym(H)+shift*np.eye(len(K)),shift

def solve_quadratic(space,H,c,q=0.,tol=1e-9):
    """Exact scalar dual path, feasible-side bisection, global primal-dual gap."""
    H=sym(H);c=np.asarray(c,float);np.linalg.cholesky(H)
    if space.singleton:return np.zeros_like(c),{'dual_gap':0.,'multiplier':0.}
    def path(lam):return np.linalg.solve(H+lam*space.Pn,c+lam*space.hn)
    w=path(0.)
    if space.constraint(w)<=0:
        return w,{'dual_gap':0.,'multiplier':0.,'solver':'scalar-dual'}
    hi=1.
    while space.constraint(path(hi))>0:
        hi*=2
        if hi>1e20:raise RuntimeError('Could not bracket geometry multiplier')
    lo=0.
    for _ in range(160):
        mid=(lo+hi)/2;w=path(mid)
        if space.constraint(w)>0:lo=mid
        else:hi=mid
        w=path(hi);gap=max(0.,-hi*space.constraint(w))
        if gap<=tol*max(1.,abs(float(w@H@w-2*c@w+q))):break
    primal=float(w@H@w-2*c@w+q)
    dual=float(q+hi*space.rn-(c+hi*space.hn)@w)
    audit={'dual_gap':max(0.,primal-dual),'dual_gap_relative':max(0.,primal-dual)/max(1.,abs(primal)),
        'multiplier':hi,'primal_objective':primal,'dual_objective':dual,'solver':'scalar-dual'}
    if audit['dual_gap_relative']>3e-6:raise RuntimeError(f'Quadratic solve did not meet tolerance: {audit}')
    return w,audit

def solve_environments(space,Q,C,q,nominal=None,limit=None,tol=3e-6):
    """Convex max-MSE QCQP, with an independently evaluated dual lower bound."""
    import cvxpy as cp
    Q=np.asarray(Q,float);C=np.asarray(C,float);q=np.asarray(q,float)
    if space.singleton:return np.zeros_like(space.b),{'dual_gap_relative':0.,'solver':'singleton'}
    w=cp.Variable(len(space.b));t=cp.Variable()
    env=[cp.quad_form(w,cp.psd_wrap(sym(a)))-2*c@w+v<=t for a,c,v in zip(Q,C,q)]
    gc=cp.sum_squares(space.L.T@(w-space.center))<=1
    cons=env+[gc];nc=None
    if nominal is not None:
        N,n,z=nominal
        nc=cp.quad_form(w,cp.psd_wrap(sym(N)))-2*n@w+z<=limit
        cons.append(nc)
    problem=cp.Problem(cp.Minimize(t),cons);errors=[]
    for solver,kwargs in [('CLARABEL',{'tol_gap_abs':1e-10,'tol_gap_rel':1e-10,'tol_feas':1e-10,'max_iter':300}),
                          ('SCS',{'eps':1e-8,'max_iters':100000})]:
        try:
            problem.solve(solver=solver,**kwargs)
            if problem.status not in ('optimal','optimal_inaccurate'):raise RuntimeError(problem.status)
            ww=np.asarray(w.value,float).reshape(-1)
            p=np.maximum(np.array([float(np.asarray(x.dual_value).item()) for x in env]),0.)
            if p.sum()<=0:raise RuntimeError('Invalid environment dual weights')
            p=p/p.sum();lam=max(0.,float(np.asarray(gc.dual_value).item()));nu=max(0.,float(np.asarray(nc.dual_value).item())) if nc is not None else 0.
            A=sym(np.einsum('e,eij->ij',p,Q)+lam*space.Pn)
            b=p@C+lam*space.hn;r=float(p@q+lam*space.rn)
            if nc is not None:A+=nu*N;b+=nu*n;r+=nu*(z-limit)
            eig,U=np.linalg.eigh(sym(A));cut=1e-12*max(1.,abs(eig).max());keep=eig>cut
            vb=U.T@b
            if np.linalg.norm(vb[~keep])>1e-7:raise RuntimeError('Dual range condition failed')
            dual=float(r-np.sum(vb[keep]**2/eig[keep]))
            risks=np.einsum('i,eij,j->e',ww,Q,ww)-2*C@ww+q;primal=float(risks.max())
            feasibility=max(0.,space.constraint(ww))
            if nc is not None:feasibility=max(feasibility,float(ww@N@ww-2*n@ww+z-limit)/max(1.,abs(limit)))
            # Move toward the known feasible ERM by a minute amount only if conic rounding escaped.
            if feasibility>1e-9:
                for a in [1e-9,1e-8,1e-7,1e-6]:
                    v=(1-a)*ww+a*space.erm
                    gf=space.constraint(v)
                    nf=0. if nc is None else float(v@N@v-2*n@v+z-limit)/max(1.,abs(limit))
                    if max(gf,nf)<=1e-10:ww=v;break
                risks=np.einsum('i,eij,j->e',ww,Q,ww)-2*C@ww+q;primal=float(risks.max())
                feasibility=max(0.,space.constraint(ww),0. if nc is None else float(ww@N@ww-2*n@ww+z-limit)/max(1.,abs(limit)))
            gap=max(0.,primal-dual)/max(1.,abs(primal))
            if gap>tol or feasibility>tol:raise RuntimeError(f'gap={gap}, feasibility={feasibility}')
            station=float(np.linalg.norm(A@ww-b)/max(1.,np.linalg.norm(b)))
            return ww,{'solver':solver,'solver_status':problem.status,'dual_gap_relative':gap,
                'dual_gap':max(0.,primal-dual),'primal_objective':primal,'dual_objective':dual,
                'stationarity_relative':station,'feasibility_residual':feasibility,
                'environment_dual_weights':p.tolist(),'geometry_multiplier':lam,'nominal_multiplier':nu}
        except Exception as e:errors.append(f'{solver}: {e}')
    raise RuntimeError('All convex solvers failed: '+'; '.join(errors))
