from dataclasses import dataclass
import numpy as np
def sym(a):a=np.asarray(a,float);return (a+a.T)/2
def spd(a,name='matrix',allow_roundoff=False):
    a=sym(a);floor=0.
    try:np.linalg.cholesky(a)
    except np.linalg.LinAlgError:
        e=np.linalg.eigvalsh(a);scale=max(1.,float(np.max(np.abs(e))))
        if not allow_roundoff or e[0]<-1e-10*scale:raise ValueError(f'{name} is not positive definite: {e[0]}')
        floor=max(0.,1e-12*scale-e[0]);a=a+floor*np.eye(len(a));np.linalg.cholesky(a)
    return a,floor
def psd(a):
    e,u=np.linalg.eigh(sym(a));scale=max(1.,float(abs(e).max()))
    if e.min() < -1e-10*scale:raise ValueError('Indefinite quadratic; not a convex squared loss')
    return (u*np.maximum(e,0))@u.T
@dataclass
class Space:
    K:np.ndarray
    b:np.ndarray
    M:np.ndarray
    eps:float=1.
    def __post_init__(self):
        self.K,_=spd(self.K,'K');self.M,self.floor=spd(self.M,'M',True);self.b=np.asarray(self.b,float)
        if self.eps<=0:raise ValueError('epsilon must be positive')
        self.erm=np.linalg.solve(self.K,self.b)
        self.P=sym(self.K@np.linalg.solve(self.M,self.K)+self.eps**2*self.K)
        self.center=.5*(self.erm+np.linalg.solve(self.K+self.eps**2*self.M,self.b))
        # Stable radius: ERM is exactly on boundary; avoids subtraction of two large constants.
        z=self.erm-self.center;self.s2=float(z@self.P@z);self.singleton=np.linalg.norm(self.b)==0
        if not self.singleton and self.s2<=0:raise ValueError('Degenerate geometry')
        self.Pn=self.P/(1. if self.singleton else self.s2)
        self.hn=self.Pn@self.center;self.rn=float(self.center@self.Pn@self.center-1)
        self.L=np.linalg.cholesky(self.Pn) if not self.singleton else np.eye(len(self.b))
    def constraint(self,w):
        if self.singleton:return float(np.linalg.norm(w))
        z=w-self.center;return float(z@self.Pn@z-1)
    def recover(self,w):
        a=self.b-self.K@w
        if np.linalg.norm(a)<=1e-10*max(1,np.linalg.norm(self.b)):G=np.zeros_like(self.K)
        else:
            den=self.eps**2*float(w@a)
            if den<=0:raise RuntimeError('Nonzero action has nonpositive realization denominator')
            G=np.outer(a,a)/den
        ev,U=np.linalg.eigh(self.M);Mi=(U/np.sqrt(ev))@U.T
        mine=float(np.linalg.eigvalsh(sym(G)).min());top=float(np.linalg.eigvalsh(sym(Mi@G@Mi)).max())
        rec=np.linalg.solve(self.K+self.eps**2*G,self.b)
        out={'realizer_error':float(np.linalg.norm(rec-w)/max(1,np.linalg.norm(w))),
             'envelope_relative_eigenvalue':top,'realizer_min_eigenvalue':mine,
             'feasibility':max(0.,self.constraint(w)),'realizer_rank':int(np.linalg.matrix_rank(G,tol=1e-8)),'M_numerical_floor':self.floor}
        if out['realizer_error']>1e-6 or out['feasibility']>1e-6 or top>1+1e-6 or mine < -1e-8:raise RuntimeError(str(out))
        return G,out
    def width(self,C,n):return float(np.sqrt(max(0,self.s2*np.trace(np.linalg.solve(self.P,C)))/n))
def envelope(B,xi,gamma=9.):
    if gamma<=1 or xi<0:raise ValueError('Invalid envelope parameters')
    return spd(gamma*B@B.T+gamma/(gamma-1)*xi**2*np.eye(len(B)),'envelope',True)[0]
def estimate_envelope(z,delta=.05,gamma=9.):
    n,E,d=z.shape;k=E-1
    if n<2:raise ValueError('At least two calibration blocks required')
    diff=z[:,1:]-z[:,:1];mean=diff.mean(0);var=float(np.sum((diff-mean)**2)/(d*k*n*(n-1)))
    xi=np.sqrt(var)*(np.sqrt(d)+np.sqrt(k)+np.sqrt(2*np.log(2/delta)))
    B=mean.T;M=envelope(B,xi,gamma)
    return M,{'Bhat':B,'entry_variance_proxy':var,'xi':xi,'n_C':n,'m_fit':n*k,
              'isotropic_floor_trace_fraction':float((gamma/(gamma-1)*xi**2*d)/np.trace(M))}
def controls(K,M,rng,count=5):
    e,U=np.linalg.eigh(K);root=(U*np.sqrt(e))@U.T;inv=(U/np.sqrt(e))@U.T;T=sym(inv@M@inv)
    iso=root@(np.trace(T)/len(T)*np.eye(len(T)))@root;out={'ISO_KTRACE_ENV':sym(iso)}
    for j in range(count):
        Q,R=np.linalg.qr(rng.normal(size=T.shape));Q=Q*np.where(np.diag(R)>=0,1.,-1.)
        out[f'ROT_ENV_{j}']=sym(root@Q@T@Q.T@root)
    return out
