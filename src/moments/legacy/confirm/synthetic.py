from __future__ import annotations
import numpy as np


def observation(seed,spectrum,m,noise=.8):
    """New independent Gaussian confirmation, same nominal family as prior study."""
    d,k,ep=40,12,1.2
    rng=np.random.default_rng(np.random.SeedSequence([seed,1,12345]))
    a=np.zeros(d);a[0]=1;a[1:9]=1;sd=np.ones(d);sd[1:13]=.35
    def sample(n):
        y=rng.normal(size=n);x=y[:,None]*a+rng.normal(size=(n,d))*sd
        return np.r_[x,-x],np.r_[y,-y]
    x,y=sample(160);xv,yv=sample(300)
    S=np.outer(a,a)+np.diag(sd**2)
    r=np.random.default_rng(np.random.SeedSequence([seed,0 if spectrum=='rank2' else 1,m,80,96]))
    V=np.linalg.qr(r.normal(size=(k,k)))[0]
    sv=np.r_[1.5,.8,np.zeros(k-2)] if spectrum=='rank2' else 1.5*.5**np.arange(k)
    B=(np.eye(d)[:,1:13]*sv)@V.T;Bh=B+noise/np.sqrt(m)*r.normal(size=(d,k))
    Bv=B+noise/np.sqrt(96)*r.normal(size=(d,k))
    hv=xv.T@xv/len(yv);cv=xv.T@yv/len(yv);qv=float(yv@yv/len(yv))
    def nominal(h):return float(h.w@hv@h.w-2*cv@h.w+qv+h.b*h.b)
    def score(h):return nominal(h)+ep**2*(np.linalg.norm(Bv.T@h.w)**2-k*noise**2/96*np.linalg.norm(h.w)**2)
    obs={'x':x,'y':y,'Bhat':Bh,'score':score,'nominal_score':nominal,
         'reconstruction_score':lambda C:float(np.linalg.norm(C-Bv)**2),
         'epsilon':ep,'noise_entry_sd':noise/np.sqrt(m),'noise_kind':'known Gaussian OLS',
         'groups':None,'include_observed_baselines':False}
    truth={'B':B,'Sigma':S,'c':a,'q':1.,'epsilon':ep}
    return obs,truth


def population(head,truth):
    w=head.w;S=truth['Sigma'];c=truth['c'];B=truth['B'];ep=truth['epsilon']
    nominal=float(truth['q']-2*c@w+w@S@w+head.b**2)
    a=ep*np.linalg.norm(B.T@w)
    return {'nominal_mse':nominal,'average_mse':nominal+a*a/B.shape[1],
            'worst_mse':nominal+2*abs(head.b)*a+a*a}


def stress_cases(seed):
    """Block error, cross-subspace mixing, general covariance, and strong full scale.

    Error Frobenius norm is held fixed while orthogonal and cross components mix.
    Truncation is applied in the original feature coordinates, as declared.
    """
    rng=np.random.default_rng(seed);d,k,r=12,6,2;ep=1.2
    B=np.zeros((d,k));B[0,0]=1.5;B[1,1]=1.
    E=np.zeros_like(B);E[2,2]=.6;E[3,3]=.42
    cross=rng.normal(size=(d,k));cross[2:,2:]=0
    cross*=np.linalg.norm(E)/np.linalg.norm(cross)
    c=np.zeros(d);c[:4]=[.3,.3,.5,.4]
    for corr in [0.,.7]:
        Sigma=corr**np.abs(np.subtract.outer(np.arange(d),np.arange(d)))
        for mixing in [0.,.3,1.]:
            Bh=B+np.sqrt(1-mixing**2)*E+mixing*cross
            u,s,vt=np.linalg.svd(Bh,full_matrices=False);Br=(u[:,:r]*s[:r])@vt[:r]
            H=Sigma+ep**2*(B@B.T);star=np.linalg.solve(H,c)
            def excess(w):z=w-star;return float(z@H@z)
            def full(scale):return np.linalg.solve(Sigma+ep**2*scale**2*(Bh@Bh.T),c)
            from scipy.optimize import minimize_scalar
            grid=np.r_[0.,np.geomspace(.001,10,161)]
            values=[excess(full(s)) for s in grid]
            for j in range(1,len(grid)-1):
                if values[j]<=values[j-1] and values[j]<=values[j+1]:
                    opt=minimize_scalar(lambda t:excess(full(t)),bounds=(grid[j-1],grid[j+1]),method='bounded')
                    values.append(float(opt.fun))
            wr=np.linalg.solve(Sigma+ep**2*(Br@Br.T),c)
            yield {'seed':seed,'covariate_correlation':corr,'cross_mixing':mixing,
                   'error_frobenius':float(np.linalg.norm(Bh-B)),
                   'rank2_excess':excess(wr),'full_fixed_excess':excess(full(1)),
                   'full_scale_numeric_best_excess':min(values),'reference_scale_max':10.,
                   'comparison_scope':'known nominal moments and numerical full-scale reference'}
