from __future__ import annotations
from pathlib import Path
import numpy as np
from scipy.stats import t
from . import util,data
from .geometry import Attainable,envelope,solve_quadratic,stable_hessian
from .report import style,save,axes_style,plt

def task_moment(truth,N,mv,sigma=.8):
    B=truth['B'];S=truth['Sigma'];c=truth['c'];ep=truth['epsilon'];A=B@B.T;H=S+ep**2*A
    u=np.linalg.solve(H,c);I=np.linalg.inv(H);a=1-2*c@u+u@S@u;v=c-S@u;k=B.shape[1]
    vp=a*np.trace(I@S)+v@I@v
    v1=(u@u)*np.trace(I@A)+(u@A@u)*np.trace(I)+2*u@I@A@u
    v2=k*((u@u)*np.trace(I)+u@I@u)
    return float(vp/N+ep**4*sigma**2/mv*v1+ep**4*sigma**4/mv**2*v2)

def rate(out,mode='main',gamma=9.):
    """Optional mechanism/prediction-budget diagnosis, known nominal moments.

    Uses the original mechanism family and fitting seeds. Independent nested pools
    provide correct joint sample-mean laws; no test information enters fitting.
    """
    out=Path(out);nseed=2 if mode=='quick' else 80;budgets=[32,64,128,256]
    fp=util.lock(out,{'suite':'rate_diagnostic','mode':mode,'gamma':gamma,'seeds':[91000,91000+nseed-1],
        'budgets':budgets,'reference':'known nominal moments','spectrum':'rank2','m_fit':32})
    rows=[]
    for seed in range(91000,91000+nseed):
        d=data.gaussian(seed,'rank2',32);truth=d['truth'];S=truth['Sigma'];c=truth['c'];B=truth['B'];ep=truth['epsilon'];A=B@B.T;H=S+ep**2*A;u=np.linalg.solve(H,c)
        r=np.random.default_rng(np.random.SeedSequence([seed,9917]));Nmax=300
        yy=r.normal(size=Nmax);sd=np.ones(40);sd[1:13]=.35;xx=yy[:,None]*c+r.normal(size=(Nmax,40))*sd
        errors=r.normal(size=(256,40,12)).cumsum(axis=0)
        xi=.8/np.sqrt(32)*(np.sqrt(40)+np.sqrt(12)+np.sqrt(2*np.log(40)))
        M=envelope(d['Bhat'],xi,gamma);space=Attainable(S,c,M,ep)
        for axis in ['prediction','mechanism']:
            for n in budgets:
                N,mv=(n,96) if axis=='prediction' else (300,n)
                xv,yv=xx[:N],yy[:N];Hv=xv.T@xv/N;cv=xv.T@yv/N;qv=float(yv@yv/N)
                Bv=B+.8*errors[mv-1]/mv
                Hhat=Hv+ep**2*(Bv@Bv.T-12*.8**2/mv*np.eye(40));bar,shift=stable_hessian(Hhat,S)
                w,audit=solve_quadratic(space,bar,cv,qv);_,recovery=space.recover(w)
                z=w-u;g=(cv-c)-(Hhat-H)@u
                rows.append({'seed':seed,'axis':axis,'budget':n,'Nv':N,'mv':mv,'excess_risk':float(z@H@z),
                    'gradient_norm2':float(g@np.linalg.solve(H,g)),'theoretical_second_moment':task_moment(truth,N,mv),
                    'stabilization_shift':shift,'dual_gap_relative':audit.get('dual_gap_relative',0.),
                    'realizer_error':recovery['realizer_error']})
        util.status(out,'rate',seed-91000+1,nseed)
    util.csv_write(out/'rate_raw.csv',rows);util.write(out/'complete.json',{'fingerprint':fp,'records':len(rows)})
    style();fig,axs=plt.subplots(1,2,figsize=(7.5,3.0));fig.subplots_adjust(left=.08,right=.99,bottom=.23,top=.88,wspace=.30)
    summary=[]
    for ax,axis in zip(axs,['prediction','mechanism']):
        for field,label,co,mk in [('excess_risk','Decision excess risk','#173F5F','o'),
                                 ('gradient_norm2','Observed task gradient error','#008C95','s'),
                                 ('theoretical_second_moment','Exact gradient second moment','#7E62AF','^')]:
            means=[];lo=[];hi=[]
            for n in budgets:
                v=np.array([r[field] for r in rows if r['axis']==axis and r['budget']==n]);mean=v.mean()
                half=t.ppf(.975,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v)) if len(v)>1 else 0.
                means.append(mean);lo.append(max(1e-12,mean-half));hi.append(mean+half)
                summary.append({'axis':axis,'budget':n,'metric':field,'mean':mean,'ci_low':lo[-1],'ci_high':hi[-1]})
            ax.plot(budgets,means,color=co,marker=mk,lw=1.3,label=label);ax.fill_between(budgets,lo,hi,color=co,alpha=.08)
        ax.set(xscale='log',yscale='log',xticks=budgets,xticklabels=budgets,xlabel='Prediction observations' if axis=='prediction' else 'Mechanism observations',ylabel='Task-weighted error',title='(a) Prediction budget' if axis=='prediction' else '(b) Mechanism budget')
        axes_style(ax);ax.legend(loc='upper center',bbox_to_anchor=(.5,-.23),frameon=False,fontsize=6.5)
    util.csv_write(out/'rate_summary.csv',summary)
    save(fig,out,'05_statistical_budget','Known-reference diagnostic with independent nested prediction and mechanism pools, original Gaussian mechanism family and fitting seeds. Gradient second moment and decision excess risk are different quantities. Bands summarize seed variability; no exact empirical slope is imposed.')
    print('[RATE]',out.resolve(),flush=True)
