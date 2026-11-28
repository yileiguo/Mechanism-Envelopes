"""Convex max-quadratic heads with independently evaluated Lagrange duals."""
from __future__ import annotations
import numpy as np
import cvxpy as cp
from .geometry import sym,psd
TOL=1e-6

def risk(w,Q,C,q):return np.einsum('i,eij,j->e',w,Q,w)-2*C@w+q

def _solve(problem):
    errors=[]
    for name,kwargs in [('CLARABEL',dict(tol_gap_abs=1e-12,tol_gap_rel=1e-12,tol_feas=1e-12,max_iter=400)),
                         ('SCS',dict(eps=2e-9,max_iters=200000))]:
        if name not in cp.installed_solvers():continue
        try:
            problem.solve(solver=name,**kwargs)
            if problem.status not in ['optimal','optimal_inaccurate']:raise RuntimeError(problem.status)
            return name
        except Exception as e:errors.append(str(e))
    raise RuntimeError('Conic solve failed: '+';'.join(errors))

def maxquad(Q,C,q,space=None,penalty=None,minimum_norm=True,free_intercept=False,_reduce_null=True,_norm_map=None):
    Q=np.stack([psd(a) for a in Q]);C=np.asarray(C,float);q=np.asarray(q,float)
    E,d=C.shape;penalty=np.zeros((d,d)) if penalty is None else psd(penalty)
    # Remove only verified common numerical null directions. In these directions every
    # task quadratic, linear term and penalty is constant, so the minimum-norm head
    # lies in their orthogonal complement. This is NOT an added ridge penalty.
    if _reduce_null and minimum_norm and not free_intercept and space is None:
        total=sym(Q.mean(0)+penalty)
        ee,ZZ=np.linalg.eigh(total);rank_cut=1e-12*max(1.,float(abs(ee).max()))
        use=ee>rank_cut;rank=int(use.sum())
        if 0<rank<d:
            basis=ZZ[:,use];projector=basis@basis.T;Z=basis/np.sqrt(ee[use])
            qerr=max(float(np.linalg.norm(a-projector@a@projector,2)) for a in Q)
            cerr=float(np.linalg.norm(C-C@projector));perr=float(np.linalg.norm(penalty-projector@penalty@projector,2))
            scale_data=max(1.,float(np.linalg.norm(Q)),float(np.linalg.norm(C)),float(np.linalg.norm(penalty)))
            if max(qerr,cerr,perr)<=1e-11*scale_data:
                Qr=np.einsum('ia,eij,jb->eab',Z,Q,Z);Cr=C@Z;Pr=Z.T@penalty@Z
                u,au=maxquad(Qr,Cr,q,penalty=Pr,minimum_norm=True,_reduce_null=False,_norm_map=Z)
                head=Z@u;pi=np.asarray(au['environment_dual_weights'])
                AA=sym(np.einsum('e,eij->ij',pi,Q)+penalty);bb=pi@C
                dual=float(au['dual_objective']);final=float(risk(head,Q,C,q).max()+head@penalty@head)
                signed=final-dual;gap=signed/max(1.,abs(final));station=float(np.linalg.norm(AA@head-bb)/max(1.,np.linalg.norm(bb)))
                if abs(gap)>TOL or station>1e-5:raise RuntimeError(f'Reduced head failed full-space verification: gap={gap}, stationarity={station}')
                au.update(common_nullspace_reduction=True,original_dimension=d,reduced_dimension=rank,
                    nullspace_quadratic_residual=qerr,nullspace_linear_residual=cerr,nullspace_penalty_residual=perr,
                    minimum_norm_tie_break=True,minimum_norm_nullspace_component=float(np.linalg.norm(head-projector@head)),
                    signed_gap=signed,gap_relative=gap,dual_objective=dual,primary_objective=final,stationarity=station,
                    optimization_error_bound=max(0.,signed),solver_fix_version='1.1')
                return head,au
    if space is not None and space.singleton:
        z=np.zeros(d);return z,{'solver':'singleton','signed_gap':0.,'gap_relative':0.,'stationarity':0.,'feasibility':0.,'primary_objective':float(q.max()),'optimization_error_bound':0.}
    w=cp.Variable(d);t=cp.Variable()
    def quadratic(variable,matrix):
        # Squared-factor form avoids a canonicalizer reclassifying a roundoff-level
        # negative eigenvalue after the checked PSD factor has been reconstructed.
        if _norm_map is not None:
            e,U=np.linalg.eigh(sym(matrix));factor=np.sqrt(np.maximum(e,0.))[:,None]*U.T
            return cp.sum_squares(factor@variable)
        return cp.quad_form(variable,cp.psd_wrap(matrix))
    ev=[quadratic(w,a)-2*c@w+v<=t for a,c,v in zip(Q,C,q)]
    geo=None;cons=list(ev)
    if space is not None:geo=cp.sum_squares(space.L.T@(w-space.center))<=1;cons.append(geo)
    reg=quadratic(w,penalty);p=cp.Problem(cp.Minimize(t+reg),cons);solver=_solve(p)
    ww=np.asarray(w.value).reshape(-1)
    pi=np.array([float(np.asarray(v.dual_value).item()) for v in ev]);lam=0. if geo is None else float(np.asarray(geo.dual_value).item())
    pi_raw_sum=float(pi.sum());pi_raw_min=float(pi.min())
    if pi.min() < -1e-8 or abs(pi_raw_sum-1)>1e-5 or lam < -1e-8:raise RuntimeError('Invalid conic multipliers')
    pi=np.maximum(pi,0);pi/=pi.sum();lam=max(0.,lam)
    A=sym(np.einsum('e,eij->ij',pi,Q)+penalty);b=pi@C;r=float(pi@q)
    if space is not None:A+=lam*space.Pn;b+=lam*space.hn;r+=lam*space.rn
    val,U=np.linalg.eigh(sym(A));cut=1e-11*max(1.,abs(val).max());keep=val>cut;ub=U.T@b
    if val.min()<-1e-9 or np.linalg.norm(ub[~keep])>1e-7*max(1,np.linalg.norm(b)):raise RuntimeError('Dual range/PSD condition failed')
    dual=float(r-np.sum(ub[keep]**2/val[keep]));primary=float(risk(ww,Q,C,q).max()+ww@penalty@ww)
    tie=False;tie_tol=1e-10*max(1.,abs(primary));first=ww.copy()
    # Strict positive Hessian suffices for uniqueness. Otherwise use a common lexicographic rule.
    if minimum_norm and val.min()<=cut:
        tie=True
        p2=cp.Problem(cp.Minimize(cp.sum_squares(_norm_map@w if _norm_map is not None else (w[:-1] if free_intercept else w))),cons+[t+reg<=primary+tie_tol]);_solve(p2);ww=np.asarray(w.value).reshape(-1)
    # Polishing on the independently formed dual Hessian removes conic scaling noise.
    if not tie and val.min()>cut:
        wp=np.linalg.solve(A,b)
        fp=float(risk(wp,Q,C,q).max()+wp@penalty@wp)
        gf=0. if space is None else space.constraint(wp)
        if abs(fp-dual)<=TOL*max(1,abs(fp)) and gf<=TOL:ww=wp
    projection_displacement=0.
    def interior(v):
        if space is None:return v
        g=space.constraint(v)
        if g>-1e-10:return space.center+(v-space.center)*(1-1e-10)/np.sqrt(max(1.,g+1))
        return v
    projected=interior(ww);projection_displacement=float(np.linalg.norm(projected-ww));ww=projected
    final=float(risk(ww,Q,C,q).max()+ww@penalty@ww)
    signed=final-dual;scale=max(1.,abs(final));feas=max(0.,space.constraint(ww)) if space is not None else 0.
    stat=float(np.linalg.norm(A@ww-b)/max(1,np.linalg.norm(b)))
    gap=signed/scale
    dual_polished=False
    if not tie and (abs(gap)>TOL or feas>TOL or stat>1e-5):
        from scipy.optimize import minimize
        hasgeo=space is not None
        def dual_eval(v):
            pp=v[:E];ll=v[-1] if hasgeo else 0.
            AA=sym(np.einsum('e,eij->ij',pp,Q)+penalty);bb=pp@C;rr=float(pp@q)
            if hasgeo:AA+=ll*space.Pn;bb+=ll*space.hn;rr+=ll*space.rn
            vv=np.linalg.lstsq(AA,bb,rcond=1e-13)[0]
            value=float(rr-bb@vv)
            grad=risk(vv,Q,C,q)
            if hasgeo:grad=np.r_[grad,space.constraint(vv)]
            return value,grad,vv,AA,bb
        x0=np.r_[pi,lam] if hasgeo else pi.copy()
        result=minimize(lambda v:-dual_eval(v)[0],x0,jac=lambda v:-dual_eval(v)[1],method='SLSQP',
            bounds=[(0,None)]*len(x0),constraints=[{'type':'eq','fun':lambda v:v[:E].sum()-1,'jac':lambda v:np.r_[np.ones(E),0.] if hasgeo else np.ones(E)}],options={'ftol':1e-13,'maxiter':2000})
        pp=np.maximum(result.x[:E],0);pp/=pp.sum();ll=max(0.,result.x[-1]) if hasgeo else 0.
        dv,_,wp,AA,bb=dual_eval(np.r_[pp,ll] if hasgeo else pp)
        wp=interior(wp)
        fp=float(risk(wp,Q,C,q).max()+wp@penalty@wp);gg=(fp-dv)/max(1.,abs(fp));gf=max(0.,space.constraint(wp)) if hasgeo else 0.
        st=float(np.linalg.norm(AA@wp-bb)/max(1.,np.linalg.norm(bb)))
        if abs(gg)<=TOL and gf<=TOL and st<=1e-5:
            ww=wp;pi=pp;lam=ll;dual=dv;final=fp;signed=fp-dv;gap=gg;feas=gf;stat=st;dual_polished=True
    if gap < -TOL or gap>TOL or feas>TOL or stat>1e-5:raise RuntimeError(f'Numerical checks failed: signed gap={gap}, feas={feas}, stationarity={stat}')
    out={'solver':solver,'dual_polished':dual_polished,'feasible_roundoff_projection_displacement':projection_displacement,'signed_gap':signed,'gap_relative':gap,'dual_objective':dual,'primary_objective':final,
        'environment_dual_weights':pi,'environment_dual_raw_sum':pi_raw_sum,'environment_dual_raw_min':pi_raw_min,
        'environment_complementarity':float(np.max(np.abs(pi*(risk(ww,Q,C,q).max()-risk(ww,Q,C,q))))),
        'geometry_complementarity':0. if space is None else float(abs(lam*space.constraint(ww))),'geometry_multiplier_normalized':lam,
        'geometry_multiplier_raw':None if space is None else lam/max(space.s2,np.finfo(float).tiny),
        'stationarity':stat,'feasibility':feas,'minimum_norm_tie_break':tie,'tie_tolerance':tie_tol if tie else 0.,
        'optimization_error_bound':max(0.,signed),'primary_before_tie':primary,
        'tie_displacement':float(np.linalg.norm(ww-first)),'effective_hessian_min_eigenvalue':float(val.min())}
    return ww,out

def weighted_rows(z,y,obj,free=False,xm=None,ym=0.):
    z=np.asarray(z,float);y=np.asarray(y,float);ids,cnt=np.unique(obj,return_counts=True);lookup=dict(zip(ids,cnt))
    weights=np.array([1/(len(ids)*lookup[i]) for i in obj])
    if free:X=np.concatenate([z,np.ones((*z.shape[:2],1))],axis=2);target=y
    else:X=z-np.asarray(xm);target=y-ym
    return X,target,weights

def moments(X,y,weights):
    return (np.einsum('i,iej,iek->ejk',weights,X,X),np.einsum('i,iej,i->ej',weights,X,y),
            np.repeat(np.dot(weights,y*y),X.shape[1]))
def pooled(m):return tuple(np.mean(a,axis=0,keepdims=True) for a in m)
def predict_params(w,xm,ym,free=False):return (w[:-1],float(w[-1])) if free else (w,float(ym-xm@w))
def choose(candidates,V):
    # Fits receive D/R/C only. The V moments are used solely by this selector.
    scores=np.array([risk(c['w'],*V).max() for c in candidates]);best=scores.min();tol=1e-10*max(1,abs(best))
    eligible=[i for i,x in enumerate(scores) if x<=best+tol]
    ix=max(eligible,key=lambda i:(candidates[i].get('strength',0.),-i))
    for c,s in zip(candidates,scores):c['selection_loss']=float(s)
    return candidates[ix],candidates

def w2(X,y,weights,rho):
    n,E,d=X.shape;x=X.reshape(-1,d);target=np.repeat(y,E);a=np.repeat(weights/E,E);root=np.sqrt(a)
    w=cp.Variable(d);res=cp.multiply(root,x@w-target);rr=cp.norm(res,2);pp=cp.norm(w[:-1],2)
    prob=cp.Problem(cp.Minimize(rr+rho*pp));solver=_solve(prob);ww=np.asarray(w.value).reshape(-1)
    initial=float(np.linalg.norm(root*(x@ww-target))+rho*np.linalg.norm(ww[:-1]))
    secondary=cp.Problem(cp.Minimize(cp.sum_squares(w[:-1])),[rr+rho*pp<=initial+1e-10*max(1.,abs(initial))]);_solve(secondary);ww=np.asarray(w.value).reshape(-1)
    # Fenchel dual: min||A w-y||+rho||Jw||. A^T u=-J^T v, ||u||<=1, ||v||<=rho.
    A=root[:,None]*x;v=root*target;u=cp.Variable(len(v));dualprob=cp.Problem(cp.Maximize(-v@u),[cp.norm(u)<=1,cp.norm((A.T@u)[:-1])<=rho,(A.T@u)[-1]==0])
    _solve(dualprob);dv=float(-v@u.value);pr=float(np.linalg.norm(A@ww-v)+rho*np.linalg.norm(ww[:-1]));signed=pr-dv
    if abs(signed)>1e-6*max(1,abs(pr)):raise RuntimeError('W2 independent dual check failed')
    return ww,{'solver':solver,'native_objective':'sqrt(pool_MSE)+rho*norm(slope)','signed_gap':signed,'gap_relative':signed/max(1,abs(pr)),'dual_objective':dv,'primary_objective':pr,'stationarity':None,'feasibility':0.}

def anchor(X,y,weights,extra):
    # Environment one-hot anchors, centered in the SAME weighted sample geometry.
    n,E,d=X.shape;wt=np.repeat(weights/E,E);xx=X.reshape(-1,d);yy=np.repeat(y,E)
    Z=np.tile(np.eye(E),(n,1));Z-=wt@Z;Z=np.sqrt(wt)[:,None]*Z
    U,s,_=np.linalg.svd(Z,full_matrices=False);U=U[:,s>1e-10]
    A=np.sqrt(wt)[:,None]*xx;v=np.sqrt(wt)*yy;PA=U.T@A;pv=U.T@v
    Q=A.T@A+extra*PA.T@PA;c=A.T@v+extra*PA.T@pv;q=v@v+extra*pv@pv
    return Q[None],c[None],np.array([q])
