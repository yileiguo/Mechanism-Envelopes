"""Explicit adaptation of the pinned author optimizer; no original convergence claims transferred."""
import contextlib,sys
import numpy as np
from . import io
from .solvers import risk
sys.path.insert(0,str(io.ROOT/'vendor/lossaware/src'))

def run_official(d,out,iterations=1000000,original=False):
    from trainable_ot_dro.reformulations import reform_linreg_dro
    from trainable_ot_dro.bilevel_optimization import optimize_transportation_matrix
    from trainable_ot_dro.utils.wasserstein_distance import wasserstein_distance_L,wasserstein_gradient_L
    from .data import observed_moments
    seed=d.get('seed',0);r=d.get('_bootstrap_rng',io.rng(6,seed,901))
    X=np.asarray(d['R_x'])-d['xm'];y=np.asarray(d['R_y'])-d['ym'];samples=np.c_[X,y];dim=X.shape[1];L=np.eye(dim+1)
    ref=(samples,np.ones(len(y))/len(y));boots=[]
    # Native demo uses five resamples of R. Adapted comparator uses five resamples of observed D,
    # so task data enter the native coverage constraint. Native robust-value objective is unchanged.
    if original:pool=samples
    else:
        pool=np.c_[d['D']['z'].reshape(-1,dim)-d['xm'],np.repeat(d['D']['y']-d['ym'],d['D']['z'].shape[1])]
    count=len(y) if original else len(d['D']['y'])
    for j in range(5):
        a=pool[r.choice(len(pool),count,replace=True)];supp,cnt=np.unique(a,axis=0,return_counts=True);boots.append((supp,cnt/cnt.sum()))
    typ=1 if original else 2;dist=[wasserstein_distance_L(ref,b,L,wasserstein_type=typ)[0] for b in boots];ep=float(np.quantile(dist,.9))
    tols={k:0. for k in ['diff_decision','diff_objective','diff_objective_pen','diff_weightmat','weightmat_gradient','rel_impr_obj','rel_diff_obj_pen']};tols['rel_impr_obj']=1e-6
    opts={'n_iter_max':iterations,'learning_rate':1e-4,'store_every':100,'stopping_tols':tols,'penalization':{'lambda':10.,'eta':100.}}
    native=reform_linreg_dro(X,y,ep,L,wasserstein_type=typ)
    out.mkdir(parents=True,exist_ok=True)
    from .ot_gradient import gradient_factory
    callback=wasserstein_gradient_L if original else gradient_factory()
    with open(out/'author.log','w',buffering=1) as f,contextlib.redirect_stdout(f):
        result=optimize_transportation_matrix(L,native,{'reference':ref,'bootstrap':boots},
            {'gradient':callback,'type':typ},{'eps':ep,'gamma':.1},opts)
    W=np.array(result['decisions']);V=observed_moments(d['V'],d['xm'],d['ym']);scores=np.array([risk(w,*V).max() for w in W])
    if not np.isfinite(W).all() or not np.isfinite(scores).all():raise RuntimeError('Nonfinite author output')
    ix=(len(W)-1) if original else int(np.flatnonzero(scores<=scores.min()+1e-10*max(1,abs(scores.min())))[0]);w=W[ix]
    record={'source':io.read(io.ROOT/'vendor/lossaware/SOURCE.json'),'wasserstein_type':typ,'epsilon':ep,
            'optimization_parameters':opts,'stored_iterations':result['iterations'],'V_scores':scores,
            'selected_checkpoint':int(result['iterations'][ix]),'native_stopping_reasons':result['stopping_reasons'],
            'native_stopping_metrics':result['stopping_criteria'],'native_objectives':result['objective_values'],
            'native_penalties':result['penalization_values'],'native_final_checkpoint':len(W)-1,
            'scope':'original_R_bootstrap' if original else 'D_bootstrap_coverage_W2_V_checkpoint_adaptation',
            'original_theorem_claimed_for_adapter':False,'global_dual_gap':None,'global_gap_status':'not_applicable',
            'intercept':'fixed reference intercept; no free intercept is injected into transport geometry',
            'C_use':'not used by this comparator; C correspondence is available only to paired-information methods',
            'iteration_budget_is_official':iterations==1000000,'OT_gradient_callback':'author original' if original else 'algebraically equivalent vectorized callback; same POT linear program'}
    io.npz(out/'native_history.npz',W=W,L=np.array(result['L_matrices']),gradients=np.array(result['gradients_L']))
    io.write(out/'adaptation.json',record)
    return {'w':w,'audit':record,'strength':0.,'params':{'selected_checkpoint':record['selected_checkpoint']}}

def demo(out,iterations=3):
    r=np.random.default_rng(0);X=r.uniform(-10,10,(10,2));y=X@np.array([2.,-3.])+r.normal(0,np.sqrt(500.),10)
    xv=io.rng(123).normal(size=(128,2));yv=xv@np.array([2.,-3.]);d=dict(_bootstrap_rng=r,R_x=X,R_y=y,xm=np.zeros(2),ym=0.,seed=0,
      V=dict(z=xv[:,None,:],y=yv,obj=np.zeros(128,int)))
    return run_official(d,out,iterations,original=True)
