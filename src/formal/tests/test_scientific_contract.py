import sys,struct,gzip
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mdlab import io,synthetic
from mdlab.geometry import Space,controls,estimate_envelope,envelope
from mdlab.solvers import maxquad,risk,moments,weighted_rows,anchor,w2
from mdlab.sampling import mpi_roles,norb_roles,assert_roles,balanced_order
from mdlab.methods import core_baselines,constrained,external,check_order
from mdlab.runner import expected

def test_exact_geometry_realization_and_boundary():
    r=io.rng(1);A=r.normal(size=(6,6));K=A@A.T+np.eye(6);B=r.normal(size=(6,3));M=B@B.T+.4*np.eye(6);b=r.normal(size=6);sp=Space(K,b,M,1.2)
    for j in range(5):
        U=r.normal(size=(6,6));C=U@U.T;e,V=np.linalg.eigh(M);root=(V*np.sqrt(e))@V.T;C=C/max(np.linalg.eigvalsh(C).max(),1);G=root@C@root;w=np.linalg.solve(K+1.2**2*G,b)
        assert sp.constraint(w)<=1e-8;rec,au=sp.recover(w);assert au['realizer_error']<1e-8
    assert abs(sp.constraint(sp.erm))<1e-8
    G,au=sp.recover(sp.erm);assert np.allclose(G,0)
    assert np.allclose(sp.center,.5*(sp.erm+np.linalg.solve(K+1.44*M,b)))
    zero=Space(K,np.zeros(6),M);assert zero.singleton

def test_sample_variance_and_paired_count():
    z=io.rng(2).normal(size=(8,6,7));M,a=estimate_envelope(z);diff=z[:,1:]-z[:,:1]
    assert a['m_fit']==40
    manual=np.sum((diff-diff.mean(0))**2)/(7*5*8*7)
    assert np.isclose(a['entry_variance_proxy'],manual)

def test_whitened_controls_and_nonzero_center():
    r=io.rng(3);K=np.diag([1.,2.,4.]);M=r.normal(size=(3,3));M=M@M.T+.1*np.eye(3);rr=controls(K,M,io.rng(4));inv=np.diag(1/np.sqrt(np.diag(K)));T=inv@M@inv
    for n,A in rr.items():
        V=inv@A@inv
        if n.startswith('ROT'):assert np.allclose(np.linalg.eigvalsh(V),np.linalg.eigvalsh(T))
        else:assert np.allclose(V,np.trace(T)/3*np.eye(3))
    assert np.linalg.norm(Space(K,np.ones(3),rr['ISO_KTRACE_ENV']).center)>0

def test_object_weights_and_free_intercept():
    r=io.rng(5);z=r.normal(size=(7,4,3));y=r.normal(size=7);obj=np.array([0,0,0,0,0,1,1]);w=r.normal(size=4)
    X,t,p=weighted_rows(z,y,obj,True);Q,C,q=moments(X,t,p);direct=((X@w-t[:,None])**2*p[:,None]).sum(0)
    assert np.allclose(direct,risk(w,Q,C,q));assert p[obj==0].sum()==pytest.approx(.5)

def test_role_and_sampling_contract():
    for f in range(3):
        a=mpi_roles(f);b=norb_roles(f);assert_roles(a);assert_roles(b)
        assert [len(a[k]) for k in 'RCDVT']==[18,3,3,3,9]
        assert [len(b[k]) for k in 'RCDVT']==[10,5,5,5,25]
        assert set(a['R'])==set(mpi_roles(0)['R'])
        assert set(b['T'])==set(norb_roles(0)['T'])
    ob=np.repeat(np.arange(3),20);y=np.tile(np.r_[-np.ones(10),np.ones(10)],3);ix=balanced_order(ob,y,[0,1,2],True)
    for n in [16,32]:
        ct=np.bincount(ob[ix[:n]]);assert ct.max()-ct.min()<=1
        for o in range(3):assert abs(y[ix[:n]][ob[ix[:n]]==o].sum())<=1

def test_formal_counts():
    assert [len(expected(s)) for s in ['mpi3d','smallnorb','gaussian','modern']]==[240,240,640,40]

def test_convex_duals_nonunique_and_signed_gap():
    r=io.rng(7);x=r.normal(size=(8,3,5));y=r.normal(size=8);Q,C,q=moments(x,y,np.ones(8)/8);sp=Space(np.eye(5),np.ones(5),np.eye(5)*2)
    w,a=maxquad(Q,C,q);v,b=maxquad(Q,C,q,sp)
    assert -1e-6<=a['gap_relative']<=1e-6;assert -1e-6<=b['gap_relative']<=1e-6
    assert risk(w,Q,C,q).max()<=risk(v,Q,C,q).max()+2e-6
    sp.recover(v)
    # Shared null direction: final head must have minimum norm and preserve primary objective.
    xx=np.concatenate([x,np.zeros((*x.shape[:2],1))],axis=2);m=moments(xx,y,np.ones(8)/8);w,a=maxquad(*m)
    assert abs(w[-1])<1e-7;assert a['minimum_norm_tie_break']

def test_gaussian_nested_observation_and_cross_terms():
    d,B,t=synthetic.observed(91000,'rank2',16,16);dv,Bv,tv=synthetic.observed(91000,'rank2',32,64)
    assert np.array_equal(t['B'],tv['B']);assert np.array_equal(d['D']['z'],dv['D']['z'][:16]);assert np.array_equal(d['V']['z'],dv['V']['z'])
    Q,C,q=moments(*weighted_rows(d['D']['z'],d['D']['y'],d['D']['obj'],False,d['xm'],d['ym']))
    assert np.max(np.abs(C[1:]-C[0]))>1e-6 # Finite empirical mean cross terms must survive.
    w=np.ones(40)/40;S=synthetic.environments(12,1.2)@t['B'].T
    manual=1-2*t['c']@w+w@t['Sigma']@w+(S@w)**2
    assert np.allclose(manual,risk(w,*synthetic.popmoments(t)))

def test_end_to_end_all_core_and_classical_heads():
    r=io.rng(9);dim=5;E=4
    def data(n):
        x=r.normal(size=(n,dim));y=x[:,0]+r.normal(size=n)*.2;z=x[:,None,:]+np.arange(E)[None,:,None]*np.r_[0.,.1,.2,0.,.3]+.02*r.normal(size=(n,E,dim))
        return dict(z=z,y=y,obj=np.arange(n)%3,ids=np.arange(n))
    d=dict(K=np.eye(dim),b=np.r_[1.,np.zeros(dim-1)],xm=np.zeros(dim),ym=0.,D=data(16),V=data(128),C=data(8),eps=1.,seed=92000,fold=0,dataset_id=99)
    base,trace=core_baselines(d);M,_=estimate_envelope(d['C']['z']);core=constrained(d,M);base.update(core);check_order(base,d)
    assert len(base)==11
    ext,tr=external(d);assert len(ext)==4
    assert all(np.isfinite(v['w']).all() for v in ext.values())

def test_norb_binary_parser(tmp_path):
    from mdlab.norb import header,manifest_files
    shape=(3,2,4,4);a=np.arange(np.prod(shape),dtype=np.uint8).reshape(shape);p=tmp_path/'small.mat'
    p.write_bytes(struct.pack('<ii',0x1e3d4c55,4)+struct.pack('<iiii',*shape)+a.tobytes())
    assert np.array_equal(header(p),a);assert len(manifest_files())==6

def test_input_barrier_and_fingerprint(tmp_path):
    p=tmp_path/'lock.json';io.lock_spec(p,{'a':1})
    with pytest.raises(RuntimeError):io.lock_spec(p,{'a':2})
    import inspect
    assert 'truth' not in inspect.signature(core_baselines).parameters

@pytest.mark.parametrize('nd,spectrum',[(16,'rank2'),(32,'fast'),(128,'rank2'),(16,'fast')])
def test_all_budget_regimes(nd,spectrum):
    d,Bh,t=synthetic.observed(91001,spectrum,16,nd);models,trace=core_baselines(d)
    xi=.8/4*(np.sqrt(40)+np.sqrt(12)+np.sqrt(2*np.log(40)));M=envelope(Bh,xi)
    models.update(constrained(d,M,rotations=False));check_order(models,d)
    assert len(models)==6

def test_two_way_bootstrap_rotation_order(tmp_path):
    from mdlab.runner import key
    from mdlab.report import bootstrap_real
    names=['MECH_ENV','TASK_GROUP_FIXED']+[f'ROT_ENV_{j}' for j in range(5)]
    # Rotated heads alternate their bad environments. Averaging environment losses first would be wrong.
    loss=np.zeros((7,3,2));loss[0]=2;loss[1]=3
    for j in range(5):loss[2+j,:,j%2]=10
    for s in range(92000,92010):
        for nc in [4,8]:
            p=tmp_path/'cases'/key(dict(stage='mpi3d',fold=0,seed=s,nc=nc,nd=64));p.mkdir(parents=True)
            io.npz(p/'test_losses.npz',loss=loss,objects=np.arange(3),methods=np.array(names))
    sm,di=bootstrap_real(tmp_path,'mpi3d',B=30)
    rot=next(a for a in sm if a['method']=='ROT_ENV_MEAN');assert rot['mean']==pytest.approx(10.)
    assert next(a for a in di if a['comparator']=='TASK_GROUP_FIXED')['difference']==pytest.approx(-1.)

def test_real_pipeline_selection_evaluation_resume_and_export(tmp_path,monkeypatch):
    # Entire pipeline runs on explicitly artificial data in pytest's temporary tree, never as paper results.
    import mdlab.runner as runner
    from mdlab.report import report,export
    class FakeData:
        def __init__(self,paths,dataset,fold):
            self.dataset=dataset;self.fold=fold;self.info={'ARTIFICIAL_UNIT_TEST_ONLY':True};self.dim=5
        def case(self,seed,nc,nd):
            r=io.rng(seed)
            def data(n,offset=0):
                x=r.normal(size=(n,5));y=x[:,0]+.1*r.normal(size=n);z=x[:,None,:]+.1*r.normal(size=(n,4,5))
                return dict(z=z,y=y,obj=np.arange(n)%3+offset,ids=np.arange(n))
            self.test=data(30,10)
            return dict(K=np.eye(5),b=np.r_[1.,np.zeros(4)],xm=np.zeros(5),ym=0.,D=data(nd),V=data(128,3),C=data(nc,6),eps=1.,audit={'ARTIFICIAL':True})
        def slice(self,role):assert role=='T';return self.test
    monkeypatch.setattr(runner,'RealData',FakeData)
    paths={k:tmp_path/k for k in ['cache','runs','smallnorb_raw','resnet18_weights','mpi3d_root','legacy_results']}
    runner.run_stage(paths,'mpi3d','smoke');runner.run_stage(paths,'mpi3d','smoke')
    done=list((paths['runs']/'smoke/cases').glob('*/done.json'));assert len(done)==1
    r=report(paths,'smoke');assert not r['paper_results'];assert r['selected_rows']==15
    assert export(paths,'smoke').is_file()

@pytest.mark.parametrize('typ',[1,2])
def test_vectorized_author_gradient_matches_native_and_finite_difference(typ):
    import mdlab.lossaware
    from mdlab.ot_gradient import gradient_factory
    from trainable_ot_dro.utils.wasserstein_distance import wasserstein_gradient_L,wasserstein_distance_L
    r=io.rng(29);A=(r.normal(size=(7,4)),np.ones(7)/7);B=(r.normal(size=(8,4)),np.ones(8)/8);L=np.tril(r.normal(size=(4,4)));L[np.diag_indices(4)]=np.exp(np.diag(L))
    d,g=wasserstein_gradient_L(A,B,L,typ);callback=gradient_factory();v,h=callback(A,B,L,typ)
    assert np.allclose(d,v,rtol=1e-10,atol=1e-10);assert np.allclose(g,h,rtol=1e-10,atol=1e-10)
    step=1e-6;E=np.zeros((4,4));E[2,1]=step
    num=(wasserstein_distance_L(A,B,L+E,typ)[0]-wasserstein_distance_L(A,B,L-E,typ)[0])/(2*step)
    assert h[2,1]==pytest.approx(num,rel=1e-5,abs=1e-6)
