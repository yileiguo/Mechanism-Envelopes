#!/usr/bin/env python3
import os
for n in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[n]='1'
import argparse,sys,tempfile,unittest
from pathlib import Path
APP=Path(__file__).resolve().parents[1];sys.path.insert(0,str(APP))
p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);args,rest=p.parse_known_args();sys.path.insert(0,str(args.project.resolve()))
import numpy as np
import cvxpy as cp
from mdlab import io
from mdlab.solvers import maxquad,moments,weighted_rows,risk
from mdlab.geometry import Space
from limit_solver import LimitSpace,fit_limit
from reporting import statistic,paired_bootstrap
from experiment import seal,verify_record
from data_adapter import FrozenFeatureStore
class AttributionTests(unittest.TestCase):
    def setUp(self):self.rng=np.random.default_rng(8771)
    def test_ellipsoid_identity_noncommuting(self):
        A=self.rng.normal(size=(7,7));K=A@A.T+np.eye(7);b=self.rng.normal(size=7);s=LimitSpace(K,b)
        for _ in range(30):
            w=self.rng.normal(size=7);self.assertAlmostEqual((w@K@w-b@w)/s.s2,s.constraint(w),places=9)
    def test_finite_sets_are_nested_in_limit(self):
        A=self.rng.normal(size=(5,5));K=A@A.T+np.eye(5);b=self.rng.normal(size=5);L=LimitSpace(K,b)
        for _ in range(30):
            U=self.rng.normal(size=(5,5));G=U@U.T;w=np.linalg.solve(K+G,b);self.assertLessEqual(L.constraint(w),1e-9)
    def test_large_envelope_geometry_converges(self):
        K=np.diag([1.,2.,3.]);b=np.array([1.,.5,-.2]);L=LimitSpace(K,b);S=Space(K,b,1e7*np.eye(3))
        self.assertTrue(np.allclose(S.center,L.center,atol=1e-7));self.assertTrue(np.allclose(S.Pn,L.Pn,rtol=1e-6,atol=1e-6))
    def test_singleton_zero_b(self):
        w,a=fit_limit(np.eye(3),np.zeros(3),np.eye(3)[None],np.ones((1,3)),np.array([3.]),lambda *a,**k:(_ for _ in ()).throw(AssertionError('Solver called for singleton')))
        self.assertTrue(np.array_equal(w,np.zeros(3)));self.assertEqual(a['primary_objective'],3.);self.assertIsNone(a['stationarity'])
    def test_indefinite_reference_rejected(self):
        with self.assertRaises(np.linalg.LinAlgError):LimitSpace(np.diag([1.,-1.]),np.ones(2))
    def test_analytic_one_environment_solution(self):
        # K=I, b=2e1: ball center e1 radius 1. Target is 4e1, solution 2e1.
        Q=np.eye(3)[None];c=np.array([[4.,0,0]]);q=np.array([16.]);w,a=fit_limit(np.eye(3),np.array([2.,0,0]),Q,c,q,maxquad)
        self.assertTrue(np.allclose(w,[2,0,0],atol=2e-5));self.assertLess(abs(a['independent_gap_relative']),1e-6)
    def test_original_coordinate_convex_form_agrees(self):
        n,d,E=20,8,6;z=self.rng.normal(size=(n,E,d));y=self.rng.normal(size=n);obj=np.arange(n)%4
        Q,c,q=moments(*weighted_rows(z,y,obj,False,np.zeros(d),0));A=self.rng.normal(size=(d,d));K=A@A.T+np.eye(d);b=self.rng.normal(size=d)
        w,a=fit_limit(K,b,Q,c,q,maxquad);v=cp.Variable(d);t=cp.Variable()
        prob=cp.Problem(cp.Minimize(t),[cp.quad_form(v,K)<=b@v]+[cp.quad_form(v,cp.psd_wrap(H))-2*h@v+f<=t for H,h,f in zip(Q,c,q)])
        prob.solve(solver='CLARABEL',tol_gap_abs=1e-11,tol_gap_rel=1e-11,tol_feas=1e-11)
        self.assertLess(abs(risk(w,Q,c,q).max()-prob.value),1e-6)
    def test_64d_budget_environment_grid(self):
        d=64;K=np.eye(d);b=self.rng.normal(size=d)/8
        for E in [6,9]:
            for n in [16,32,64,128]:
                z=self.rng.normal(size=(n,E,d));y=self.rng.normal(size=n);obj=np.arange(n)%3
                Q,c,q=moments(*weighted_rows(z,y,obj,False,np.zeros(d),0));w,a=fit_limit(K,b,Q,c,q,maxquad)
                self.assertLessEqual(a['independent_feasibility'],1e-6);self.assertLessEqual(a['independent_stationarity'],1e-5)
    def test_rotations_not_prediction_ensemble(self):
        a=np.array([[[[[0.,10.]],[[10.,0.]]]]]);self.assertEqual(a.shape,(1,1,2,1,2));self.assertEqual(statistic(a),10.)
        self.assertEqual(a.mean(axis=2).mean(axis=-2).max(),5.)
    def test_budget_duplication_not_independent_samples(self):
        x=self.rng.uniform(size=(10,1,1,4,6));a={'REFERENCE_LIMIT':x,'MECH_ENV':x.copy()};r=paired_bootstrap(a,100)
        self.assertEqual(r[1]['difference_ci_low'],0.);self.assertEqual(r[1]['difference_ci_high'],0.)
        self.assertAlmostEqual(statistic(x),statistic(np.repeat(x,2,axis=1)),places=14)
    def test_hash_resume_and_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            f=Path(td);io.write(f/'v.json',{'a':1});seal(io,f,'done.json',['v.json']);verify_record(io,f,'done.json')
            io.write(f/'v.json',{'a':2})
            with self.assertRaises(RuntimeError):verify_record(io,f,'done.json')
    def test_test_gate_and_forbidden_roles(self):
        s=FrozenFeatureStore.__new__(FrozenFeatureStore);s.test_enabled=False
        with self.assertRaises(RuntimeError):s.enable_test(False)
        for role in ['C','V','R','T']:
            with self.assertRaises(RuntimeError):s.role('mpi3d',0,role)
    def test_plan_has_240_unique_heads(self):
        from common import plan,key
        cases=plan();self.assertEqual(len(cases),240);self.assertEqual(len(set(map(key,cases))),240)
    def test_bad_dual_cannot_pass_independent_audit(self):
        def bad(Q,c,q,space):return space.center,{'environment_dual_weights':[1.],'geometry_multiplier_normalized':0.}
        with self.assertRaises(RuntimeError):fit_limit(np.eye(2),np.ones(2),np.eye(2)[None],np.ones((1,2))*10,np.array([200.]),bad)
    def test_cached_test_evaluation_matches_original(self):
        from types import SimpleNamespace
        from experiment import evaluate_cached
        from mdlab.data import evaluate
        z=self.rng.normal(size=(20,6,8));y=self.rng.normal(size=20);obj=np.arange(20)%4;T=dict(z=z,y=y,obj=obj)
        store=SimpleNamespace()
        for ds in ['mpi3d','smallnorb']:
            w=self.rng.normal(size=8);bias=.3
            a,L,o=evaluate_cached(store,dict(dataset=ds,fold=0),T,w,bias);a0,L0,o0=evaluate(z,y,obj,w,bias,ds)
            self.assertEqual(a,a0);self.assertTrue(np.array_equal(L,L0));self.assertTrue(np.array_equal(o,o0))
if __name__=='__main__':unittest.main(argv=[sys.argv[0]]+rest,verbosity=2)
