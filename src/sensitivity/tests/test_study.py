"""Numerical and continuation tests. All temporary scores are test fixtures only."""
import sys,tempfile,unittest,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import run as s
import numpy as np
from vendor.numeric.geometry import Space

class StudyTests(unittest.TestCase):
    def test_frozen_cases_and_original_configuration(self):
        self.assertEqual(len(s.cases()),40)
        for c in s.cases():
            a,m=s.source(c);s.shape_checks(c,a,m)
            g,mul,x,M=s.params(a,'gamma9_xi1')
            self.assertEqual(g,9.);self.assertEqual(mul,1.)
            np.testing.assert_allclose(M,a['M_original'],atol=1e-11,rtol=1e-12)
            for conf in s.CONFIGS:
                g,_,_,_=s.params(a,conf)
                if conf=='gamma_adaptive_xi1':self.assertGreater(g,1);self.assertLessEqual(g,2)
            low=s.params(a,'gamma9_xi0p5')[3];high=s.params(a,'gamma9_xi2')[3]
            self.assertGreaterEqual(np.linalg.eigvalsh(M-low).min(),-1e-10)
            self.assertGreaterEqual(np.linalg.eigvalsh(high-M).min(),-1e-10)

    def test_original_head_independent_certificates(self):
        for c in s.cases():
            a,m=s.source(c);sp=Space(a['K'],a['b'],a['M_original'])
            aout=s.independent_audit(a,a['w_original'],sp,m['original_audit'])
            self.assertLess(abs(aout['independent_relative_gap']),1e-6)
            _,rec=sp.recover(a['w_original']);self.assertLess(rec['realizer_error'],1e-6)

    def test_dual_corruption_rejected(self):
        a,m=s.source(s.cases()[0]);sp=Space(a['K'],a['b'],a['M_original']);au=copy.deepcopy(m['original_audit'])
        au['environment_dual_weights'][0]=-1.
        with self.assertRaises(RuntimeError):s.independent_audit(a,a['w_original'],sp,au)

    def test_object_quadratics_equal_direct_predictions(self):
        gen=np.random.default_rng(101);z=gen.normal(size=(23,6,64));y=gen.normal(size=23);obj=np.repeat([3,7,11],[2,8,13]);w=gen.normal(size=64);b=.37
        T=dict(z=z,y=y,obj=obj);mom=s.per_object_moments(T);actual=s.losses(w,b,mom)
        err=(z@w+b-y[:,None])**2;expected=np.stack([err[obj==o].mean(0) for o in np.unique(obj)])
        np.testing.assert_allclose(actual,expected,atol=1e-10,rtol=1e-10)

    def test_resume_and_output_tamper_rejected(self):
        c=s.cases()[0]
        with tempfile.TemporaryDirectory(prefix='sensitivity_test_') as td:
            out=Path(td);self.assertTrue(s.fit_one(out,c,'gamma9_xi1'));p=s.folder(out,c,'gamma9_xi1');before=s.digest(p/'fit.npz')
            self.assertFalse(s.fit_one(out,c,'gamma9_xi1'));self.assertEqual(before,s.digest(p/'fit.npz'))
            with (p/'fit.npz').open('ab') as f:f.write(b'CORRUPTION')
            with self.assertRaises(RuntimeError):s.fit_one(out,c,'gamma9_xi1')

    def test_test_gate_precedes_any_feature_access(self):
        with tempfile.TemporaryDirectory(prefix='sensitivity_gate_') as td:
            with self.assertRaisesRegex(RuntimeError,'All 200 heads'):s.evaluate_all(Path(td),Path('/nonexistent'))

    def test_reference_risk_matches_reported_primary(self):
        for ds,target in [('mpi3d',.813802),('smallnorb',129.9695)]:
            a=[]
            for seed in range(92000,92010):a.append(np.stack([s.load(s.APP/'original_evaluation'/f'{s.key(dict(dataset=ds,seed=seed,nc=nc))}.npz')['original'] for nc in [4,8]]))
            val=s.statistic(np.stack(a))*(400 if ds=='smallnorb' else 1)
            self.assertAlmostEqual(val,target,places=5 if ds=='mpi3d' else 3)

    def test_fold_zero_feature_reader_and_production_fixture_rejection(self):
        from vendor.frozen_store import FrozenFeatureStore
        gen=np.random.default_rng(29)
        with tempfile.TemporaryDirectory(prefix='reader_FIXTURE_ONLY_') as td:
            root=Path(td);paths={'mpi3d_root':root/'mpi','cache':root/'cache'};d=4
            ff=root/'mpi/outputs/mpi3d_features_vit_b16';pp=root/'mpi/outputs/mpi3d_plan';ff.mkdir(parents=True);pp.mkdir(parents=True)
            P=np.eye(d);mean=np.zeros(d);proj=root/'mpi/outputs/mpi3d_vit_b16/projection.npz';s.save_npz(proj,mean=mean,projection=P)
            mf={};meta={};start=100
            roles={'R':[0],'C':[1],'D':[2],'V':[3],'T':[4,5]}
            for role,obs in [('train',[0]),('calibration',[1,2]),('validation',[3]),('test',[4,5])]:
                obj=np.repeat(obs,3);n=len(obj);E=1 if role=='train' else 9;z=gen.normal(size=(n,E,d));y=gen.choice([-1.,1.],n)
                np.save(ff/(role+'_features.npy'),z);rows=np.arange(start,start+n*9).reshape(n,9);start+=n*9
                s.save_npz(pp/(role+'_meta.npz'),rows=rows,y=y,objects=obj)
                mf[role]=s.digest(ff/(role+'_features.npy'));meta[role]=s.digest(pp/(role+'_meta.npz'))
            plan={'fingerprint':'ARTIFICIAL_TEST','metadata_sha256':meta};fm={'spec':{'plan_fingerprint':'ARTIFICIAL_TEST','backbone':'ARTIFICIAL','dimension':d},'files':mf}
            s.write(pp/'plan.json',plan);s.write(ff/'manifest.json',fm)
            common=dict(K=np.eye(d),b=np.ones(d),mean=mean,projection=P,xm=mean,ym=0.,roles=roles)
            assets={('mpi3d',0):common|dict(feature_manifest=fm,plan_fingerprint=plan['fingerprint'],projection_sha=s.digest(proj))}
            nf=root/'cache/smallnorb/features';nf.mkdir(parents=True);files={};metas={};keys=[]
            for split,insts in [('training',[0,1,2,3]),('testing',[4,5])]:
                info=np.array([[i,2,0,l] for i in insts for l in range(6)]);cat=np.zeros(len(info),int);keys.extend([(0,i,2,0) for i in insts])
                np.save(nf/(split+'.npy'),gen.normal(size=(len(info),d)));s.save_npz(nf/(split+'_meta.npz'),category=cat,info=info)
                files[split]=s.digest(nf/(split+'.npy'));metas[split]=s.digest(nf/(split+'_meta.npz'))
            fm2={'ARTIFICIAL':True,'files':files,'metadata':metas};s.write(nf/'manifest.json',fm2)
            assets['smallnorb',0]=common|dict(feature_manifest=fm2,pose_keys=np.array(sorted(keys)))
            # Match the JSON representation used by the real frozen assets.
            assets={k:s.clean(a) for k,a in assets.items()}
            with self.assertRaises(RuntimeError):FrozenFeatureStore(s.ReaderIO(),paths,assets)
            store=FrozenFeatureStore(s.ReaderIO(),paths,assets,allow_artificial=True)
            with self.assertRaises(RuntimeError):store.role('mpi3d',0,'T')
            store.enable_test(True)
            for ds,E in [('mpi3d',9),('smallnorb',6)]:
                T=store.role(ds,0,'T');self.assertEqual(T['z'].shape[1:],(E,d));self.assertEqual(set(T['obj']),{4,5})

if __name__=='__main__':unittest.main(verbosity=2)
