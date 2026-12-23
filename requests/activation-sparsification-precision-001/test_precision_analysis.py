import json, hashlib, unittest
from pathlib import Path
import numpy as np
import precision_analysis as p

ROOT=Path(__file__).resolve().parent

class Tests(unittest.TestCase):
    def test_manifest(self):
        m=p.load_manifest(ROOT/'precision_study_manifest_proposed.json')
        groups,edges,mx=p.verified_clusters(m)
        self.assertEqual(len(groups),1023); self.assertEqual(len(edges),1)
        self.assertAlmostEqual(mx,.6711409395973155)
        self.assertEqual(hashlib.sha256((ROOT/'DESIGN.md').read_bytes()).hexdigest(),p.DESIGN_SHA)
    def test_verdict_boundaries(self):
        self.assertEqual(p.verdict([4,5],[5.01,10]),'confirmed')
        self.assertEqual(p.verdict([5,5.2],[6,10]),'inconclusive')
        self.assertEqual(p.verdict([5.01,5.2],[6,10]),'refuted')
        self.assertEqual(p.verdict([4,5],[0,5]),'refuted')
        self.assertEqual(p.verdict([4,5],[5,10]),'inconclusive')
    def test_known_shifts_and_reference(self):
        b=np.array([1.,2.,4.,8.]);ix=np.random.default_rng(48).integers(0,4,(1000,4))
        for delta,want in [(4.75,'confirmed'),(5.25,'refuted')]:
            m=b*(1+delta/100); a=np.column_stack((b,m,m+7*b,m+7*b,m+7*b))
            r=p.contrast(a,ix); self.assertAlmostEqual(r['relative_loss_percent'],delta);self.assertEqual(r['verdict'],want)
            ref=sorted(100*(sum(m[j] for j in row)/sum(b[j] for j in row)-1) for row in ix)
            def linear(q):
                t=q*(len(ref)-1);i=int(t);return ref[i]+(t-i)*(ref[min(i+1,len(ref)-1)]-ref[i])
            np.testing.assert_allclose(r['loss_bounds'],[linear(.05),linear(.95)],atol=1e-12)
    def test_cluster_weighting(self):
        a=np.array([[1,1,5,5,5],[1,2,5,5,5],[8,8,5,5,5]],float)
        r=p.contrast(a,np.array([[0,1]]),[[0,1],[2]])
        self.assertAlmostEqual(r['relative_loss_percent'],10)
        self.assertAlmostEqual(r['loss_bounds'][0],10)
    def test_gap_sensitivity_with_unchanged_joint_verdict(self):
        self.assertEqual(p.gap_side([5, 6]), 'unresolved')
        self.assertEqual(p.gap_side([4, 5]), 'at_or_below_margin')
        self.assertEqual(p.gap_side([5.01, 6]), 'above_margin')
        primary = {'loss_side': 'above_tolerance', 'gap_side': 'above_margin', 'verdict': 'refuted'}
        sensitivity = {**primary, 'gap_side': 'unresolved'}
        self.assertTrue(p.interpretation_differs(primary, sensitivity))
        self.assertFalse(p.interpretation_differs(primary, primary.copy()))

    def test_invalid(self):
        for a in (np.zeros((3,5)),np.full((3,5),np.nan),np.full((3,5),-1.)):
            with self.assertRaises(ValueError):p.contrast(a,np.array([[0,1,2]]))
        with self.assertRaises(ValueError):p.verdict([6,4],[0,1])
    def test_pilot_and_historical(self):
        b=np.ones(8);self.assertTrue(p.pilot_variance(b,b*1.04)['passed']);self.assertFalse(p.pilot_variance(b,b+np.arange(8)*.1)['passed'])
        self.assertTrue(p.positive_control(b,b*2)['passed']);self.assertFalse(p.positive_control(b,b)['passed'])
        old=np.column_stack((b,b*1.05));new=old.copy();self.assertTrue(p.historical_gate(p.REFERENCE_IDS,old,new)['passed']);new[0,1]+=.0004;self.assertFalse(p.historical_gate(p.REFERENCE_IDS,old,new)['passed'])
        with self.assertRaises(ValueError):p.historical_gate(p.REFERENCE_IDS[::-1],old,new)
    def test_numerical(self):
        o=np.ones((3,8,2));r=o.copy();self.assertTrue(p.numerical_gate(o,r,o,r)['passed']);r[2,7,1]+=.0004;self.assertFalse(p.numerical_gate(o,r,o,r)['passed'])
    def test_full_size_synthetic(self):
        m=p.load_manifest(ROOT/'precision_study_manifest_proposed.json');b=np.linspace(1,3,p.N);mag=b*1.0475;a=np.column_stack((b,mag,mag+6.9*b,mag+6.9*b,mag+6.9*b))
        r=p.analyze_arrays(m,{w:a for w in p.WINDOWS}); self.assertEqual(r['windows']['loss']['document_bootstrap']['verdict'],'confirmed');self.assertEqual(r['windows']['loss']['cluster_bootstrap']['gap_side'],'above_margin');self.assertEqual(len(r['influence']['leave_one_out']),1024);self.assertEqual(len(r['influence']['exclude_ten_largest']['omitted_doc_ids']),10)

if __name__=='__main__': unittest.main(verbosity=2)
