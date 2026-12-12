"""验证新来源配额、覆盖、旧S30保留和泄露拦截。"""
import unittest
from collections import Counter
import numpy as np
from supplement import build_plan, eligible, assert_isolated

class SupplementTest(unittest.TestCase):
    def setUp(self):
        self.old=[dict(label=c,kind='original',actual_input=f'{c}{i}',split='train') for c in ['芦笋','薯条'] for i in range(4)]
        self.new=[dict(label='芦笋',sampling_group=g,kind='new_original',actual_input=f'new{g}{i}',split='train') for g,n in [('high',71),('mid',21),('low',90)] for i in range(n)]
        self.base=np.tile(np.array([0,4,1,5,2,6,3,7]*100), (3,1))
    def test_fixed_quota_old_unchanged_other_class(self):
        rows=self.old+self.new
        p=build_plan(self.base,self.old,self.new,seed=42)
        self.assertEqual(p.shape,self.base.shape)
        for a,b in zip(self.base,p):
            self.assertTrue(np.array_equal(a[1::2],b[1::2]))
            self.assertEqual(sum(i>=8 for i in b),200)
            counts=Counter(rows[i]['sampling_group'] for i in b if i>=8)
            self.assertLessEqual(max(counts.values())-min(counts.values()),1)
        self.assertEqual(set(p.ravel()) & set(range(8,len(rows))),set(range(8,len(rows))))
        self.assertTrue(np.array_equal(p,build_plan(self.base,self.old,self.new,seed=42)))
    def test_selection_waits_for_every_required_input(self):
        self.assertFalse(eligible(['a','b'],{'a':8}))
        self.assertTrue(eligible(['a','b'],{'a':8,'b':1}))
    def test_session_and_derived_fingerprint_leakage_rejected(self):
        ev=[dict(source_session='hold',family_id='family',prepared_pixel_sha256='pixels')]
        for new in [dict(source_session='hold'),dict(raw_sha256='family'),dict(prepared_pixel_sha256='pixels')]:
            with self.assertRaises(ValueError):assert_isolated([dict(new,split='train')],ev)
        assert_isolated([dict(split='train',source_session='new',raw_sha256='different')],ev)

if __name__=='__main__':unittest.main()
