"""抽样比例必须来自实际索引，不能靠配置名称假定。"""
import unittest
from collections import Counter
from ratio_sampler import build_sampling_plan, validate_sampling_plan, checkpoint_eligible


def fixture():
    rows=[];weights=[];pairs=[]
    for label in ['薯条','鸡翅','香肠','玉米']:
        for n in range(7):
            family=f'{label}-{n}'
            rows.append(dict(label=label,family_id=family,kind='original',actual_input=family));weights.append(1.)
            if label!='玉米' and n<4:
                rows.append(dict(label=label,family_id=family,kind='food_masked',actual_input=family+'-mask'));weights.append(1.)
                pairs.append(dict(label=label,family_id=family))
    return rows,weights,pairs


class SamplerTests(unittest.TestCase):
    def setUp(self):
        self.rows,self.weights,self.pairs=fixture()
        self.plan=build_sampling_plan(self.rows,self.weights,self.pairs,seed=42,max_epochs=4)

    def test_exact_ratio_and_no_extra_coverage_reads(self):
        report=validate_sampling_plan(self.plan,self.rows,self.pairs)
        self.assertTrue(report['ratios_exact']);self.assertEqual(report['reads_per_epoch'],1600)
        for ratio,epochs in self.plan.items():
            for indices in epochs:
                self.assertEqual(len(indices),1600)
                for label in ['薯条','鸡翅','香肠']:
                    current=[self.rows[int(i)] for i in indices if self.rows[int(i)]['label']==label]
                    self.assertEqual(len(current),400)
                    self.assertEqual(sum(r['kind']=='food_masked' for r in current),ratio*4)

    def test_source_order_same_and_other_classes_same(self):
        for epoch in range(4):
            a,b,c=[self.plan[r][epoch] for r in (30,50,70)]
            self.assertEqual([self.rows[int(i)]['family_id'] for i in a],[self.rows[int(i)]['family_id'] for i in b])
            self.assertEqual([self.rows[int(i)]['family_id'] for i in a],[self.rows[int(i)]['family_id'] for i in c])
            for x,y,z in zip(a,b,c):
                if self.rows[int(x)]['label']=='玉米':self.assertEqual((int(x),int(y)),(int(z),int(z)))

    def test_deterministic_and_all_masks_covered(self):
        repeat=build_sampling_plan(self.rows,self.weights,self.pairs,seed=42,max_epochs=4)
        for ratio in self.plan:
            self.assertTrue((repeat[ratio]==self.plan[ratio]).all())
            seen={int(i) for i in self.plan[ratio].ravel()}
            self.assertTrue(all(i in seen for i,r in enumerate(self.rows) if r['kind']=='food_masked'))

    def test_wrong_ratio_or_source_order_is_rejected(self):
        bad={k:v.copy() for k,v in self.plan.items()}
        index=next(j for j,i in enumerate(bad[30][0]) if self.rows[int(i)]['kind']=='food_masked')
        bad[30][0,index]=next(i for i,r in enumerate(self.rows) if r['label']=='玉米')
        with self.assertRaises(ValueError):validate_sampling_plan(bad,self.rows,self.pairs)

    def test_checkpoint_waits_for_all_new_masks(self):
        mask_paths=[r['actual_input'] for r in self.rows if r['kind']=='food_masked']
        self.assertFalse(checkpoint_eligible(mask_paths,Counter()))
        counts=Counter({p:1 for p in mask_paths});self.assertTrue(checkpoint_eligible(mask_paths,counts))
        counts[mask_paths[-1]]=0;self.assertFalse(checkpoint_eligible(mask_paths,counts))


if __name__=='__main__':unittest.main()
