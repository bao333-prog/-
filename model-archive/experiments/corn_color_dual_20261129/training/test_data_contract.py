"""训练前验证派生来源隔离、权重质量守恒与实际覆盖，避免代价高的训练出错。"""
import unittest
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from color_data_contract import add_color_views,assert_no_eval_sources


class ContractTests(unittest.TestCase):
    def rows(self):
        return [dict(label='玉米',split='train',family_id='corn',actual_input='original'),
                dict(label='吐司',split='train',family_id='bread',actual_input='bread')]
    def variants(self):
        return [dict(label='玉米',split='train',family_id='corn',actual_input='light'),
                dict(label='玉米',split='train',family_id='corn',actual_input='pale')]
    def test_probability_mass_preserved_per_family(self):
        rows,weights=add_color_views(self.rows(),[.4,.6],self.variants(),share=.3)
        self.assertAlmostEqual(sum(weights),1.)
        self.assertAlmostEqual(sum(w for r,w in zip(rows,weights) if r['family_id']=='corn'),.4)
        self.assertAlmostEqual(weights[1],.6)
        self.assertAlmostEqual(weights[-1],.06)
    def test_relabelled_heldout_derivative_is_rejected(self):
        rows=self.rows()+[dict(label='玉米',split='train',family_id='held',actual_input='fake_train')]
        with self.assertRaises(ValueError):assert_no_eval_sources(rows,[dict(family_id='held',source_session='s')])
    def test_eval_split_is_rejected(self):
        variants=self.variants();variants[0]['split']='val'
        with self.assertRaises(ValueError):add_color_views(self.rows(),[.4,.6],variants,share=.3)
    def test_non_corn_or_unknown_family_is_rejected(self):
        variants=self.variants();variants[0]['family_id']='new_unknown'
        with self.assertRaises(ValueError):add_color_views(self.rows(),[.4,.6],variants,share=.3)
    def test_first_coverage_contains_both_color_levels_and_all_by_fifth_epoch(self):
        from family_sampler import FamilyCoverageSampler
        rows=[]
        for family in ['00corn','01corn']:
            rows.extend([dict(label='玉米',family_id=family,actual_input=family+'_original',kind='original'),
                         dict(label='玉米',family_id=family,actual_input=family+'_roi',kind='annotation_roi')])
        for family in ['00corn','01corn']:
            rows.extend(dict(label='玉米',family_id=family,actual_input=family+'_'+name,kind='corn_color',color_variant=name) for name in ['浅黄','偏白'])
        sampler=FamilyCoverageSampler(rows,[.125]*len(rows),seed=42,coverage_interval=4)
        first=list(sampler)
        self.assertEqual({rows[i].get('color_variant') for i in first},{'浅黄','偏白'})
        used=set(first)
        for _ in range(4):used.update(sampler)
        self.assertTrue({i for i,r in enumerate(rows) if r['kind']=='corn_color'}<=used)
    def test_checkpoint_waits_for_every_color_view(self):
        from color_data_contract import color_checkpoint_eligible
        self.assertFalse(color_checkpoint_eligible(['light','pale'],{'light':2}))
        self.assertTrue(color_checkpoint_eligible(['light','pale'],{'light':2,'pale':1}))


if __name__=='__main__':unittest.main()
