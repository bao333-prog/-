"""保护原图、核验资格及评测来源，不能靠改标签绕过。"""
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image
from pair_contract import apply_food_mask, assert_isolated, verify_candidate, sha


class PairTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        root=Path(self.temp.name)
        self.source=root/'source.png';Image.new('RGB',(8,6),(100,80,60)).save(self.source)
        self.mask=root/'mask.png';m=np.zeros((6,8),np.uint8);m[1:5,2:6]=255;Image.fromarray(m).save(self.mask)
        digest=sha(self.source)
        self.original=dict(label='薯条',split='train',family_id=digest,raw_sha256=digest,source=str(self.source),source_session='train-session')
        self.annotation=dict(label='薯条',split='train',source_sha256=digest,source_path=str(self.source),source_copy_sha256=digest,
            mask_path=str(self.mask),current_mask_sha256=sha(self.mask),mask_status='verified',mask_usage='full_food_only',training_eligible=True,
            mask_evidence=[dict(path=str(self.mask),sha256=sha(self.mask),current=True)])

    def test_food_rgb_and_canvas_preserved(self):
        original=np.asarray(Image.open(self.source));mask=np.asarray(Image.open(self.mask))>0
        result=np.asarray(apply_food_mask(Image.open(self.source),Image.open(self.mask)))
        self.assertEqual(result.shape,original.shape)
        np.testing.assert_array_equal(result[mask],original[mask]);self.assertTrue((result[~mask]==255).all())

    def test_invalid_mask_rejected(self):
        with self.assertRaises(ValueError):apply_food_mask(Image.new('RGB',(8,6)),Image.new('L',(8,6),127))

    def test_valid_candidate(self):
        verify_candidate(self.annotation,self.original,[])

    def test_unverified_or_visible_only_rejected(self):
        for key,value in [('mask_status','pending'),('mask_usage','visible_bbox_only'),('training_eligible',False)]:
            with self.assertRaises(ValueError):verify_candidate({**self.annotation,key:value},self.original,[])

    def test_changed_mask_rejected(self):
        Image.new('L',(8,6),0).save(self.mask)
        with self.assertRaises(ValueError):verify_candidate(self.annotation,self.original,[])

    def test_eval_family_cannot_be_relabelled_as_train(self):
        with self.assertRaises(ValueError):verify_candidate(self.annotation,self.original,[{**self.original,'split':'test'}])

    def test_eval_pixel_or_session_collision_rejected(self):
        for key,value in [('pixel_sha256','same-pixels'),('source_session','same-session')]:
            with self.assertRaises(ValueError):assert_isolated([{**self.original,key:value}],[dict(label='鸡翅',split='val',family_id='another',**{key:value})])

    def test_manifest_adapter_preserves_real_session_for_isolation(self):
        from pair_contract import manifest_session
        a=dict(label='薯条',source_session='shared-day');b=dict(label='鸡翅',source_session='shared-day')
        self.assertNotEqual(manifest_session(a),manifest_session(b))
        self.assertEqual(a['source_session'],b['source_session'])

    def test_masked_training_view_cannot_point_back_to_original(self):
        from pair_contract import assert_training_views,make_masked_row
        original=dict(self.original,kind='original',actual_input='original224.png',environment='target')
        pair=dict(family_id=original['family_id'],label='薯条',masked224='masked224.png',masked224_sha256='mask-image-sha',
            masked224_pixel_sha256='mask-pixel-sha',mask_copy=str(self.mask),mask_copy_sha256=sha(self.mask))
        masked=make_masked_row(original,pair)
        assert_training_views([original,masked],[pair],[original])
        with self.assertRaises(ValueError):assert_training_views([original,{**masked,'actual_input':original['actual_input']}],[pair],[original])

    def test_csv_cannot_redirect_a_masked_row(self):
        from pair_contract import assert_csv_alignment,manifest_session
        row=dict(self.original,actual_input='masked224.png',environment='target')
        record=dict(image_path=row['actual_input'],food_label='薯条',environment='target',session_id=manifest_session(row),split='train')
        assert_csv_alignment([record],[row],[])
        with self.assertRaises(ValueError):assert_csv_alignment([{**record,'image_path':'heldout.png'}],[row],[])


if __name__=='__main__':unittest.main()
