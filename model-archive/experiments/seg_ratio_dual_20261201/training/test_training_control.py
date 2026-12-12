"""防止六组串用状态、隐藏加样本和不等训练预算。"""
import unittest
from training_control import shared_stop,assert_resume_identity,assert_actual_indices,ARMS


class ControlTests(unittest.TestCase):
    def histories(self,scores):return {arm:[dict(validation_accuracy=x) for x in scores] for arm in ARMS}

    def test_twenty_is_minimum_and_plateau_stops(self):
        self.assertFalse(shared_stop(self.histories([.8]*19))['stop'])
        self.assertTrue(shared_stop(self.histories([.8]*20))['stop'])

    def test_one_rising_arm_extends_every_arm(self):
        h=self.histories([.8]*20);h[ARMS[-1]][-1]['validation_accuracy']=.9
        self.assertFalse(shared_stop(h)['stop'])
        for rows in h.values():rows.extend([dict(validation_accuracy=rows[-1]['validation_accuracy'])]*3)
        self.assertTrue(shared_stop(h)['stop'])

    def test_incomparable_epoch_counts_rejected(self):
        h=self.histories([.8]*20);h[ARMS[0]].pop()
        with self.assertRaises(ValueError):shared_stop(h)

    def test_sixty_caps_even_if_increasing(self):
        self.assertTrue(shared_stop(self.histories([n/100 for n in range(60)]))['stop'])

    def test_wrong_arm_parent_or_contract_is_rejected(self):
        identity=dict(arm=ARMS[0],parent_sha256='parent',input_contract_sha256='input',training_contract_sha256='code',ratio=30)
        assert_resume_identity(dict(identity),identity)
        for key in identity:
            with self.assertRaises(ValueError):assert_resume_identity({**identity,key:'different'},identity)

    def test_actual_read_order_and_count_must_match(self):
        assert_actual_indices([1,2,3],[1,2,3])
        for wrong in [[1,3,2],[1,2,3,3],[1,2]]:
            with self.assertRaises(ValueError):assert_actual_indices(wrong,[1,2,3])


if __name__=='__main__':unittest.main()
