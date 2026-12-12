"""断点控制器必须以实际轮数补齐，不能回退为20轮。"""
import unittest
from training_control import ARMS
from resume_groups import recover_target


class RecoveryTests(unittest.TestCase):
    def test_partial_extension_recovers_to21(self):
        counts={a:20 for a in ARMS};counts[ARMS[0]]=21
        self.assertEqual(recover_target(counts),21)

    def test_balanced23_stays23(self):
        self.assertEqual(recover_target({a:23 for a in ARMS}),23)

    def test_initial_segments_target20(self):
        counts={a:0 for a in ARMS};counts[ARMS[0]]=20
        self.assertEqual(recover_target(counts),20)

    def test_out_of_protocol_extension_gap_is_rejected(self):
        counts={a:20 for a in ARMS};counts[ARMS[0]]=23
        with self.assertRaises(ValueError):recover_target(counts)


if __name__=='__main__':unittest.main()
