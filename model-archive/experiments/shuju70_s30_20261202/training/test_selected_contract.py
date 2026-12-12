"""防止把筛选前583张或未选303张误加回训练。"""
import unittest
from prepare_training import selected_only

class SelectedContract(unittest.TestCase):
    def test_only_selected_sources_and_reviewed_labels(self):
        old=[dict(raw_sha256='a',label='芦笋'),dict(raw_sha256='b',label='南瓜')]
        selection=[dict(source_sha256='a',selected=True,label='芦笋'),dict(source_sha256='b',selected=False,label='南瓜')]
        self.assertEqual(selected_only(old,selection),[old[0]])
    def test_label_mismatch_or_unknown_source_fails_closed(self):
        with self.assertRaises(ValueError):selected_only([dict(raw_sha256='a',label='南瓜')],[dict(source_sha256='a',selected=True,label='芦笋')])
        with self.assertRaises(ValueError):selected_only([], [dict(source_sha256='a',selected=True,label='芦笋')])
    def test_duplicate_selected_source_is_rejected(self):
        with self.assertRaises(ValueError):selected_only([dict(raw_sha256='a',label='芦笋')],[dict(source_sha256='a',selected=True,label='芦笋')]*2)

if __name__=='__main__':unittest.main()
