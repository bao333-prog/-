"""从逐图预测重算逐类成绩，防止报告把缺失类或混淆数写错。"""
import unittest
from verify_delivery import recompute

class MetricTest(unittest.TestCase):
    def test_confusion_and_missing_class(self):
        rows=[dict(true_label='芦笋',predicted_label='薯条'),dict(true_label='芦笋',predicted_label='芦笋'),dict(true_label='薯条',predicted_label='薯条')]
        x=recompute(rows,['芦笋','薯条','整鸡'])
        self.assertEqual((x['correct'],x['total']),(2,3))
        self.assertEqual(x['per_class']['芦笋']['misclassified_as'],{'薯条':1})
        self.assertEqual(x['per_class']['芦笋']['accuracy'],.5)
        self.assertIsNone(x['per_class']['整鸡']['accuracy'])
    def test_unknown_prediction_rejected(self):
        with self.assertRaises(ValueError):recompute([dict(true_label='芦笋',predicted_label='未知')],['芦笋','薯条'])

if __name__=='__main__':unittest.main()
