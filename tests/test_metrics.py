import unittest
import numpy as np
import torch
from models import Simple_classifier,dropoutmlp,dropoutCNN
from metrics import multilabel_f1
torch.set_num_threads(2)
class Tests(unittest.TestCase):
    def test_macro_micro_are_distinct(self):
        y=np.array([[1,1],[1,0],[1,0]]);p=np.array([[.9,.1],[.9,.1],[.9,.1]])
        r=multilabel_f1(p,y);self.assertAlmostEqual(r['macro_f1'],.5);self.assertAlmostEqual(r['micro_f1'],6/7)
    def test_zero_division(self):self.assertEqual(multilabel_f1(np.zeros((2,3)),np.zeros((2,3))),{'macro_f1':0.,'micro_f1':0.})
    def test_reject_invalid(self):
        with self.assertRaises(ValueError):multilabel_f1(np.array([[float('nan')]]),np.array([[1]]))
    def test_heads(self):
        for cls in [Simple_classifier,dropoutmlp,dropoutCNN]:
            model=cls().eval();x=torch.randn(2,1024);p=model(x);self.assertEqual(tuple(p.shape),(2,18));self.assertTrue(bool(((p>=0)&(p<=1)).all()));p.sum().backward();self.assertTrue(all(torch.isfinite(q.grad).all() for q in model.parameters() if q.grad is not None))
if __name__=='__main__':unittest.main()
