import unittest
import torch
from model import World,BUDGETS,width,batch,objective,quant_row,fixture
class TestWorld(unittest.TestCase):
    def test_budget(self):
        for b in BUDGETS.values():
            h=width(b);self.assertLessEqual(h*h+180*h+360,b)
            self.assertGreater((h+1)**2+180*(h+1)+360,b)
        m=World("micro");self.assertEqual(sum(p.numel() for p in m.parameters()),width(100000)**2+180*width(100000)+360)
    def test_training(self):
        m=World("micro");s,a,l,t=batch(fixture(),8,torch.Generator().manual_seed(5))
        loss=objective(m,s,a,l,t);loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
    def test_quant(self):
        data,scale=quant_row(torch.tensor([-2.,0.,2.]))
        self.assertEqual(data,bytes([0x24]));self.assertAlmostEqual(scale,4/3,places=6)
    def test_commands(self):
        import subprocess,json
        def call(s):return json.loads(subprocess.check_output(["node","commands.cjs",s],text=True))
        self.assertEqual(call("tiến lên")["action"],1)
        self.assertFalse(call("không tiến lên")["valid"])
        self.assertFalse(call("tiến lên rồi lùi lại")["valid"])
if __name__=="__main__":unittest.main()
