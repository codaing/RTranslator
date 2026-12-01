import unittest
import numpy as np
from causal_boundary_policy import can_reset,quiet_tail
class PolicyTest(unittest.TestCase):
    def test_no_future_audio(self):
        x=np.zeros(20000,dtype=np.int16);x[10000:]=3000
        self.assertTrue(quiet_tail(x,9600,0))
        self.assertFalse(quiet_tail(x,9599,0))
        self.assertFalse(quiet_tail(x,10000,1000))
        self.assertFalse(quiet_tail(x,10320,0))
    def test_guards(self):
        self.assertTrue(can_reset(False,384,3,True,True,.5,True))
        for args in ((True,384,3,True,True,.5,True),(False,383,3,True,True,.5,True),
                     (False,384,2,True,True,.5,True),(False,384,3,False,True,.5,True),
                     (False,384,3,True,False,.5,True),(False,384,3,True,True,.49,True),
                     (False,384,3,True,True,.5,False)):
            self.assertFalse(can_reset(*args))
if __name__=="__main__":unittest.main()
