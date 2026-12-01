import unittest
import numpy as np
from encoder_mnn_fp16 import nrms,digest
class EncoderTest(unittest.TestCase):
    def test_error(self):
        a=np.array([1.,2.],np.float32)
        self.assertEqual(nrms(a,a),0.)
        self.assertEqual(nrms(a*2,a),1.)
        with self.assertRaises(ValueError):nrms(a,a[:1])
        with self.assertRaises(ValueError):nrms(a,np.array([np.nan,2]))
        self.assertEqual(digest(a),digest(a.copy()))
if __name__=="__main__":unittest.main()
