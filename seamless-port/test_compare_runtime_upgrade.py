import unittest
import copy
import numpy as np
from compare_runtime_upgrade import parity

class RuntimeGateTest(unittest.TestCase):
    def test_parity(self):
        a={"fbank_sha256":"x","token_ids":[1,2],"samples":2,"pass":True,"final_eos":True,
           "first_audio":{"before_eof":True},"updates":[{"frames":192,"encoded_sha256":"a","decisions":[[2,True,False]],"unit_sha256":"u","audio_samples":2}]}
        x=np.array([.2,.3],np.float32)
        b=copy.deepcopy(a);b["updates"][0]["encoded_sha256"]="b"
        p=parity(a,b,x,x);self.assertTrue(p["pass"]);self.assertFalse(p["exact_encoder_hashes"])
        b["updates"][0]["unit_sha256"]="different"
        self.assertFalse(parity(a,b,x,x)["pass"])
        b=copy.deepcopy(a);b["final_eos"]=False
        self.assertFalse(parity(a,b,x,x)["pass"])
        self.assertFalse(parity(a,a,x,x*2)["pass"])
if __name__=="__main__":unittest.main()
