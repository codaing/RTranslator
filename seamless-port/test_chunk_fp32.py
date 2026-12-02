import unittest
from chunk_fp32_capture import counts
from chunk_fp32_decode import stream
class Bag:
    def __init__(self):self.pos=0
    def increment_step_nr(self,n):self.pos+=n
class ControlTest(unittest.TestCase):
    def test_even_eof(self):
        self.assertEqual(counts(323),[192,256,320,322])
        self.assertEqual(counts(256),[192,256])
    def test_read_and_eof(self):
        def predict(x,chunk,bag):
            if x=="192":return 7,.1
            if bag.pos==0:return 7,1.
            return 2,1.
        r=stream([192,256],lambda n:n,[3,4],2,predict,Bag)
        self.assertEqual(r["token_ids"],[3,4,7])
        self.assertTrue(r["eos"])
        self.assertEqual(r["first_text"],{"source_seconds":2.56,"before_eof":False})
if __name__=="__main__":unittest.main()
