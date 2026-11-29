import unittest
from pathlib import Path
import sys, tempfile, wave
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import benchmark as b

class BenchmarkTest(unittest.TestCase):
    def test_frontend_and_schedule(self):
        pcm=np.random.default_rng(42).integers(-32768,32767,213440,dtype=np.int16)
        full=b.filterbank(pcm)
        self.assertEqual(full.shape,(1332,80))
        seen=0; pieces=[]
        for consumed,count,finished in b.schedule(len(pcm),64):
            if count>seen:
                pieces.append(b.filterbank(pcm[seen*160:consumed])[:count-seen])
                seen=count
        np.testing.assert_allclose(np.concatenate(pieces),full,rtol=0,atol=1e-5)
        self.assertEqual(list(b.schedule(len(pcm),0)),[(len(pcm),1332,True)])
        self.assertTrue(any(not eof for _,_,eof in b.schedule(len(pcm),64)))
    def test_wav(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"a.wav"
            with wave.open(str(p),"wb") as f:
                f.setnchannels(1);f.setsampwidth(2);f.setframerate(16000);f.writeframes(bytes(32000))
            a,h=b.read_wav(p)
            self.assertEqual(len(a),16000)
            self.assertEqual(h,b.hashlib.sha256(bytes(32000)).hexdigest())
    def test_fingerprint_little_endian(self):
        self.assertEqual(b.token_hash([1,2]),b.hashlib.sha256(bytes.fromhex("01000000000000000200000000000000")).hexdigest())
    def test_wrong_model_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d)/"sha256.json").write_text("{}")
            with self.assertRaises(ValueError):b.verify_model(d)

if __name__=="__main__":unittest.main()
