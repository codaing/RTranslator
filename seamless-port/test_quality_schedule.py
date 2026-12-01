import unittest
from quality_schedule import Cadence
class CadenceTest(unittest.TestCase):
    def test_bounds_and_recovery(self):
        c=Cadence("adaptive")
        self.assertEqual([c.advance(w) for w in (False,False,False,True,False,True)],[128,192,192,64,128,64])
        c=Cadence("baseline")
        self.assertEqual([c.advance(w) for w in (False,False,True)],[64,64,64])
    def test_guarded_initial_audio_and_recovery(self):
        c=Cadence("guarded")
        self.assertEqual([c.advance(False,False) for _ in range(10)],[64]*10)
        self.assertEqual(c.advance(True,True),64)
        self.assertEqual([c.advance(False,True) for _ in range(5)],[64,128,128,128,128])
        self.assertEqual(c.advance(True,True),64)
        self.assertEqual(c.advance(False,True),64)
        self.assertEqual(c.advance(False,True),128)

    def test_original_profiles_ignore_audio_guard(self):
        for mode in ("baseline","adaptive"):
            a,b=Cadence(mode),Cadence(mode)
            for wrote in (False,False,False,True,False):
                self.assertEqual(a.advance(wrote,False),b.advance(wrote,True))

if __name__=="__main__":unittest.main()
