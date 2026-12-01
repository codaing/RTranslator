import unittest
from quality_schedule import Cadence
class CadenceTest(unittest.TestCase):
    def test_bounds_and_recovery(self):
        c=Cadence("adaptive")
        self.assertEqual([c.advance(w) for w in (False,False,False,True,False,True)],[128,192,192,64,128,64])
        c=Cadence("baseline")
        self.assertEqual([c.advance(w) for w in (False,False,True)],[64,64,64])
if __name__=="__main__":unittest.main()
