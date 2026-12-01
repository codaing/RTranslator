import unittest
from quality_diagnostic_runtime import should_rollback

class RollbackTest(unittest.TestCase):
    def test_saturated_early_eos_only(self):
        self.assertTrue(should_rollback("rollback",False,3,3,1.0))
        for args in (("rollback",True,3,3,1.0),("rollback",False,4,3,1.0),
                     ("rollback",False,3,3,.99999),("eof",False,3,3,1.0)):
            self.assertFalse(should_rollback(*args))
if __name__=="__main__":unittest.main()
