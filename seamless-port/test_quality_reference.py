import unittest
import numpy as np
from quality_reference_capture import counts,digest
from quality_reference_native import first_difference,nrms

class ReferenceTest(unittest.TestCase):
    def test_prefixes(self):
        self.assertEqual(counts(641),[192,640])
        self.assertEqual(counts(1333),[192,640,1332])
        with self.assertRaises(ValueError):counts(639)
    def test_drift(self):
        self.assertEqual(nrms([2,4],[1,2]),1.0)
        self.assertEqual(nrms([1,2],[1,2]),0.0)
        with self.assertRaises(ValueError):nrms([1],[1,2])
        with self.assertRaises(ValueError):nrms([np.nan],[1])
    def test_first_difference(self):
        self.assertIsNone(first_difference([1,2],[1,2]))
        self.assertEqual(first_difference([1,2],[1,3]),1)
        self.assertEqual(first_difference([1,2],[1]),1)
        self.assertEqual(digest(np.array([1],dtype="<i2")),digest(np.array([1],dtype="<i2")))
if __name__=="__main__":unittest.main()
