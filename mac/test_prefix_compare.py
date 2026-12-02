import tempfile
import unittest
from pathlib import Path
import numpy as np
from prefix_compare import prefix_boundary_diagnostic

class PrefixBoundaryTest(unittest.TestCase):
    def test_reports_feature_error_and_unit_top_two_margin(self):
        with tempfile.TemporaryDirectory() as d:
            a=Path(d)/"cpu.npz";b=Path(d)/"mlx.npz"
            common={"chars":np.array([[1,2]]),"char_lens":np.array([[2]]),"durations":np.array([[2]]),"duration_offset":np.array(0),
                    "top1_ids":np.array([10,11]),"top1_values":np.array([4.,3.]),
                    "top2_ids":np.array([9,8]),"top2_values":np.array([2.,2.9])}
            np.savez(a,features=np.ones((1,2,4)),unit_ids=np.array([6,7]),**common)
            other=dict(common,top1_ids=np.array([10,12]),top1_values=np.array([4.,3.1]),
                       top2_ids=np.array([9,8]),top2_values=np.array([2.,3.0]))
            np.savez(b,features=np.ones((1,2,4))*1.001,unit_ids=np.array([6,8]),**other)
            r=prefix_boundary_diagnostic(a,b)
            self.assertFalse(r["unit_ids_exact"])
            self.assertEqual(r["unit_id_mismatches"][0]["index"],1)
            self.assertAlmostEqual(r["unit_id_mismatches"][0]["cpu_margin"],0.1)
            self.assertAlmostEqual(r["feature_nrms"],0.001)
            self.assertEqual(r["unit_id_mismatches"][0]["cpu_character_index"],0)
            self.assertEqual(r["unit_id_mismatches"][0]["cpu_feature_row"],0)
            self.assertAlmostEqual(r["unit_id_mismatches"][0]["feature_row_nrms_cpu_mapping"],0.001)

if __name__=="__main__":unittest.main()
