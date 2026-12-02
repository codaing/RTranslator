import unittest
from inspect_decoder import slice_output_shape

class SliceShapeTest(unittest.TestCase):
    def test_zero_length_slice(self):
        self.assertEqual(slice_output_shape([1,24,10,64],[0],[0],[2],[1]),[1,24,0,64])

    def test_full_slice_and_negative_axis(self):
        self.assertEqual(slice_output_shape([2,3,10],[0],[9223372036854775807],[-1],[1]),[2,3,10])

    def test_reverse_slice(self):
        self.assertEqual(slice_output_shape([5],[4],[-6],[0],[-1]),[5])

    def test_dynamic_input_shape_is_unknown(self):
        self.assertIsNone(slice_output_shape([1,"sequence",64],[0],[4],[1],[1]))

if __name__=="__main__":unittest.main()
