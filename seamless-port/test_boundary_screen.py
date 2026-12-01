import unittest
from boundary_screen import plan
class BoundaryTest(unittest.TestCase):
    def test_oracle_order(self):
        c={"case":"fresh-00","parts":[{"label":"a"},{"label":"b"}]}
        self.assertEqual(plan(c,0),[("continuous",["fresh-00"]),("oracle",["a","b"])])
        self.assertEqual(plan(c,1),[("oracle",["a","b"]),("continuous",["fresh-00"])])
if __name__=="__main__":unittest.main()
