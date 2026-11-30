import unittest
from threading import Event
from overlap_streaming import ordered_prefetch

class PipelineTest(unittest.TestCase):
    def test_order_and_empty(self):
        for parallel in (False,True):
            self.assertEqual(list(ordered_prefetch([],lambda x:x,parallel)),[])
            self.assertEqual([(n,v) for n,v,_ in ordered_prefetch([3,7,8],lambda x:x*2,parallel)],[(3,6),(7,14),(8,16)])
    def test_one_ahead(self):
        started=Event();release=Event();third=Event()
        def work(n):
            if n==2:
                started.set()
                if not release.wait(5):raise RuntimeError("consumer did not release")
            if n==3:third.set()
            return n
        gen=ordered_prefetch([1,2,3],work,True)
        try:
            self.assertEqual(next(gen)[:2],(1,1))
            self.assertTrue(started.wait(5))
            self.assertFalse(third.is_set())
            release.set()
            self.assertEqual(next(gen)[:2],(2,2))
            self.assertEqual(next(gen)[:2],(3,3))
            with self.assertRaises(StopIteration):next(gen)
        finally:
            release.set();gen.close()
    def test_failure_propagates(self):
        def work(n):
            if n==2:raise ValueError("failed")
            return n
        with self.assertRaisesRegex(ValueError,"failed"):
            list(ordered_prefetch([1,2,3],work,True))
if __name__=="__main__":unittest.main()
