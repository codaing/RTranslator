import unittest
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper as h,TensorProto as T
from chunk_attention_mask import add_mask

class MaskTest(unittest.TestCase):
    def test_dynamic_and_completed_chunks(self):
        graph=h.make_graph([h.make_node("Softmax",["x"],["y"],axis=-1)],"test",
                 [h.make_tensor_value_info("x",T.FLOAT,[1,2,None,None])],
                 [h.make_tensor_value_info("y",T.FLOAT,[1,2,None,None])])
        m=h.make_model(graph,opset_imports=[h.make_opsetid("",17)],ir_version=9)
        add_mask(m,["y"],2);onnx.checker.check_model(m)
        s=ort.InferenceSession(m.SerializeToString(),providers=["CPUExecutionProvider"])
        for n in (3,4,7):
            x=np.arange(2*n*n,dtype=np.float32).reshape(1,2,n,n)/10
            y=s.run(["y"],{"x":x})[0]
            for i in range(n):
                limit=min(n,(i//2+1)*2)
                a=x[:,:,i,:limit];z=np.exp(a-a.max(-1,keepdims=True))
                np.testing.assert_allclose(y[:,:,i,:limit],z/z.sum(-1,keepdims=True),rtol=1e-6)
                self.assertTrue(np.all(y[:,:,i,limit:]==0))
    def test_missing_target(self):
        g=h.make_graph([],"empty",[],[])
        m=h.make_model(g)
        with self.assertRaises(ValueError):add_mask(m,["missing"],32)

if __name__=="__main__":unittest.main()
