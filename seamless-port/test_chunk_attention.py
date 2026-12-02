import unittest
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper as h,TensorProto as T
from chunk_attention_mask import add_mask
from encoder_cache_audit import attention_plan

class MaskTest(unittest.TestCase):
    def test_dynamic_and_completed_chunks(self):
        graph=h.make_graph([h.make_node("Softmax",["x"],["y"],axis=-1)],"test",
                 [h.make_tensor_value_info("x",T.FLOAT,[1,2,None,None])],
                 [h.make_tensor_value_info("y",T.FLOAT,[1,2,None,None])])
        m=h.make_model(graph,opset_imports=[h.make_opsetid("",17)],ir_version=9)
        add_mask(m,["y"],2);onnx.checker.check_model(m)
        s=ort.InferenceSession(m.SerializeToString(),providers=["CPUExecutionProvider"])
        for n in (3,4,7,33,64,65):
            x=np.arange(2*n*n,dtype=np.float32).reshape(1,2,n,n)/10
            # Large forbidden logits must not leak into normalization.
            for i in range(n):
                x[:,:,i,min(n,(i//2+1)*2):]=1e4
            y=s.run(["y"],{"x":x})[0]
            self.assertTrue(np.isfinite(y).all())
            np.testing.assert_allclose(y.sum(-1),1.,rtol=1e-6,atol=1e-7)
            for i in range(n):
                limit=min(n,(i//2+1)*2)
                a=x[:,:,i,:limit];z=np.exp(a-a.max(-1,keepdims=True))
                np.testing.assert_allclose(y[:,:,i,:limit],z/z.sum(-1,keepdims=True),rtol=1e-6)
                self.assertTrue(np.all(y[:,:,i,limit:]==0))
    def test_actual_attention_consumer(self):
        prefix="/speech_encoder/inner/layers.0/self_attn/sdpa/"
        graph=h.make_graph([
            h.make_node("MatMul",["q","kt"],["logits"],name=prefix+"MatMul_1"),
            h.make_node("Softmax",["logits"],["prob"],axis=-1,name=prefix+"Softmax"),
            h.make_node("MatMul",["prob","v"],["context"],name=prefix+"MatMul_2")],
            "attention",[h.make_tensor_value_info(n,T.FLOAT,[1,1,None,None]) for n in ("q","kt","v")],
            [h.make_tensor_value_info("context",T.FLOAT,[1,1,None,None]),
             h.make_tensor_value_info("prob",T.FLOAT,[1,1,None,None])])
        m=h.make_model(graph,opset_imports=[h.make_opsetid("",17)],ir_version=9)
        self.assertEqual(attention_plan(m,1)[0]["prob"],"prob")
        add_mask(m,["prob"],2)
        self.assertEqual(attention_plan(m,1,allow_chunk_mask=True)[0]["prob"],"prob")
        onnx.checker.check_model(m)
        s=ort.InferenceSession(m.SerializeToString(),providers=["CPUExecutionProvider"])
        q=np.ones((1,1,4,1),np.float32);kt=np.ones((1,1,1,4),np.float32)
        v=np.array([[[[1.],[3.],[100.],[200.]]]],np.float32)
        y,p=s.run(["context","prob"],{"q":q,"kt":kt,"v":v})
        self.assertTrue(np.all(p[:,:,:2,2:]==0))
        np.testing.assert_allclose(y[0,0,:,0],[2.,2.,76.,76.],rtol=1e-6)
        # Append a third chunk; completed query outputs must be stable.
        q=np.ones((1,1,6,1),np.float32);kt=np.ones((1,1,1,6),np.float32)
        v=np.concatenate([v,np.full((1,1,2,1),1e4,np.float32)],axis=2)
        y2,p2=s.run(["context","prob"],{"q":q,"kt":kt,"v":v})
        np.testing.assert_allclose(y2[:,:,:4,:],y,rtol=1e-6)
        self.assertTrue(np.all(p2[:,:,:4,4:]==0))

    def test_missing_target(self):
        g=h.make_graph([],"empty",[],[])
        m=h.make_model(g)
        with self.assertRaises(ValueError):add_mask(m,["missing"],32)

if __name__=="__main__":unittest.main()
