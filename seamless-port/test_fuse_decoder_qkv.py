import unittest
import tempfile
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper as h,numpy_helper as nh,TensorProto as T
from fuse_decoder_qkv import transform

class FuseTest(unittest.TestCase):
    def test_half_weights_and_fp32_activation(self):
        rng=np.random.default_rng(13)
        weights=[];nodes=[];outputs=[]
        for k in ("q","k","v"):
            weights.append(nh.from_array(rng.normal(0,.01,(1024,1024)).astype(np.float16),name=k))
            nodes.extend([h.make_node("Cast",[k],[k+"f"],to=T.FLOAT),
                          h.make_node("Transpose",[k+"f"],[k+"t"],perm=[1,0]),
                          h.make_node("MatMul",["x",k+"t"],[k+"out"],name=f"/text_decoder/layers.0/self_attn/{k}_proj/MatMul")])
            outputs.append(h.make_tensor_value_info(k+"out",T.FLOAT,[1,2,1024]))
        model=h.make_model(h.make_graph(nodes,"test",[h.make_tensor_value_info("x",T.FLOAT,[1,2,1024])],outputs,weights),opset_imports=[h.make_opsetid("",17)])
        model.ir_version=10
        x=rng.normal(size=(1,2,1024)).astype(np.float32)
        expected=ort.InferenceSession(model.SerializeToString(),providers=["CPUExecutionProvider"]).run(None,{"x":x})
        with tempfile.TemporaryDirectory() as d:
            report=transform(model,Path(d))
        onnx.checker.check_model(model)
        self.assertEqual(report["matmuls_removed"],2)
        self.assertEqual(sum(n.op_type=="MatMul" for n in model.graph.node),1)
        actual=ort.InferenceSession(model.SerializeToString(),providers=["CPUExecutionProvider"]).run(None,{"x":x})
        for a,e in zip(actual,expected):
            np.testing.assert_allclose(a,e,rtol=1e-4,atol=1e-5)
if __name__=="__main__":unittest.main()
