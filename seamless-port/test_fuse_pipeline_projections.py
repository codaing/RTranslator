import tempfile
import unittest
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper as h, numpy_helper as nh, TensorProto as T
from fuse_pipeline_projections import encoder_transform,source_transform

class WideFusionTest(unittest.TestCase):
    def compare(self,model,transform,x):
        model.ir_version=10
        original=ort.InferenceSession(model.SerializeToString(),providers=["CPUExecutionProvider"])
        expected=original.run(None,{"x":x})
        with tempfile.TemporaryDirectory() as d:
            groups=transform(model,Path(d))
        self.assertEqual(len(groups),1)
        self.assertEqual(groups[0]["count"],3)
        onnx.checker.check_model(model)
        actual=ort.InferenceSession(model.SerializeToString(),providers=["CPUExecutionProvider"]).run(None,{"x":x})
        for a,e in zip(actual,expected):np.testing.assert_allclose(a,e,rtol=1e-5,atol=1e-5)
    def test_source(self):
        rng=np.random.default_rng(42);nodes=[];weights=[];outputs=[]
        for i,n in enumerate((32,64,48)):
            w=f"w{i}";y=f"y{i}"
            weights.append(nh.from_array(rng.normal(0,.01,(1024,n)).astype(np.float16),name=w))
            nodes.extend([h.make_node("Cast",[w],[w+"f"],to=T.FLOAT),h.make_node("MatMul",["x",w+"f"],[y])])
            outputs.append(h.make_tensor_value_info(y,T.FLOAT,[1,5,n]))
        m=h.make_model(h.make_graph(nodes,"source",[h.make_tensor_value_info("x",T.FLOAT,[1,5,1024])],outputs,weights),opset_imports=[h.make_opsetid("",17)])
        self.compare(m,source_transform,rng.normal(size=(1,5,1024)).astype(np.float32))
    def test_encoder_integer_scales_and_zero_points(self):
        rng=np.random.default_rng(43);nodes=[h.make_node("DynamicQuantizeLinear",["x"],["aq","as","az"])]
        weights=[];outputs=[]
        for i,n in enumerate((32,48,64)):
            w=f"w{i}";z=f"z{i}";s=f"s{i}";y=f"y{i}"
            weights.extend([nh.from_array(rng.integers(-100,100,(128,n),dtype=np.int8),name=w),
                            nh.from_array(np.asarray(0,np.int8) if i==0 else rng.integers(-3,3,n,dtype=np.int8),name=z),
                            nh.from_array(np.asarray(.01,np.float32) if i==0 else rng.uniform(.001,.02,n).astype(np.float32),name=s)])
            nodes.extend([h.make_node("Mul",["as",s],[s+"p"]),h.make_node("MatMulInteger",["aq",w,"az",z],[w+"i"]),
                          h.make_node("Cast",[w+"i"],[w+"f"],to=T.FLOAT),h.make_node("Mul",[w+"f",s+"p"],[y])])
            outputs.append(h.make_tensor_value_info(y,T.FLOAT,[1,5,n]))
        m=h.make_model(h.make_graph(nodes,"encoder",[h.make_tensor_value_info("x",T.FLOAT,[1,5,128])],outputs,weights),opset_imports=[h.make_opsetid("",17)])
        self.compare(m,encoder_transform,rng.normal(size=(1,5,128)).astype(np.float32))
if __name__=="__main__":unittest.main()
