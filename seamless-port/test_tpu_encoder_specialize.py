import tempfile
import unittest
from pathlib import Path
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T
from tpu_encoder_specialize import specialize

class StaticSpecializationTest(unittest.TestCase):
    def test_external_data_and_shape_arithmetic(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);source=d/"source.onnx";target=d/"static.onnx"
            weight=np.eye(80,dtype=np.float32)
            nodes=[
                h.make_node("Shape",["fbank"],["shape"]),
                h.make_node("Gather",["shape","axis"],["length"],axis=0),
                h.make_node("Mul",["length","one"],["length2"]),
                h.make_node("Unsqueeze",["length2","axes"],["time"]),
                h.make_node("Concat",["batch","time","channels"],["newshape"],axis=0),
                h.make_node("Reshape",["fbank","newshape"],["x"]),
                h.make_node("MatMul",["x","weight"],["encoded"]),
            ]
            vals={"weight":weight,"axis":np.array(1,np.int64),"one":np.array(1,np.int64),
                  "axes":np.array([0],np.int64),"batch":np.array([1],np.int64),"channels":np.array([80],np.int64)}
            g=h.make_graph(nodes,"static-test",[h.make_tensor_value_info("fbank",T.FLOAT,[1,"frames",80])],
                           [h.make_tensor_value_info("encoded",T.FLOAT,[1,"frames",80])],
                           [nh.from_array(v,name=k) for k,v in vals.items()])
            model=h.make_model(g,opset_imports=[h.make_opsetid("",17)],ir_version=9)
            onnx.save_model(model,str(source),save_as_external_data=True,all_tensors_to_one_file=True,
                            location="source.weights",size_threshold=1024)
            x=np.arange(1*192*80,dtype=np.float32).reshape(1,192,80)/100
            report=specialize(source,target,x,x)
            self.assertEqual(report["result"],"PASS")
            self.assertEqual(report["static_ops"].get("Mul",0),0)
            self.assertGreater(report["external_initializers"],0)
            self.assertTrue((d/"source.weights").is_file())

if __name__=="__main__":unittest.main()
