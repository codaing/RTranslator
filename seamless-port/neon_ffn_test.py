"""Actual native custom-op execution and graph rewrite on small FP16 FFN."""
import argparse
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper as h,TensorProto as T,numpy_helper as nh
from neon_ffn_patch import replace

def main(library):
    rng=np.random.default_rng(42);k=24;n=40
    w1=(rng.normal(size=(n,k))*.1).astype(np.float16)
    w2=(rng.normal(size=(k,n))*.1).astype(np.float16)
    b1=(rng.normal(size=n)*.1).astype(np.float16);b2=(rng.normal(size=k)*.1).astype(np.float16)
    p="/text_decoder/layers.0/ffn/"
    nodes=[h.make_node("Transpose",["w1"],["t1"],perm=[1,0],name="t1"),
           h.make_node("Transpose",["w2"],["t2"],perm=[1,0],name="t2"),
           h.make_node("MatMul",["x","t1"],["a"],name=p+"inner_proj/MatMul"),
           h.make_node("Add",["a","b1"],["b"],name=p+"inner_proj/Add"),
           h.make_node("Relu",["b"],["c"],name=p+"inner_activation/Relu"),
           h.make_node("MatMul",["c","t2"],["d"],name=p+"output_proj/MatMul"),
           h.make_node("Add",["d","b2"],["y"],name=p+"output_proj/Add")]
    g=h.make_graph(nodes,"test",[h.make_tensor_value_info("x",T.FLOAT16,[1,None,k])],
          [h.make_tensor_value_info("y",T.FLOAT16,[1,None,k])],
          [nh.from_array(v,key) for key,v in (("w1",w1),("w2",w2),("b1",b1),("b2",b2))])
    m=h.make_model(g,opset_imports=[h.make_opsetid("",17)],ir_version=9)
    reference_options=ort.SessionOptions();reference_options.intra_op_num_threads=4
    reference_options.enable_cpu_mem_arena=False;reference_options.enable_mem_pattern=False
    reference_options.add_session_config_entry("session.disable_prepacking","1")
    reference=ort.InferenceSession(m.SerializeToString(),reference_options,providers=["CPUExecutionProvider"])
    assert replace(m,range(1),k,n)==1
    onnx.checker.check_model(m)
    o=ort.SessionOptions();o.intra_op_num_threads=4;o.register_custom_ops_library(library)
    s=ort.InferenceSession(m.SerializeToString(),o,providers=["CPUExecutionProvider"])
    for rows in (1,2,7,32):
        x=rng.normal(size=(1,rows,k)).astype(np.float16)
        a=(x.astype(np.float32)@w1.astype(np.float32).T).astype(np.float16)
        b=np.maximum((a.astype(np.float32)+b1.astype(np.float32)).astype(np.float16),np.float16(0))
        d=(b.astype(np.float32)@w2.astype(np.float32).T).astype(np.float16)
        expected=(d.astype(np.float32)+b2.astype(np.float32)).astype(np.float16)
        y=s.run(["y"],{"x":x})[0]
        np.testing.assert_allclose(y.astype(np.float32),expected.astype(np.float32),rtol=.002,atol=.0005)
        original=reference.run(["y"],{"x":x})[0]
        error=float(np.linalg.norm(y.astype(np.float64)-original.astype(np.float64))/max(np.linalg.norm(original.astype(np.float64)),1e-12))
        if not np.isfinite(error) or error>.002:raise RuntimeError("synthetic original ORT FFN parity failed: "+str(error))
        print("PASS native FFN rows",rows,"original ORT NRMS",error,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("library");main(p.parse_args().library)
