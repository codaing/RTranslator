import unittest
from unittest.mock import patch
import tempfile
import json
import numpy as np
import onnx
from onnx import helper as h,numpy_helper as nh,TensorProto as T
try:
    import tensorflow as tf
except ModuleNotFoundError as exc:
    if exc.name != "tensorflow":
        raise
    raise unittest.SkipTest("TensorFlow-specific tests run in the pinned converter workflow") from exc
from tpu_encoder_partitions import lower,plan,make_module,quantize,invoke,run
from pathlib import Path

class TestLower(unittest.TestCase):
    def test_norm_feature_axis(self):
        x=np.arange(1*666*160,dtype=np.float32).reshape(1,666,160)%17
        w=np.linspace(1,2,160,dtype=np.float32);b=w/4
        y=lower(h.make_node("LayerNormalization",["x","w","b"],["y"],axis=-1,epsilon=1e-5),[tf.constant(x),tf.constant(w),tf.constant(b)])[0].numpy()
        mean=x.mean(-1,keepdims=True);expected=(x-mean)/np.sqrt(((x-mean)**2).mean(-1,keepdims=True)+1e-5)*w+b
        np.testing.assert_allclose(y,expected,rtol=1e-5,atol=1e-5)
    def test_depthwise_conv_and_gather(self):
        x=np.arange(12,dtype=np.float32).reshape(1,3,4);w=np.ones((3,1,2),np.float32)
        y=lower(h.make_node("Conv",["x","w"],["y"],group=3),[tf.constant(x),w])[0].numpy()
        np.testing.assert_array_equal(y,x[:,:,:-1]+x[:,:,1:])
        idx=np.array([[[3,0],[1,2],[0,3]]],np.int64)
        y=lower(h.make_node("GatherElements",["x","i"],["y"],axis=2),[tf.constant(x),idx])[0].numpy()
        np.testing.assert_array_equal(y,np.take_along_axis(x,idx,axis=2))
    def test_quantized_signature_and_live_cut(self):
        w=np.eye(4,dtype=np.float32);init=nh.from_array(w,name="w")
        nodes=[h.make_node("MatMul",["fbank","w"],["a"]),
               h.make_node("MatMul",["a","w"],["b"]),
               h.make_node("Add",["b","fbank"],["encoded"])]
        g=h.make_graph(nodes,"test",[h.make_tensor_value_info("fbank",T.FLOAT,[1,4])],
                      [h.make_tensor_value_info("encoded",T.FLOAT,[1,4])],[init])
        spans=plan(g,limit=64)
        self.assertGreater(len(spans),1)
        self.assertIn("fbank",spans[0][-1])
        x={"fbank":np.array([[0.,1.,2.,3.]],np.float32)}
        block=make_module(nodes,["fbank"],["encoded"],{"w":init},Path("."),x)
        blob=quantize(block,[x],["fbank"])
        y,_,_=invoke(blob,x,["fbank"],["encoded"])
        np.testing.assert_allclose(y["encoded"],x["fbank"]*2,atol=.05)

    def test_selective_integer_dense(self):
        w=np.eye(4,dtype=np.float32)
        init=nh.from_array(w,name="w")
        nodes=[h.make_node("MatMul",["fbank","w"],["a"]),
               h.make_node("Add",["a","fbank"],["encoded"])]
        x={"fbank":np.array([[0.,1.,2.,3.]],np.float32)}
        block=make_module(nodes,["fbank"],["encoded"],{"w":init},Path("."),x)
        blob=quantize(block,[x],["fbank"],"linear-int8")
        y,_,_,types,_=invoke(blob,x,["fbank"],["encoded"],"linear-int8",True)
        self.assertGreater(types.get("FULLY_CONNECTED/int8",0),0)
        np.testing.assert_allclose(y["encoded"],x["fbank"]*2,atol=.05)

    def test_float_profiles(self):
        w=np.arange(64,dtype=np.float32).reshape(8,8)/64
        init=nh.from_array(w,name="w")
        nodes=[h.make_node("MatMul",["fbank","w"],["encoded"])]
        x={"fbank":np.arange(8,dtype=np.float32).reshape(1,8)/8}
        for profile in ["fp32","fp16-weights"]:
            with self.subTest(profile=profile):
                block=make_module(nodes,["fbank"],["encoded"],{"w":init},Path("."),x)
                blob=quantize(block,[x],["fbank"],profile)
                y,_,_,types,storage=invoke(blob,x,["fbank"],["encoded"],profile,True)
                self.assertGreater(types.get("FULLY_CONNECTED/fp32",0),0)
                if profile=="fp16-weights":self.assertGreater(storage.get("float16",0),0)
                np.testing.assert_allclose(y["encoded"],x["fbank"]@w,rtol=.002,atol=.002)

    def test_chain_artifact_names(self):
        # Real exported activation names can be absolute-looking paths.
        # Neither those names nor the final output name may replace the
        # deterministic partition filename when pruning live activations.
        w=np.eye(4,dtype=np.float32)
        mid="/speech_encoder/inner/layers.1/Add_1_output_0"
        graph=h.make_graph([
            h.make_node("MatMul",["fbank","w"],[mid]),
            h.make_node("MatMul",[mid,"w"],["encoded"])],"chain",
            [h.make_tensor_value_info("fbank",T.FLOAT,[1,4])],
            [h.make_tensor_value_info("encoded",T.FLOAT,[1,4])],
            [nh.from_array(w,name="w")])
        model=h.make_model(graph)
        x=np.arange(4,dtype=np.float32).reshape(1,4)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); path=root/"encoder.onnx"
            onnx.save(model,str(path))
            np.save(root/"calibration.npy",x)
            np.save(root/"test.npy",x)
            np.save(root/"reference.npy",x)
            with patch("tpu_encoder_partitions.plan",side_effect=lambda g:plan(g,limit=64)):
                run(path,root,"fp32")
            candidate=root/"partition-candidate"
            manifest=json.loads((candidate/"manifest.json").read_text())
            self.assertTrue(manifest["host_screen_pass"])
            self.assertEqual([r["file"] for r in manifest["partitions"]],
                             ["encoder-part-00.tflite","encoder-part-01.tflite"])
            for row in manifest["partitions"]:
                self.assertTrue((candidate/row["file"]).is_file())
                io=json.loads((candidate/row["io_manifest"]).read_text())
                for entry in io["inputs"]+io["outputs"]:
                    self.assertTrue((candidate/entry["file"]).is_file())
            np.testing.assert_allclose(np.load(candidate/"host-candidate-output.npy"),x)

    def test_int16x8_dense(self):
        w=np.arange(64,dtype=np.float32).reshape(8,8)/64
        init=nh.from_array(w,name="w")
        nodes=[h.make_node("MatMul",["fbank","w"],["encoded"])]
        x={"fbank":np.arange(8,dtype=np.float32).reshape(1,8)/8}
        block=make_module(nodes,["fbank"],["encoded"],{"w":init},Path("."),x)
        blob=quantize(block,[x],["fbank"],"int16x8")
        y,_,_,types,_=invoke(blob,x,["fbank"],["encoded"],"int16x8",True)
        self.assertGreater(types.get("FULLY_CONNECTED/int16x8",0),0)
        np.testing.assert_allclose(y["encoded"],x["fbank"]@w,rtol=.02,atol=.02)

if __name__=="__main__":unittest.main()
