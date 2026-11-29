import tempfile
import unittest
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh
from replace_final_proj_argmax import transform


class FinalProjectionTransformTest(unittest.TestCase):
    def test_replaces_only_final_projection_and_keeps_original_weight(self):
        vocab, dim = 12000, 128
        weight = nh.from_array(np.zeros((vocab, dim), dtype="float16"), name="tied_weight")
        graph = h.make_graph([
            h.make_node("Transpose", ["tied_weight"], ["tied_transposed"], name="final_proj/Transpose"),
            h.make_node("MatMul", ["activation", "tied_transposed"], ["projection_half"], name="/final_proj/MatMul"),
            h.make_node("Cast", ["projection_half"], ["logits"], name="final_proj/Cast", to=T.FLOAT),
        ], "final_projection", [
            h.make_tensor_value_info("activation", T.FLOAT16, [1, 1, dim])
        ], [
            h.make_tensor_value_info("logits", T.FLOAT, [1, 1, vocab])
        ], [weight])
        model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)])
        onnx.checker.check_model(model)
        report = transform(model)
        self.assertEqual(report["operation"], "fused-final-projection-argmax")
        self.assertEqual(report["weight_shape"], [vocab, dim])
        self.assertTrue(report["round_before_argmax"])
        self.assertIn("tied_weight", [x.name for x in model.graph.initializer])
        self.assertEqual([x.name for x in model.graph.output], ["token_id"])
        self.assertEqual([n.op_type for n in model.graph.node], ["FinalProjArgMaxFp16"])
        self.assertEqual(model.graph.node[0].input, ["activation", "tied_weight"])

    def test_rejects_incompatible_activation_shape(self):
        vocab, dim = 12000, 128
        weight = nh.from_array(np.zeros((vocab, dim), dtype="float16"), name="tied_weight")
        graph = h.make_graph([
            h.make_node("Transpose", ["tied_weight"], ["tied_transposed"], name="final_proj/Transpose"),
            h.make_node("MatMul", ["activation", "tied_transposed"], ["projection_half"], name="/final_proj/MatMul"),
            h.make_node("Cast", ["projection_half"], ["logits"], name="final_proj/Cast", to=T.FLOAT),
        ], "final_projection", [
            h.make_tensor_value_info("activation", T.FLOAT16, [1, 1, 64])
        ], [
            h.make_tensor_value_info("logits", T.FLOAT, [1, 1, vocab])
        ], [weight])
        model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)])
        with self.assertRaises(ValueError):
            transform(model)


if __name__ == "__main__":
    unittest.main()
