import tempfile
import unittest
from pathlib import Path
from speech_smoke import resolve_decoder

class SpeechSmokeLayoutTest(unittest.TestCase):
    def test_projected_cached_step_requires_and_uses_source_projections(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in ("decoder.cached-step.onnx","decoder.source-projections.onnx","decoder.incremental.meta.json"):
                (root/name).write_bytes(b"x")
            incremental,graph,meta=resolve_decoder(root,True)
            self.assertTrue(incremental)
            self.assertEqual(graph,"decoder.cached-step.onnx")
            self.assertEqual(meta,root/"decoder.incremental.meta.json")
            with self.assertRaises(ValueError):
                resolve_decoder(root,False)

    def test_missing_projection_graph_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"decoder.cached-step.onnx").write_bytes(b"x")
            with self.assertRaisesRegex(ValueError,"missing source projections"):
                resolve_decoder(root,True)

    def test_legacy_incremental_and_full_prefix_layouts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"decoder.incremental.fp16.onnx").write_bytes(b"x")
            incremental,graph,meta=resolve_decoder(root,False)
            self.assertTrue(incremental)
            self.assertEqual(graph,"decoder.incremental.fp16.onnx")
            self.assertEqual(meta,root/"decoder.incremental.meta.json")
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            incremental,graph,meta=resolve_decoder(root,False)
            self.assertFalse(incremental)
            self.assertEqual(graph,"decoder.int8.onnx")
            self.assertIsNone(meta)

if __name__=="__main__":unittest.main()
