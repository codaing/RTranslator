import unittest
from pathlib import Path
import sys, tempfile, wave
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import benchmark as b
from mlx_screen import compare_unit_boundaries

class BenchmarkTest(unittest.TestCase):
    def test_shared_global_thread_pool_api_available(self):
        self.assertTrue(callable(getattr(b.ort,"set_global_thread_pool_sizes",None)))
        self.assertTrue(hasattr(b.ort.SessionOptions(),"use_per_session_threads"))

    def test_coreml_target_profiles(self):
        self.assertEqual(b.coreml_targets("cpu"),())
        self.assertEqual(b.coreml_targets("coreml-encoder"),(b.ENC,))
        self.assertEqual(b.coreml_targets("coreml-decoder"),(b.DEC,))
        self.assertEqual(b.coreml_targets("coreml-synthesis"),(b.UNIT,b.VOC))
        with self.assertRaises(ValueError):b.coreml_targets("invalid")

    def test_mlx_profile_isolation(self):
        self.assertEqual(b.mlx_targets("cpu"),())
        self.assertEqual(b.mlx_targets("mlx-decoder"),(b.DEC,))
        self.assertEqual(b.mlx_targets("mlx-text"),(b.PROJ,b.DEC))
        self.assertEqual(b.mlx_targets("mlx-floating"),(b.PROJ,b.DEC,b.UNIT,b.VOC))
        self.assertEqual(b.coreml_targets("mlx-text"),())

    def test_prefix_timeline_serial_arrival(self):
        def row(seconds,compute,samples=0,eof=False):
            return {"source_samples":int(seconds*b.RATE),"processing_seconds":compute,
                    "new_audio_samples":samples,"finished":eof}
        updates=[row(2,3,320),row(4,2),row(6,1,640,True)]
        updates[0]["new_unit_ids"]=[1,2]
        updates[0]["new_vocoder_unit_ids"]=[1]
        updates[1]["new_unit_ids"]=[3]
        updates[1]["new_vocoder_unit_ids"]=[]
        updates[2]["new_unit_ids"]=[4,5]
        updates[2]["new_vocoder_unit_ids"]=[2,3,4]
        result=b.prefix_timeline(updates,6.)
        self.assertEqual(result["predicted_acoustic_units"],5)
        self.assertEqual(result["vocoder_acoustic_units"],4)
        self.assertEqual(result["estimated_first_audio_seconds"],5.)
        self.assertTrue(result["estimated_first_audio_before_eof"])
        self.assertEqual(result["max_estimated_queue_wait_seconds"],1.)
        self.assertEqual(result["estimated_post_eof_tail_seconds"],2.)
        late=b.prefix_timeline([row(2,5,320),row(6,1,640,True)],6.)
        self.assertFalse(late["estimated_first_audio_before_eof"])
        at_eof=b.prefix_timeline([row(6,0,320),row(6,1,640,True)],6.)
        self.assertFalse(at_eof["estimated_first_audio_before_eof"])

    def test_resident_summary(self):
        base={"status":"PASS","final_eos":True,"model_manifest_sha256":"model","pcm_sha256":"A",
              "token_sha256":"token","unit_sha256":"unit","waveform_samples":100,"waveform_sha256":"wave",
              "resident_sessions_reused":False,"processing_rtf":2.,"processing_seconds":20.,
              "input_seconds":10.,"peak_process_rss_mib":1000.}
        middle=dict(base,pcm_sha256="B",input_seconds=6.,processing_seconds=6.,processing_rtf=1.,resident_sessions_reused=True)
        warm=dict(base,processing_seconds=5.,processing_rtf=.5,resident_sessions_reused=True)
        result=b.resident_summary([base,middle,warm],.25)
        self.assertEqual(result["status"],"PASS")
        self.assertAlmostEqual(result["aggregate_processing_rtf"],31/26)
        self.assertEqual(b.resident_summary([base,middle,dict(warm,waveform_sha256="bad")],0)["status"],"FAIL")
        self.assertEqual(b.resident_summary([base,middle,dict(warm,resident_sessions_reused=False)],0)["status"],"FAIL")

    def test_resident_rejects_streaming_and_staged(self):
        with tempfile.TemporaryDirectory() as d:
            # Verify the resident diagnostic refuses unsupported modes before
            # requiring any model files or creating runtime sessions.
            for lifecycle,schedule in (("staged","64"),("persistent","64")):
                args=b.parser().parse_args(["--model",d,"--wav","missing.wav","--output",d,
                                           "--lifecycle",lifecycle,"--schedule",schedule])
                with self.assertRaisesRegex(ValueError,"EOF-only|Resident diagnostic"):
                    b.run(args,{})

    def test_unit_boundary_comparison(self):
        with tempfile.TemporaryDirectory() as d:
            a=Path(d)/"a";b=Path(d)/"b";a.mkdir();b.mkdir()
            common={"chars":np.array([[1,2]]),"char_lens":np.array([[2]]),"durations":np.array([2])}
            np.savez(a/"unit-fixture.npz",features=np.ones((1,2,4)),unit_ids=np.array([1,2]),**common)
            np.savez(b/"unit-fixture.npz",features=np.ones((1,2,4))*1.5,unit_ids=np.array([1,3]),**common)
            r=compare_unit_boundaries(a,b)
            self.assertAlmostEqual(r["feature_nrms"],0.5)
            self.assertEqual(r["mismatched_units"],1)
            self.assertTrue(r["chars_exact"] and r["durations_exact"])
            self.assertFalse(r["features_exact"] or r["unit_ids_exact"])

    def test_decoder_pow_patch_metadata_validation(self):
        with tempfile.TemporaryDirectory() as d:
            expected="a"*64;actual="b"*64
            info={"version":b.DECODER_POW_FOLD_VERSION,"model_manifest_sha256":b.MANIFEST,
                  "source_sha256":expected,"patched_sha256":actual,"folded_nodes":24,
                  "constant_value_fp16":0.125}
            (Path(d)/"decoder.cached-step.powfold.json").write_text(b.json.dumps(info))
            self.assertEqual(b.decoder_pow_patch_info(d,expected,actual),info)
            self.assertIsNone(b.decoder_pow_patch_info(d,expected,"c"*64))
            info["folded_nodes"]=23
            (Path(d)/"decoder.cached-step.powfold.json").write_text(b.json.dumps(info))
            self.assertIsNone(b.decoder_pow_patch_info(d,expected,actual))

    def test_trace_first_call_limit(self):
        self.assertFalse(b.trace_limit_reached(1,2))
        self.assertTrue(b.trace_limit_reached(2,2))
        self.assertFalse(b.trace_limit_reached(99,0))

    def test_trace_model_parser(self):
        self.assertEqual(b.parse_trace_models("units.onnx,vocoder.onnx"),(b.UNIT,b.VOC))
        with self.assertRaises(Exception):b.parse_trace_models("units.onnx,units.onnx")
        with self.assertRaises(Exception):b.parse_trace_models("unknown.onnx")

    def test_provider_node_audit_counts_only_requested_provider(self):
        profiles={"encoder.int8.onnx":{
            "CoreMLExecutionProvider/Conv":[12,4500],
            "CPUExecutionProvider/MatMul":[7,9200],
            "CoreMLExecutionProvider/Add":[3,700]}}
        self.assertEqual(b.count_provider_nodes(profiles,"encoder.int8.onnx","CoreMLExecutionProvider"),15)
        self.assertEqual(b.count_provider_nodes(profiles,"encoder.int8.onnx","CPUExecutionProvider"),7)
        self.assertEqual(b.count_provider_nodes(profiles,"decoder.cached-step.onnx","CoreMLExecutionProvider"),0)

    def test_frontend_and_schedule(self):
        pcm=np.random.default_rng(42).integers(-32768,32767,213440,dtype=np.int16)
        full=b.filterbank(pcm)
        self.assertEqual(full.shape,(1332,80))
        seen=0; buffer=np.empty_like(full)
        for consumed,count,finished in b.schedule(len(pcm),64):
            seen=b.append_filterbank_frames(buffer,pcm,seen,consumed,count)
        np.testing.assert_allclose(buffer[:seen],full,rtol=0,atol=1e-5)
        self.assertEqual(list(b.schedule(len(pcm),0)),[(len(pcm),1332,True)])
        self.assertTrue(any(not eof for _,_,eof in b.schedule(len(pcm),64)))
    def test_wav(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"a.wav"
            with wave.open(str(p),"wb") as f:
                f.setnchannels(1);f.setsampwidth(2);f.setframerate(16000);f.writeframes(bytes(32000))
            a,h=b.read_wav(p)
            self.assertEqual(len(a),16000)
            self.assertEqual(h,b.hashlib.sha256(bytes(32000)).hexdigest())
    def test_fingerprint_little_endian(self):
        self.assertEqual(b.token_hash([1,2]),b.hashlib.sha256(bytes.fromhex("01000000000000000200000000000000")).hexdigest())
    def test_wrong_model_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d)/"sha256.json").write_text("{}")
            with self.assertRaises(ValueError):b.verify_model(d)

if __name__=="__main__":unittest.main()
