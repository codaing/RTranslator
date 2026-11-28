"""Freeze a single encoder shape and fold constants before TFLite conversion.

No weight quantization or approximation here. Large initializers remain in
external files; do not run protobuf-based simplification on >2 GB models.
The converter must still pass the separate INT8 output screen.
"""
import argparse
import collections
import json
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort

def specialize(source, target, x, ref):
    source, target = Path(source).resolve(), Path(target).resolve()
    if source.parent != target.parent or source == target:
        raise ValueError("static metadata must be beside original external weights; distinct target required")
    if x.ndim != 3 or x.shape[0] != 1 or x.shape[2] != 80:
        raise ValueError("expected one fbank input [1,T,80]")
    model = onnx.load(str(source), load_external_data=False)
    if [i.name for i in model.graph.input] != ["fbank"] or [o.name for o in model.graph.output] != ["encoded"]:
        raise ValueError("unexpected encoder interface")
    before = collections.Counter(n.op_type for n in model.graph.node)
    for value, shape in [(model.graph.input[0], x.shape), (model.graph.output[0], ref.shape)]:
        dims = value.type.tensor_type.shape.dim
        if len(dims) != len(shape):
            raise ValueError("unexpected rank")
        for dim, size in zip(dims, shape):
            if dim.HasField("dim_value") and dim.dim_value != size:
                raise ValueError("cannot change an already static dimension")
            dim.dim_value = int(size)
    fixed = target.with_name(target.stem+".input.onnx")
    # Shape annotations on original intermediate tensors may be symbolic.
    # Let ORT infer them again using the frozen input dimensions.
    del model.graph.value_info[:]
    onnx.save_model(model, str(fixed))
    del model
    data_name = target.name+".weights"
    target.unlink(missing_ok=True)
    (target.parent/data_name).unlink(missing_ok=True)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads=4
    opt.inter_op_num_threads=1
    opt.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    opt.optimized_model_filepath=str(target)
    opt.add_session_config_entry("session.optimized_model_external_initializers_file_name",data_name)
    opt.add_session_config_entry("session.optimized_model_external_initializers_min_size_in_bytes","1024")
    session=ort.InferenceSession(str(fixed),opt,providers=["CPUExecutionProvider"])
    got=session.run(["encoded"],{"fbank":x})[0]
    del session
    # Validate the serialized graph, not just the in-memory ORT result.
    onnx.checker.check_model(str(target))
    saved=onnx.load(str(target),load_external_data=False)
    after=collections.Counter(n.op_type for n in saved.graph.node)
    domains=sorted({n.domain for n in saved.graph.node if n.domain not in ("","ai.onnx")})
    if domains:
        raise ValueError("nonstandard optimized operators: "+repr(domains))
    external=sum(t.data_location==onnx.TensorProto.EXTERNAL for t in saved.graph.initializer)
    del saved
    verify=ort.SessionOptions();verify.intra_op_num_threads=4;verify.inter_op_num_threads=1
    verify.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    check=ort.InferenceSession(str(target),verify,providers=["CPUExecutionProvider"])
    actual=check.run(["encoded"],{"fbank":x})[0]
    del check
    errors={}
    for name,y in [("in_memory",got),("serialized",actual)]:
        if y.shape!=ref.shape or not np.isfinite(y).all():
            raise ValueError("bad "+name+" output")
        delta=y.astype(np.float64)-ref.astype(np.float64)
        nrms=float(np.linalg.norm(delta)/max(np.linalg.norm(ref.astype(np.float64)),1e-12))
        errors[name]=nrms
        if nrms>1e-4:raise ValueError(name+" static specialization NRMS too high: "+str(nrms))
    fixed.unlink()
    return {"input_shape":list(x.shape),"output_shape":list(ref.shape),
            "original_ops":dict(before),"static_ops":dict(after),
            "external_initializers":external,"fp32_reference_nrms":errors,
            "result":"PASS","scope":"one fixed input size, not TPU or quantized parity"}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path);p.add_argument("report",type=Path);p.add_argument("target",type=Path)
    a=p.parse_args()
    report=specialize(a.source,a.target,np.load(a.report/"test.npy"),np.load(a.report/"reference.npy"))
    (a.report/"static-specialization.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)
