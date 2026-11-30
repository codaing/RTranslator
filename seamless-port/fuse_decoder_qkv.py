"""Fuse self-attention Q/K/V projections sharing an identical activation.

No quantization, pruning, new attention semantics, or changes to graph I/O.
Only original FP16 constants, transposes and lossless FP16->FP32 casts qualify.
Keep the base files untouched. Screen the full speech pipeline before promotion.
"""
import argparse
import collections
import copy
import json
import re
from pathlib import Path
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T
from split_source_projections import deps

GRAPH = "decoder.cached-step.onnx"
PATTERN = re.compile(r"/layers\.(\d+)/self_attn/(q_proj|k_proj|v_proj)/MatMul(?:_\d+)?$")

def weight(name, producers, initializers, base):
    transforms = []
    while name not in initializers:
        node = producers.get(name)
        if node is None or node.domain not in ("", "ai.onnx") or len(node.input) != 1:
            return None
        if node.op_type not in ("Transpose", "Cast", "Identity"):
            return None
        transforms.append(node)
        name = node.input[0]
    tensor = initializers[name]
    if tensor.data_type != T.FLOAT16 or len(tensor.dims) != 2:
        return None
    array = nh.to_array(copy.deepcopy(tensor), base_dir=str(base))
    dtype = T.FLOAT16
    for node in reversed(transforms):
        if node.op_type == "Transpose":
            perm = next((list(a.ints) for a in node.attribute if a.name == "perm"), [1, 0])
            if sorted(perm) != [0, 1]:
                return None
            array = array.transpose(perm)
        elif node.op_type == "Cast":
            to = next((a.i for a in node.attribute if a.name == "to"), 0)
            if to not in (T.FLOAT16, T.FLOAT):
                return None
            dtype = to
    # All values originate in FP16. A widening cast and a return to FP16
    # are lossless, so retain the half bits until the final effective cast.
    return np.ascontiguousarray(array), dtype

def transform(model, base):
    g = model.graph
    nodes = list(g.node)
    producers = {out:n for n in nodes for out in n.output if out}
    initializers = {t.name:t for t in g.initializer}
    groups = collections.defaultdict(list)
    for i, n in enumerate(nodes):
        m = PATTERN.search(n.name)
        if m and n.op_type == "MatMul" and n.domain in ("", "ai.onnx") and len(n.input)==2 and len(n.output)==1:
            groups[(int(m.group(1)), n.input[0])].append((i,m.group(2),n))
    replacements = {}
    removed = set()
    added = []
    reports = []
    used_names = set(producers)|set(initializers)|{x.name for x in g.input}
    for (layer, activation), items in sorted(groups.items()):
        if len(items)!=3 or {x[1] for x in items}!={"q_proj","k_proj","v_proj"}:
            continue
        items.sort(key=lambda x: ("q_proj","k_proj","v_proj").index(x[1]))
        resolved = [weight(n.input[1],producers,initializers,base) for _,_,n in items]
        if any(x is None for x in resolved):
            continue
        arrays = [x[0] for x in resolved]
        types = {x[1] for x in resolved}
        if len(types)!=1 or len({a.shape[0] for a in arrays})!=1:
            continue
        if any(a.shape[0]!=1024 or a.shape[1]!=1024 for a in arrays):
            continue
        prefix = f"seamless_qkv_{layer}"
        names = [prefix+s for s in ("_weights","_cast","_sizes","_combined")]
        if any(n in used_names for n in names):
            raise ValueError("fusion name collision")
        used_names.update(names)
        w, cast, sizes, combined = names
        joined = np.concatenate(arrays,axis=1)
        added.extend([nh.from_array(joined,name=w),nh.from_array(np.array([a.shape[1] for a in arrays],np.int64),name=sizes)])
        new = []
        effective = w
        if next(iter(types))==T.FLOAT:
            new.append(h.make_node("Cast",[w],[cast],to=T.FLOAT,name=prefix+"/Cast"))
            effective=cast
        new.append(h.make_node("MatMul",[activation,effective],[combined],name=prefix+"/MatMul"))
        new.append(h.make_node("Split",[combined,sizes],[n.output[0] for _,_,n in items],axis=-1,name=prefix+"/Split"))
        replacements[min(i for i,_,_ in items)] = new
        removed.update(i for i,_,_ in items)
        reports.append({"layer":layer,"shape":list(joined.shape),"effective_dtype":next(iter(types)),"weight_bytes":joined.nbytes})
    if not reports:
        raise ValueError("no compatible self-attention Q/K/V triplets; no candidate")
    new_nodes = []
    for i,n in enumerate(nodes):
        new_nodes.extend(replacements.get(i,[]))
        if i not in removed:
            new_nodes.append(n)
    # Backward liveness removes only dead old weight transforms/initializers.
    live={v.name for v in g.output}
    kept=[]
    for n in reversed(new_nodes):
        if any(x in live for x in n.output if x):
            kept.append(n);live.update(deps(n))
    kept.reverse()
    weights=[t for t in list(g.initializer)+added if t.name in live]
    del g.node[:];g.node.extend(kept)
    del g.initializer[:];g.initializer.extend(weights)
    for v in list(g.value_info):
        if v.name not in live:g.value_info.remove(v)
    return {"fused_layers":reports,"matmuls_removed":2*len(reports),"candidate":"fp16-self-attention-qkv"}

def main(source,candidate,report):
    source,candidate=Path(source),Path(candidate)
    model=onnx.load(str(source/GRAPH),load_external_data=False)
    result=transform(model,source)
    # Keep original external references (hard links in CI). Write only NEW
    # packed half matrices to a separate sidecar, never overwrite baseline.
    from onnx.external_data_helper import set_external_data
    sidecar=candidate/"decoder.qkv.fp16.weights"
    with sidecar.open("xb") as stream:
        for t in model.graph.initializer:
            if t.name.startswith("seamless_qkv_") and t.name.endswith("_weights"):
                offset=stream.tell()
                raw=t.raw_data
                stream.write(raw)
                set_external_data(t,location=sidecar.name,offset=offset,length=len(raw))
                t.ClearField("raw_data")
    target=candidate/GRAPH
    target.unlink()
    onnx.save_model(model,str(target))
    onnx.checker.check_model(str(target))
    Path(report).write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source");p.add_argument("candidate");p.add_argument("report")
    main(*vars(p.parse_args()).values())
