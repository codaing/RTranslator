#!/usr/bin/env python3
"""Exact FP16 constant-fold workaround for Core ML's unsupported p_choose Pow nodes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

MANIFEST = "155a98d195871cb43d7b4e025033948037c390bec8e6338617ec83c90c015107"
VERSION = "pchoose-64-neg-half-to-0.125-fp16-v1"
EXPECTED_NODES = 24
DECODER = "decoder.cached-step.onnx"
SIDECAR = "decoder.cached-step.powfold.json"

def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(4*1024*1024),b""):
            h.update(block)
    return h.hexdigest()

def _constant_value(name, producers, initializers):
    if name in initializers:
        return numpy_helper.to_array(initializers[name])
    node=producers.get(name)
    if node is None or node.op_type!="Constant":
        raise ValueError("p_choose Pow input is not a constant: "+name)
    for attr in node.attribute:
        if attr.name=="value":
            return numpy_helper.to_array(attr.t)
    raise ValueError("Constant node has no tensor value: "+node.name)

def fold_graph(model, expected_nodes=EXPECTED_NODES):
    graph=model.graph
    producers={out:n for n in graph.node for out in n.output}
    initializers={x.name:x for x in graph.initializer}
    consumers={}
    for node in graph.node:
        for name in node.input:
            consumers.setdefault(name,[]).append(node)
    targets=[n for n in graph.node if n.op_type=="Pow" and "p_choose_layer/Pow" in n.name]
    if len(targets)!=expected_nodes:
        raise ValueError(f"expected {expected_nodes} p_choose_layer Pow nodes, found {len(targets)}")
    replacements={}
    removable=set()
    for node in targets:
        if len(node.input)!=2 or len(node.output)!=1:
            raise ValueError("unexpected p_choose Pow interface: "+node.name)
        base=_constant_value(node.input[0],producers,initializers)
        exponent=_constant_value(node.input[1],producers,initializers)
        if (base.shape!=() or exponent.shape!=() or
            base.dtype!=np.float16 or exponent.dtype!=np.float16 or
            float(base)!=64.0 or float(exponent)!=-0.5):
            raise ValueError("unexpected p_choose Pow constants/dtypes: "+node.name)
        value=numpy_helper.from_array(np.asarray(0.125,dtype=np.float16))
        replacements[node.name]=helper.make_node(
            "Constant",inputs=[],outputs=[node.output[0]],
            name=node.name+"_exact_constant_fold",value=value)
        for input_name in node.input:
            producer=producers.get(input_name)
            uses=consumers.get(input_name,[])
            if producer is not None and producer.op_type=="Constant" and len(uses)==1 and uses[0].name==node.name:
                removable.add(producer.name)
    updated=[]
    for node in graph.node:
        if node.name in removable:
            continue
        if node.name in replacements:
            updated.append(replacements[node.name])
        else:
            updated.append(node)
    del graph.node[:]
    graph.node.extend(updated)
    return len(targets)

def self_test():
    base=helper.make_node("Constant",[],["base"],name="base",value=numpy_helper.from_array(np.asarray(64,dtype=np.float16)))
    exponent=helper.make_node("Constant",[],["exponent"],name="exponent",value=numpy_helper.from_array(np.asarray(-0.5,dtype=np.float16)))
    power=helper.make_node("Pow",["base","exponent"],["result"],name="/text_decoder/layers.0/p_choose_layer/Pow")
    output=helper.make_tensor_value_info("result",TensorProto.FLOAT16,[])
    graph=helper.make_graph([base,exponent,power],"pow-fold-self-test",[],[output])
    model=helper.make_model(graph,opset_imports=[helper.make_opsetid("",17)])
    count=fold_graph(model,expected_nodes=1)
    onnx.checker.check_model(model,full_check=False)
    nodes=[n for n in model.graph.node if n.output and n.output[0]=="result"]
    assert count==1 and len(nodes)==1 and nodes[0].op_type=="Constant"
    value=numpy_helper.to_array(next(a.t for a in nodes[0].attribute if a.name=="value"))
    assert value.dtype==np.float16 and value.shape==() and float(value)==0.125
    print("PASS: exact FP16 scalar Pow constant fold")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("model",nargs="?",type=Path)
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:
        self_test()
        return
    if a.model is None:
        p.error("model path is required")
    model_path=a.model.resolve()
    directory=model_path.parent
    manifest=directory/"sha256.json"
    if digest(manifest)!=MANIFEST:
        raise SystemExit("refusing to patch: original model manifest SHA-256 mismatch")
    hashes=json.loads(manifest.read_text())
    expected=hashes.get(DECODER)
    if not expected:
        raise SystemExit("refusing to patch: decoder hash missing from original manifest")
    sidecar_path=directory/SIDECAR
    current=digest(model_path)
    if current!=expected:
        if sidecar_path.is_file():
            info=json.loads(sidecar_path.read_text())
            if (info.get("version")==VERSION and info.get("model_manifest_sha256")==MANIFEST and
                info.get("source_sha256")==expected and info.get("patched_sha256")==current and
                info.get("folded_nodes")==EXPECTED_NODES and info.get("constant_value_fp16")==0.125):
                print("Already patched and verified:",json.dumps(info,sort_keys=True))
                return
        raise SystemExit("refusing to patch: decoder is not the original manifest-matched graph")
    model=onnx.load(str(model_path),load_external_data=False)
    count=fold_graph(model)
    fd,tmp=tempfile.mkstemp(prefix="decoder-powfold-",suffix=".onnx",dir=str(directory))
    os.close(fd)
    try:
        onnx.save_model(model,tmp,save_as_external_data=False)
        # Check by path so ONNX resolves external tensor files relative to the model directory.
        onnx.checker.check_model(tmp,full_check=False)
        patched=digest(tmp)
        os.replace(tmp,model_path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)
    info={"version":VERSION,"model_manifest_sha256":MANIFEST,"source_sha256":expected,
          "patched_sha256":patched,"folded_nodes":count,"constant_value_fp16":0.125}
    sidecar_path.write_text(json.dumps(info,indent=2)+"\n")
    print("PASS: folded",count,"FP16 p_choose Pow constants")
    print(json.dumps(info,indent=2))
if __name__=="__main__":
    main()
