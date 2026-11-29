"""Bounded-memory diagnostic: replace only two verified FFN cores.

Keep original external weight offsets and original graph I/O. No weight copies,
no change to attention, cache, residual connections or token scheduling.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from collections import defaultdict
import onnx
from onnx import TensorProto as T, helper as h

DOMAIN="seamless.tpu"
def sha(path):
    with path.open("rb") as f:
        digest=hashlib.sha256()
        for chunk in iter(lambda:f.read(1024*1024),b""):digest.update(chunk)
    return digest.hexdigest()

def replace(model):
    g=model.graph
    init={v.name:v for v in g.initializer}
    nodes={n.name:n for n in g.node}
    prod={o:n for n in g.node for o in n.output}
    consumers=defaultdict(list)
    for n in g.node:
        for x in n.input:consumers[x].append(n.name)
    for o in g.output:consumers[o.name].append("GRAPH_OUTPUT")
    inferred=onnx.shape_inference.infer_shapes(model,strict_mode=False,data_prop=False)
    types={v.name:v.type.tensor_type for v in list(inferred.graph.input)+list(inferred.graph.output)+list(inferred.graph.value_info)}
    removed=set();new={}
    def weight(name,shape):
        if name not in prod:raise ValueError("expected transpose for "+name)
        n=prod[name]
        perm=next((list(a.ints) for a in n.attribute if a.name=="perm"),[1,0])
        if n.op_type!="Transpose" or perm!=[1,0] or len(n.input)!=1:raise ValueError("weight transpose "+name)
        return constant(n.input[0],shape)
    def constant(name,shape):
        t=init.get(name)
        if t is None or list(t.dims)!=list(shape) or t.data_type!=T.FLOAT16:raise ValueError("not original FP16 initializer: "+name)
        return name
    def other(add,value):
        if len(add.input)!=2 or value not in add.input:raise ValueError("bias dependency")
        return next(n for n in add.input if n!=value)
    # Leave all other FFNs on their original CPU path.
    for i in (0,12):
        prefix=f"/text_decoder/layers.{i}/ffn/"
        names=[prefix+s for s in ("inner_proj/MatMul","inner_proj/Add","inner_activation/Relu","output_proj/MatMul","output_proj/Add")]
        a,b,c,d,e=[nodes[n] for n in names]
        if [n.op_type for n in (a,b,c,d,e)]!=["MatMul","Add","Relu","MatMul","Add"]:raise ValueError("unexpected FFN "+str(i))
        if list(c.input)!=[b.output[0]] or d.input[0]!=c.output[0]:raise ValueError("nonsequential FFN")
        for n,next_node in zip((a,b,c,d),(b,c,d,e)):
            if consumers[n.output[0]]!=[next_node.name]:raise ValueError("external dependency on internal FFN tensor")
        x=a.input[0];y=e.output[0]
        for v in (x,y):
            t=types.get(v)
            if t is None or t.elem_type!=T.FLOAT16:raise ValueError("not FP16 FFN boundary: "+v)
        w1=weight(a.input[1],(8192,1024));w2=weight(d.input[1],(1024,8192))
        b1=constant(other(b,a.output[0]),(8192,));b2=constant(other(e,d.output[0]),(1024,))
        new[e.name]=h.make_node("FusedFFN",[x,w1,b1,w2,b2],[y],name=prefix+"DirectTpuFFN",domain=DOMAIN,layer=i)
        removed.update(names)
    all_nodes=[new[n.name] if n.name in new else n for n in g.node if n.name not in removed or n.name in new]
    del g.node[:];g.node.extend(all_nodes)
    model.opset_import.append(h.make_opsetid(DOMAIN,1))
    return len(new)

def main(directory,out):
    directory=directory.resolve();out.mkdir(parents=True,exist_ok=True)
    original=directory/"decoder.cached-step.onnx"
    model=onnx.load(str(original),load_external_data=False)
    count=replace(model)
    target=directory/"decoder-tpu-ffn.onnx"
    onnx.save_model(model,str(target))
    onnx.checker.check_model(str(target))
    shutil.copyfile(target,out/target.name)
    meta={"ffns":count,"model_manifest_sha256":sha(directory/"sha256.json"),
          "original_graph_sha256":sha(original),"patched_graph_sha256":sha(target),
          "layers":[0,12],"scope":"two-layer bounded TPU diagnostic; remaining 22 FFNs unchanged"}
    (out/"decoder-tpu-ffn.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(json.dumps(meta),flush=True)
    target.unlink()
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("directory",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();main(a.directory,a.out)
