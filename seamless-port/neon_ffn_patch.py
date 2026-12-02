"""Replace all 24 proven FP16 FFN dataflows; keep original weight tensors.
No new quantization, changed cadence, or approximate cache reuse.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import onnx
from onnx import TensorProto as T,helper as h

DOMAIN="seamless.neon"
def replace(model,layers=range(24),dim=1024,hidden=8192):
    g=model.graph
    init={t.name:t for t in g.initializer};nodes={n.name:n for n in g.node}
    prod={o:n for n in g.node for o in n.output};cons=defaultdict(list)
    for n in g.node:
        for x in n.input:cons[x].append(n.name)
    for v in g.output:cons[v.name].append("GRAPH_OUTPUT")
    removed=set();replacements={}
    def constant(name,shape):
        t=init.get(name)
        if t is None or list(t.dims)!=list(shape) or t.data_type!=T.FLOAT16:
            raise ValueError("not original FP16 initializer: "+name)
        return name
    def weight(name,shape,consumer):
        n=prod.get(name)
        if n is None or n.op_type!="Transpose" or list(next((a.ints for a in n.attribute if a.name=="perm"),[1,0]))!=[1,0] or len(n.input)!=1:
            raise ValueError("unexpected weight transpose: "+name)
        if cons[name]!=[consumer]:raise ValueError("shared transpose output")
        removed.add(n.name)
        return constant(n.input[0],shape)
    def bias(n,value,shape):
        if len(n.input)!=2 or value not in n.input:raise ValueError("bias dependency")
        return constant(next(x for x in n.input if x!=value),shape)
    for i in layers:
        prefix=f"/text_decoder/layers.{i}/ffn/"
        names=[prefix+s for s in ("inner_proj/MatMul","inner_proj/Add","inner_activation/Relu","output_proj/MatMul","output_proj/Add")]
        a,b,c,d,e=[nodes[n] for n in names]
        if [n.op_type for n in (a,b,c,d,e)]!=["MatMul","Add","Relu","MatMul","Add"]:
            raise ValueError("unexpected FFN structure")
        if list(c.input)!=[b.output[0]] or d.input[0]!=c.output[0]:raise ValueError("nonsequential FFN")
        for n,nxt in zip((a,b,c,d),(b,c,d,e)):
            if cons[n.output[0]]!=[nxt.name]:raise ValueError("shared FFN intermediate")
        w1=weight(a.input[1],(hidden,dim),a.name)
        w2=weight(d.input[1],(dim,hidden),d.name)
        b1=bias(b,a.output[0],(hidden,));b2=bias(e,d.output[0],(dim,))
        replacements[e.name]=h.make_node("HalfFFN",[a.input[0],w1,b1,w2,b2],list(e.output),
                                            name=prefix+"NativeHalfFFN",domain=DOMAIN)
        removed.update(names)
    result=[replacements[n.name] if n.name in replacements else n for n in g.node if n.name not in removed or n.name in replacements]
    del g.node[:];g.node.extend(result)
    if any(x.domain==DOMAIN for x in model.opset_import):raise ValueError("already transformed")
    model.opset_import.append(h.make_opsetid(DOMAIN,1))
    return len(replacements)

def main(directory):
    d=Path(directory)
    source=d/"decoder.cached-step.onnx";target=d/"decoder.neon-ffn.onnx"
    if target.exists():raise ValueError("candidate already exists")
    m=onnx.load(str(source),load_external_data=False)
    if replace(m)!=24:raise ValueError("incomplete FFN inventory")
    onnx.save_model(m,str(target));onnx.checker.check_model(str(target))
    print("Replaced 24 complete FFNs; original FP16 initializer storage retained",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("directory");main(p.parse_args().directory)
