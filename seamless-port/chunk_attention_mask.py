"""Architecture screen: chunk-causal Shaw attention, no caching or training.
Original graph weights and downstream adaptor unchanged. This changes the
attention function, not a mathematically equivalent optimization.
"""
import argparse
from pathlib import Path
import numpy as np
import onnx
from onnx import helper as h, TensorProto as T, numpy_helper as nh
from encoder_cache_audit import attention_plan

def add_mask(model,targets,chunk):
    if chunk<=0:raise ValueError("positive chunk required")
    g=model.graph
    names=set(targets)
    found=set();nodes=[]
    for node in g.node:
        if node.op_type!="Softmax" or node.output[0] not in names:
            nodes.append(node);continue
        if len(node.input)!=1:raise ValueError("unexpected Softmax inputs")
        axis=next((a.i for a in node.attribute if a.name=="axis"),-1)
        if axis not in (-1,3):raise ValueError("expected last-axis attention")
        p="chunk_mask_"+str(len(found))+"_"
        def const(name,value,dtype):
            g.initializer.append(nh.from_array(np.asarray(value,dtype=dtype),name=p+name))
            return p+name
        zero=const("zero",0,np.int64);one=const("one",1,np.int64)
        qi=const("qi",2,np.int64);ki=const("ki",3,np.int64)
        width=const("width",chunk,np.int64)
        row_axis=const("row_axis",[1],np.int64);col_axis=const("col_axis",[0],np.int64)
        neg=const("negative_inf",-np.inf,np.float32)
        exact_zero=const("exact_zero",0.,np.float32)
        def emit(op,ins,out):
            nodes.append(h.make_node(op,ins,[p+out],name=p+out))
            return p+out
        logits=node.input[0]
        shape=emit("Shape",[logits],"shape")
        qlen=emit("Gather",[shape,qi],"qlen")
        klen=emit("Gather",[shape,ki],"klen")
        q=emit("Range",[zero,qlen,one],"q")
        k=emit("Range",[zero,klen,one],"k")
        qb=emit("Unsqueeze",[emit("Div",[q,width],"qb"),row_axis],"qrow")
        kb=emit("Unsqueeze",[emit("Div",[k,width],"kb"),col_axis],"kcol")
        allowed=emit("LessOrEqual",[kb,qb],"allowed")
        node.input[0]=emit("Where",[allowed,logits,neg],"masked")
        original=node.output[0]
        # Keep the original tensor name for consumers and graph outputs. Some
        # vector Softmax implementations produce tiny nonzero values even
        # for -inf inputs; enforce the dependency mask on the result itself.
        node.output[0]=p+"raw_softmax"
        found.add(original);nodes.append(node)
        nodes.append(h.make_node("Where",[allowed,node.output[0],exact_zero],[original],name=p+"exact"))
    if found!=names:raise ValueError("missing attention targets")
    del g.node[:];g.node.extend(nodes)
    return model

def build(source,out,chunk):
    source,out=Path(source),Path(out)
    if source.parent.resolve()!=out.parent.resolve():raise ValueError("preserve external-data paths")
    if out.exists():raise ValueError("candidate exists")
    m=onnx.load(str(source),load_external_data=False)
    plan=attention_plan(m)
    add_mask(m,[x["prob"] for x in plan],chunk)
    onnx.save_model(m,str(out));onnx.checker.check_model(str(out))
    return plan

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("source");p.add_argument("out");p.add_argument("--chunk",type=int,required=True)
    a=p.parse_args();build(a.source,a.out,a.chunk)
