"""Fuse compatible existing linear projections, without requantizing weights.

Encoder: combine complete dynamic INT8 MatMulInteger/Cast/rescale chains
sharing the exact same quantized activation. Preserve the original integers,
zero points, scales and float rescale ordering; retain the ORT fusion pattern.
Source projection: combine FP16 constant-weight MatMuls sharing an activation.
Decoder: reuse the previously waveform-exact 24-layer FP16 QKV experiment.
No scheduling or attention changes. Host screening only.
"""
import argparse
import collections
import copy
import json
from pathlib import Path
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T
from onnx.external_data_helper import set_external_data
from split_source_projections import deps
from fuse_decoder_qkv import weight, main as fuse_decoder

MAX_COLUMNS=8192
MAX_GROUP=8

def attr(n,key,default=None):
    return next((h.get_attribute_value(a) for a in n.attribute if a.name==key),default)

def inventory(g):
    nodes=list(g.node)
    producers={x:n for n in nodes for x in n.output if x}
    consumers=collections.defaultdict(list)
    for n in nodes:
        for x in n.input:
            if x:consumers[x].append(n)
    outputs={v.name for v in g.output}
    return nodes,producers,consumers,outputs,{t.name:t for t in g.initializer}

def chunks(items):
    batch=[];width=0
    for item in items:
        n=item["w"].shape[1]
        if batch and (len(batch)>=MAX_GROUP or width+n>MAX_COLUMNS):
            if len(batch)>1:yield batch
            batch=[];width=0
        batch.append(item);width+=n
    if len(batch)>1:yield batch

def apply(g,nodes,replacements,remove,added):
    new=[]
    for i,n in enumerate(nodes):
        new.extend(replacements.get(i,[]))
        if i not in remove:new.append(n)
    live={v.name for v in g.output};kept=[]
    for n in reversed(new):
        if any(x in live for x in n.output if x):
            kept.append(n);live.update(deps(n))
    kept.reverse()
    weights=[t for t in list(g.initializer)+added if t.name in live]
    del g.node[:];g.node.extend(kept)
    del g.initializer[:];g.initializer.extend(weights)
    for v in list(g.value_info):
        if v.name not in live:g.value_info.remove(v)

def prefix_for(g):
    used={x for n in g.node for x in list(n.input)+list(n.output)}|{t.name for t in g.initializer}
    prefix="seamless_wide_"
    if any(x.startswith(prefix) for x in used):raise ValueError("candidate name collision")
    return prefix

def standard(n,op):
    return n is not None and n.domain in ("","ai.onnx") and n.op_type==op

def source_transform(model,base):
    g=model.graph;nodes,prod,cons,outputs,init=inventory(g)
    prefix=prefix_for(g);groups=collections.defaultdict(list)
    for i,n in enumerate(nodes):
        if not standard(n,"MatMul") or len(n.input)!=2 or len(n.output)!=1:continue
        resolved=weight(n.input[1],prod,init,base)
        if resolved is None:continue
        w,dtype=resolved
        if w.shape[0]!=1024 or not 0<w.shape[1]<=MAX_COLUMNS:continue
        groups[(n.input[0],dtype)].append({"i":i,"node":n,"w":w,"out":n.output[0]})
    replacements={};remove=set();added=[];report=[]
    for (x,dtype),items in groups.items():
        for batch in chunks(items):
            p=prefix+str(len(report));w=p+"_weight";sizes=p+"_sizes";y=p+"_out"
            joined=np.concatenate([a["w"] for a in batch],axis=1)
            added.extend([nh.from_array(joined,name=w),nh.from_array(np.asarray([a["w"].shape[1] for a in batch],np.int64),name=sizes)])
            new=[];effective=w
            if dtype==T.FLOAT:
                effective=p+"_float"
                new.append(h.make_node("Cast",[w],[effective],to=T.FLOAT,name=p+"/Cast"))
            new.extend([h.make_node("MatMul",[x,effective],[y],name=p+"/MatMul"),
                        h.make_node("Split",[y,sizes],[a["out"] for a in batch],axis=-1,name=p+"/Split")])
            replacements[batch[0]["i"]]=new;remove.update(a["i"] for a in batch)
            report.append({"count":len(batch),"shape":list(joined.shape),"input":x})
    if report:apply(g,nodes,replacements,remove,added)
    return report

def encoder_transform(model,base):
    g=model.graph;nodes,prod,cons,outputs,init=inventory(g)
    prefix=prefix_for(g);groups=collections.defaultdict(list)
    def read(x):
        return nh.to_array(copy.deepcopy(init[x]),base_dir=str(base)) if x in init else None
    def only(x,op):
        c=cons.get(x,[])
        if x in outputs or len(c)!=1 or not standard(c[0],op):return None
        return c[0]
    for i,n in enumerate(nodes):
        if not standard(n,"MatMulInteger") or len(n.input)!=4 or len(n.output)!=1:continue
        aq,wname,az,bzname=n.input
        dq=prod.get(aq)
        if not standard(dq,"DynamicQuantizeLinear") or len(dq.output)!=3 or [dq.output[0],dq.output[2]]!=[aq,az]:continue
        w,z=read(wname),read(bzname)
        if w is None or z is None or w.ndim!=2 or w.dtype not in (np.dtype("int8"),np.dtype("uint8")) or z.dtype!=w.dtype:continue
        k,ncol=w.shape
        if not 0<ncol<=MAX_COLUMNS or k<128 or z.ndim>1 or z.size not in (1,ncol):continue
        cast=only(n.output[0],"Cast")
        if cast is None or attr(cast,"to")!=T.FLOAT:continue
        rescale=only(cast.output[0],"Mul")
        if rescale is None or len(rescale.input)!=2:continue
        scale_name=next((v for v in rescale.input if v!=cast.output[0]),None)
        scale=prod.get(scale_name)
        if not standard(scale,"Mul") or len(scale.input)!=2 or dq.output[1] not in scale.input:continue
        ws=next((v for v in scale.input if v!=dq.output[1]),None)
        s=read(ws)
        if s is None or s.dtype!=np.float32 or s.ndim>1 or s.size not in (1,ncol) or not np.isfinite(s).all() or np.any(s<=0):continue
        # Preserve the integer accumulator and the multiplication order:
        # float(accumulator) * (activation_scale * weight_scale).
        groups[(aq,az,dq.output[1],k,w.dtype.str)].append(
            {"i":i,"node":n,"w":w,"z":np.broadcast_to(z.reshape(-1),(ncol,)),
             "s":np.broadcast_to(s.reshape(-1),(ncol,)),"out":rescale.output[0]})
    replacements={};remove=set();added=[];report=[]
    for (aq,az,ascale,k,dtype),items in groups.items():
        for batch in chunks(items):
            p=prefix+str(len(report));w=p+"_weight";z=p+"_zp";s=p+"_scale";sizes=p+"_sizes"
            joined=np.concatenate([a["w"] for a in batch],axis=1)
            added.extend([nh.from_array(joined,name=w),
                          nh.from_array(np.concatenate([a["z"] for a in batch]),name=z),
                          nh.from_array(np.concatenate([a["s"] for a in batch]),name=s),
                          nh.from_array(np.asarray([a["w"].shape[1] for a in batch],np.int64),name=sizes)])
            # The new output replaces the *final* rescaled output, so
            # backward liveness drops old exclusive cast/rescale chains.
            replacements[batch[0]["i"]]=[
                h.make_node("Mul",[ascale,s],[p+"_scales"],name=p+"/Scale"),
                h.make_node("MatMulInteger",[aq,w,az,z],[p+"_int"],name=p+"/MatMulInteger"),
                h.make_node("Cast",[p+"_int"],[p+"_float"],to=T.FLOAT,name=p+"/Cast"),
                h.make_node("Mul",[p+"_float",p+"_scales"],[p+"_out"],name=p+"/Rescale"),
                h.make_node("Split",[p+"_out",sizes],[a["out"] for a in batch],axis=-1,name=p+"/Split")]
            remove.update(a["i"] for a in batch)
            # Remove duplicate output producers before backward liveness.
            outnames={a["out"] for a in batch}
            remove.update(i for i,n in enumerate(nodes) if any(x in outnames for x in n.output))
            report.append({"count":len(batch),"shape":list(joined.shape),"input":aq})
    if report:apply(g,nodes,replacements,remove,added)
    return report

def save_candidate(model,folder,graph):
    sidecar=folder/(graph+".wide.weights")
    with sidecar.open("xb") as stream:
        for t in model.graph.initializer:
            if t.name.startswith("seamless_wide_") and t.name.endswith("_weight"):
                raw=t.raw_data;offset=stream.tell();stream.write(raw)
                set_external_data(t,location=sidecar.name,offset=offset,length=len(raw))
                t.ClearField("raw_data")
    target=folder/graph
    target.unlink()
    onnx.save_model(model,str(target))
    onnx.checker.check_model(str(target))

def main(base,candidate,out):
    base,candidate,out=Path(base),Path(candidate),Path(out)
    out.mkdir(exist_ok=True,parents=True)
    report={}
    for graph,transform in (("encoder.int8.onnx",encoder_transform),("decoder.source-projections.onnx",source_transform)):
        model=onnx.load(str(base/graph),load_external_data=False)
        groups=transform(model,base)
        report[graph]={"groups":groups,"matmuls_removed":sum(x["count"]-1 for x in groups)}
        if groups:save_candidate(model,candidate,graph)
        del model
    if not any(v["groups"] for v in report.values()):raise ValueError("no additional compatible projection groups")
    fuse_decoder(base,candidate,out/"decoder-qkv.json")
    (out/"wide-fusion.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base");p.add_argument("candidate");p.add_argument("out")
    main(*vars(p.parse_args()).values())
