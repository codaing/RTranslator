"""Direct, layout-preserving TensorFlow lowering of the static encoder.

Partition the topologically ordered graph, preserving EVERY live activation
across cuts. Convert each partition to integer TFLite, calibrate with actual
float activations, and chain the quantized outputs through all partitions.
No audio segmentation, no model pruning, no TPU placement claim.
"""
import argparse
import collections
import gc
import json
import math
from pathlib import Path
import shutil
import time
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh
import tensorflow as tf

def lower(node, a):
    op=node.op_type
    p={x.name:h.get_attribute_value(x) for x in node.attribute}
    if op=="Reshape":
        shape=np.asarray(a[1],dtype=np.int64).copy()
        if not p.get("allowzero",0):
            for i in np.flatnonzero(shape==0):shape[i]=a[0].shape[int(i)]
        return [tf.reshape(a[0],shape)]
    if op=="Transpose":return [tf.transpose(a[0],p.get("perm"))]
    if op=="MatMul":return [tf.linalg.matmul(a[0],a[1])]
    if op=="Add":return [a[0]+a[1]]
    if op=="Mul":return [a[0]*a[1]]
    if op=="Sigmoid":return [tf.math.sigmoid(a[0])]
    if op=="Relu":return [tf.nn.relu(a[0])]
    if op=="Softmax":return [tf.nn.softmax(a[0],axis=p.get("axis",-1))]
    if op=="LayerNormalization":
        if len(node.output)!=1 or p.get("stash_type",1)!=1:
            raise ValueError("unsupported normalization outputs or stash type")
        x=a[0];axis=p.get("axis",-1)%len(x.shape)
        axes=list(range(axis,len(x.shape)))
        mean=tf.reduce_mean(x,axis=axes,keepdims=True)
        centered=x-mean
        variance=tf.reduce_mean(tf.square(centered),axis=axes,keepdims=True)
        y=centered*tf.math.rsqrt(variance+p.get("epsilon",1e-5))*a[1]
        if len(a)>2 and a[2] is not None:y=y+a[2]
        return [y]
    if op=="Split":
        axis=p.get("axis",0);sizes=np.asarray(a[1]).tolist() if len(a)>1 and a[1] is not None else len(node.output)
        return tf.split(a[0],sizes,axis=axis)
    if op=="Pad":
        if p.get("mode",b"constant")!=b"constant":raise ValueError("unsupported pad mode")
        rank=len(a[0].shape);pads=np.asarray(a[1]).reshape(2,-1)
        axes=list(range(rank)) if len(a)<4 or a[3] is None else [int(v)%rank for v in np.asarray(a[3])]
        full=np.zeros((rank,2),dtype=np.int32)
        for i,axis in enumerate(axes):full[axis]=pads[:,i]
        x=a[0];start=np.maximum(-full[:,0],0);end=np.asarray(x.shape)-np.maximum(-full[:,1],0)
        if np.any(full<0):x=tf.slice(x,start,end-start)
        value=0 if len(a)<3 or a[2] is None else np.asarray(a[2]).item()
        return [tf.pad(x,np.maximum(full,0),constant_values=value)]
    if op=="GatherElements":
        # ONNX selects one element per index, not an outer-product gather.
        # All Shaw indices became constants during static specialization.
        x=a[0];idx=np.asarray(a[1]);rank=len(x.shape);axis=p.get("axis",0)%rank
        perm=[i for i in range(rank) if i!=axis]+[axis]
        idx=np.transpose(idx,perm)
        x=tf.transpose(x,perm)
        if tuple(x.shape[:-1])!=idx.shape[:-1]:
            x=tf.slice(x,[0]*rank,list(idx.shape[:-1])+[int(x.shape[-1])])
        idx=np.where(idx<0,idx+int(x.shape[-1]),idx).astype(np.int32)
        if np.any(idx<0) or np.any(idx>=int(x.shape[-1])):raise ValueError("gather index out of range")
        y=tf.gather(x,idx,axis=rank-1,batch_dims=rank-1)
        return [tf.transpose(y,np.argsort(perm).tolist())]
    if op=="Conv":
        x=a[0];w=np.asarray(a[1]);rank=w.ndim-2
        if rank not in (1,2) or p.get("auto_pad",b"NOTSET")!=b"NOTSET":
            raise ValueError("unsupported convolution")
        group=int(p.get("group",1));strides=list(p.get("strides",[1]*rank));dilations=list(p.get("dilations",[1]*rank))
        pads=np.asarray(p.get("pads",[0]*(2*rank))).reshape(2,rank).T
        # ONNX NCW/NCHW -> TensorFlow NHWC, restore original order afterwards.
        if rank==1:
            x=tf.expand_dims(tf.transpose(x,[0,2,1]),1)
            w=w[:,:,None,:];strides=[1]+strides;dilations=[1]+dilations
            pads=np.concatenate([np.zeros((1,2),np.int64),pads],axis=0)
        else:x=tf.transpose(x,[0,2,3,1])
        x=tf.pad(x,[[0,0],pads[0].tolist(),pads[1].tolist(),[0,0]])
        cin=int(x.shape[-1]);cout=w.shape[0]
        if cin!=w.shape[1]*group or cout%group:raise ValueError("bad grouped convolution")
        if group==cin and w.shape[1]==1:
            # [out,1,H,W] -> [H,W,input,multiplier]
            kernel=w[:,0,:,:].reshape(cin,cout//cin,*w.shape[2:]).transpose(2,3,0,1)
            y=tf.nn.depthwise_conv2d(x,tf.constant(kernel),strides=[1,*strides,1],padding="VALID",dilations=dilations)
        else:
            parts=tf.split(x,group,axis=-1) if group>1 else [x]
            weights=np.split(w,group,axis=0)
            ys=[tf.nn.conv2d(v,tf.constant(k.transpose(2,3,1,0)),strides=[1,*strides,1],
                              padding="VALID",dilations=[1,*dilations,1]) for v,k in zip(parts,weights)]
            y=tf.concat(ys,axis=-1) if group>1 else ys[0]
        if len(a)>2 and a[2] is not None:y=tf.nn.bias_add(y,a[2])
        return [tf.transpose(tf.squeeze(y,axis=1),[0,2,1]) if rank==1 else tf.transpose(y,[0,3,1,2])]
    raise ValueError("unsupported static operator: "+op+" at "+node.name)

def plan(graph,limit=256*1024*1024):
    """Choose small-live-frontier cuts near the weight budget, never drop a dependency."""
    nodes=list(graph.node);weights={t.name:t for t in graph.initializer}
    last={v.name:len(nodes) for v in graph.output}
    for i,n in enumerate(nodes):
        for name in n.input:
            if name and name not in weights:last[name]=max(i,last.get(name,-1))
    live={v.name for v in graph.input if v.name not in weights}
    frontier=[set(live)]
    for i,n in enumerate(nodes):
        live.update(o for o in n.output if o and last.get(o,-1)>i)
        live={name for name in live if last.get(name,-1)>i}
        frontier.append(set(live))
    if not all(v.name in frontier[-1] for v in graph.output):raise ValueError("invalid topological frontier")
    spans=[];start=0
    while start<len(nodes):
        used=set();size=0;choices=[];end=start
        while end<len(nodes):
            for name in nodes[end].input:
                if name in weights and name not in used:
                    t=weights[name];used.add(name)
                    # All static encoder weights are floats/integers, estimate
                    # memory by actual dtype size without reading the weight.
                    size+=math.prod(t.dims)*np.dtype(h.tensor_dtype_to_np_dtype(t.data_type)).itemsize
            end+=1
            if size>=limit//2:choices.append((len(frontier[end]),-end,end))
            if size>=limit:break
        cut=len(nodes) if end==len(nodes) else min(choices)[2] if choices else end
        if cut<=start:raise ValueError("empty partition")
        # Only read inputs actually used in this span. Values needed by later
        # spans remain in the caller's dictionary (no passthrough quantization).
        made={o for n in nodes[start:cut] for o in n.output if o}
        consumed={v for n in nodes[start:cut] for v in n.input if v and v not in weights}
        ins=sorted(consumed-made)
        outs=sorted(made&frontier[cut])
        if not ins or not outs or not set(ins)<=frontier[start]:
            raise ValueError("invalid partition interface")
        spans.append((start,cut,ins,outs,frontier[cut]))
        start=cut
    return spans

def make_module(nodes,ins,outs,weights,base,examples):
    constants={}
    for n in nodes:
        for name in n.input:
            if name in weights and name not in constants:
                constants[name]=nh.to_array(weights[name],base_dir=str(base))
    specs=[tf.TensorSpec(examples[name].shape,tf.float32,name="input_"+str(i)) for i,name in enumerate(ins)]
    if any(examples[n].dtype!=np.float32 for n in ins):raise ValueError("nonfloat partition boundary")
    class Block(tf.Module):
        @tf.function(input_signature=specs,autograph=False)
        def run(self,*args):
            vals=dict(zip(ins,args))
            for n in nodes:
                a=[vals[name] if name in vals else constants[name] if name in constants else None for name in n.input]
                if any(v is None and name for v,name in zip(a,n.input)):raise ValueError("missing input at "+n.name)
                # Force data inputs to tensors, keep static shape/index/weight
                # constants as NumPy arrays for exact lowering of attributes.
                if n.op_type not in ("Conv","Pad","GatherElements","Reshape","Split"):
                    a=[tf.convert_to_tensor(v) if v is not None else None for v in a]
                elif a:a[0]=tf.convert_to_tensor(a[0])
                results=lower(n,a)
                if len(results)!=len(n.output):raise ValueError("operator output count "+n.name)
                vals.update(zip(n.output,results))
            return tuple(vals[n] for n in outs)
    return Block()

def quantize(block,examples,ins,profile="int8"):
    converter=tf.lite.TFLiteConverter.from_concrete_functions([block.run.get_concrete_function()],block)
    if profile=="fp32":
        converter.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS]
        return converter.convert()
    converter.optimizations=[tf.lite.Optimize.DEFAULT]
    if profile=="fp16-weights":
        converter.target_spec.supported_types=[tf.float16]
        converter.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS]
        return converter.convert()
    # Signature dictionary preserves input identity even if TFLite reorders inputs.
    converter.representative_dataset=lambda:({("input_"+str(i)):v[n] for i,n in enumerate(ins)} for v in examples)
    if profile=="int8":
        converter.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type=tf.int8;converter.inference_output_type=tf.int8
        return converter.convert()
    if profile=="int16x8":
        # Keep unsupported arithmetic in float instead of forcing a
        # conversion error. Use float boundaries; inspect actual 16x8 kernels.
        converter.target_spec.supported_ops=[
            tf.lite.OpsSet.EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8,
            tf.lite.OpsSet.TFLITE_BUILTINS]
        return converter.convert()
    if profile!="linear-int8":raise ValueError("unknown quantization profile")
    # Keep normalization, attention products, residuals and nonlinear math
    # in float; permit only weight-bearing dense and convolution kernels
    # to use integer arithmetic. Verify the actual TFLite tensor types below.
    converter.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS]
    deny=["MEAN","SUB","SQUARED_DIFFERENCE","RSQRT","ADD","MUL","LOGISTIC",
          "SOFTMAX","BATCH_MATMUL","GATHER","RESHAPE","TRANSPOSE","PAD","SPLIT","RELU"]
    options=tf.lite.experimental.QuantizationDebugOptions(denylisted_ops=deny,fully_quantize=False)
    debugger=tf.lite.experimental.QuantizationDebugger(converter=converter,
        debug_dataset=converter.representative_dataset,debug_options=options)
    return debugger.get_nondebug_quantized_model()

def invoke(blob, values, ins, outs, profile="int8", diagnostics=False, fixture=None):
    it=tf.lite.Interpreter(model_content=blob,num_threads=4,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it.allocate_tensors()
    signatures=it.get_signature_list()
    if len(signatures)!=1:raise ValueError("expected one TFLite signature")
    runner=it.get_signature_runner(next(iter(signatures)))
    details=runner.get_input_details();od=runner.get_output_details()
    expected_in={"input_"+str(i) for i in range(len(ins))}
    expected_out={"output_"+str(i) for i in range(len(outs))}
    if set(details)!=expected_in or set(od)!=expected_out:raise ValueError("unexpected TFLite signature: "+repr(signatures))
    def q(v,info):
        scale,zero=info["quantization"]
        if tuple(info["shape"])!=v.shape:raise ValueError("bad input shape")
        dtype=info["dtype"]
        if dtype==np.float32 and profile!="int8":return v.astype(np.float32)
        if dtype not in (np.int8,np.int16) or scale<=0:raise ValueError("bad integer input")
        if profile=="int8" and dtype!=np.int8:raise ValueError("expected int8 input")
        limits=np.iinfo(dtype)
        return np.clip(np.rint(v/scale)+zero,limits.min,limits.max).astype(dtype)
    inputs={k:q(values[ins[i]],details[k]) for i,k in enumerate("input_"+str(j) for j in range(len(ins)))}
    start=time.perf_counter();raw=runner(**inputs);elapsed=time.perf_counter()-start
    result={}
    for i,n in enumerate(outs):
        key="output_"+str(i);scale,zero=od[key]["quantization"]
        dtype=od[key]["dtype"]
        if dtype==np.float32 and profile!="int8":result[n]=raw[key]
        else:
            if dtype not in (np.int8,np.int16) or scale<=0:raise ValueError("bad integer output")
            if profile=="int8" and dtype!=np.int8:raise ValueError("expected int8 output")
            result[n]=(raw[key].astype(np.float32)-zero)*scale
    ops=collections.Counter(v["op_name"] for v in it._get_ops_details())
    if any(k.startswith("Flex") or k=="CUSTOM" for k in ops):raise ValueError("nonbuiltin op")
    if not diagnostics:return result,elapsed,dict(ops)
    tensors={t["index"]:t for t in it.get_tensor_details()}
    types=collections.Counter()
    linear={"FULLY_CONNECTED","CONV_2D","DEPTHWISE_CONV_2D"}
    for op in it._get_ops_details():
        kind=op["op_name"]
        if kind not in linear:continue
        indices=list(op["inputs"][:2])+list(op["outputs"])
        dtypes=[tensors[int(i)]["dtype"] for i in indices]
        if all(t==np.int8 for t in dtypes):mode="int8"
        elif dtypes[:2]==[np.int16,np.int8] and all(t==np.int16 for t in dtypes[2:]):mode="int16x8"
        elif all(t==np.float32 for t in dtypes):mode="fp32"
        else:mode="/".join(np.dtype(t).name for t in dtypes)
        types[kind+"/"+mode]+=1
    storage=collections.Counter(np.dtype(t["dtype"]).name for t in tensors.values())
    if fixture is not None:
        # Exact host inputs/outputs for each block of the chained test.
        # Independent device block validation is not end-to-end execution.
        io={"inputs":[],"outputs":[]}
        for direction,arrays,infos,names,keys in (
                ("inputs",inputs,details,ins,expected_in),
                ("outputs",raw,od,outs,expected_out)):
            prefix="input_" if direction=="inputs" else "output_"
            for i,n in enumerate(names):
                key=prefix+str(i);info=infos[key];v=arrays[key]
                filename=fixture.name+"."+key+".bin"
                v.astype(v.dtype.newbyteorder("<"),copy=False).tofile(fixture.parent/filename)
                io[direction].append({"activation":n,"signature":key,"tensor_name":info["name"],
                    "tensor_index":int(info["index"]),"shape":list(v.shape),"dtype":v.dtype.name,
                    "quantization":[float(info["quantization"][0]),int(info["quantization"][1])],
                    "file":filename})
        (fixture.parent/(fixture.name+".io.json")).write_text(json.dumps(io,indent=2)+"\n")
    return result,elapsed,dict(ops),dict(types),dict(storage)

def run(path,report,profile="int8"):
    model=onnx.load(str(path),load_external_data=False);g=model.graph
    weights={t.name:t for t in g.initializer};nodes=list(g.node)
    spans=plan(g)
    print("Partition count",len(spans),flush=True)
    calibration=np.load(report/"calibration.npy")
    x=np.load(report/"test.npy");reference=np.load(report/"reference.npy")
    samples=[{"fbank":v[None,...]} for v in calibration]+[{"fbank":x}]
    quantized={"fbank":x};rows=[]
    candidate=report/"partition-candidate";candidate.mkdir(exist_ok=True)
    try:
        for i,(start,end,ins,outs,live) in enumerate(spans):
            print("Partition",i,"nodes",start,end,"inputs",ins,"outputs",outs,flush=True)
            tf.keras.backend.clear_session()
            block=make_module(nodes[start:end],ins,outs,weights,path.parent,samples[-1])
            blob=quantize(block,samples[:-1],ins,profile)
            filename=f"encoder-part-{i:02d}.tflite"
            q,elapsed,ops,types,storage=invoke(blob,quantized,ins,outs,profile,True,candidate/Path(filename).stem)
            local,_,_=invoke(blob,samples[-1],ins,outs,profile)
            quantized.update(q)
            for v in samples:
                y=block.run(*(tf.convert_to_tensor(v[n]) for n in ins))
                v.update({n:t.numpy() for n,t in zip(outs,y)})
                for activation in list(v):
                    if activation not in live:del v[activation]
            for activation in list(quantized):
                if activation not in live:del quantized[activation]
            def error(a,b):
                if a.shape!=b.shape or not np.isfinite(a).all():raise ValueError("invalid block output")
                return float(np.linalg.norm(a.astype(np.float64)-b)/max(np.linalg.norm(b.astype(np.float64)),1e-12))
            local_nrms={n:error(local[n],samples[-1][n]) for n in outs}
            chained_nrms={n:error(quantized[n],samples[-1][n]) for n in outs}
            print("block error",json.dumps({"partition":i,"local_nrms":local_nrms,"chained_nrms":chained_nrms,"linear_types":types}),flush=True)
            (candidate/filename).write_bytes(blob)
            rows.append({"file":filename,"node_range":[start,end],"input_names":ins,"output_names":outs,
                         "input_signature":["input_"+str(j) for j in range(len(ins))],
                         "output_signature":["output_"+str(j) for j in range(len(outs))],
                         "live_after":sorted(live),"bytes":len(blob),"host_cpu_seconds":elapsed,"operators":ops,
                         "linear_kernel_types":types,"tensor_dtype_counts":storage,
                         "io_manifest":Path(filename).stem+".io.json",
                         "local_nrms":local_nrms,"chained_nrms":chained_nrms})
            del blob,block;gc.collect()
        def nrms(y):
            if y.shape!=reference.shape or not np.isfinite(y).all():raise ValueError("invalid final output")
            return float(np.linalg.norm(y.astype(np.float64)-reference)/max(np.linalg.norm(reference.astype(np.float64)),1e-12))
        float_error=nrms(samples[-1]["encoded"]);int_error=nrms(quantized["encoded"])
        coverage=collections.Counter()
        for row in rows:coverage.update(row["linear_kernel_types"])
        integer=sum(v for k,v in coverage.items() if k.endswith("/int8"))
        wide=sum(v for k,v in coverage.items() if k.endswith("/int16x8"))
        total=sum(coverage.values())
        fp16_tensors=sum(r["tensor_dtype_counts"].get("float16",0) for r in rows)
        profile_ok={"fp32":total>0,"fp16-weights":fp16_tensors>0,
                    "int16x8":wide>0,"linear-int8":integer>0,"int8":integer>0}[profile]
        limit=1e-4 if profile=="fp32" else .05
        result={"profile":profile,"partitions":rows,"float_nrms":float_error,"candidate_nrms":int_error,
                "linear_kernel_types":dict(coverage),"int8_linear_op_fraction":integer/max(total,1),
                "int16x8_linear_op_fraction":wide/max(total,1),"fp16_tensor_count":fp16_tensors,
                "host_cpu_seconds_sum":sum(r["host_cpu_seconds"] for r in rows),
                "host_screen_pass":float_error<=1e-4 and int_error<=limit and profile_ok,
                "scope":"one fixed shape; overlapping public calibration and test windows; no TPU proof"}
        (report/"encoder-tflite-report.json").write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps(result),flush=True)
        if not result["host_screen_pass"]:raise ValueError("full chained encoder did not pass reference and precision gates")
        (candidate/"manifest.json").write_text(json.dumps(result,indent=2)+"\n")
        np.save(candidate/"test.npy",x);np.save(candidate/"reference.npy",reference)
        np.save(candidate/"host-candidate-output.npy",quantized["encoded"])
        (candidate/"DEVICE-TEST.txt").write_text(
            "Fixed input [1,1332,80]. All block IO manifests contain exact host-chain raw input/output bytes. "
            "Test on google-edgetpu with NNAPI CPU disabled, explicit accelerator name and provider/delegation evidence. "
            "FP32 and FP16-weight profiles permit an additional NNAPI relaxed FP16 test (nnapi_allow_fp16=true); "
            "FP16 weight storage is not evidence of FP16 arithmetic. "
            "Also compare TFLite GPU delegate for floating-point models. "
            "Independent block results do not establish full-chain speed or accuracy. "
            "No APK integration, no arbitrary lengths, no speech accuracy claim.\n")
        (candidate/"MODEL-LICENSE.txt").write_text("Meta SeamlessStreaming weights CC BY-NC 4.0, revision 9a081e935c29c6b1e0e05bcbf3fcb623ad306524; modified with static graph partition and TFLite precision conversion. Experimental noncommercial only.\n")
    except Exception:
        shutil.rmtree(candidate,ignore_errors=True)
        raise

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("model",type=Path);p.add_argument("report",type=Path)
    p.add_argument("--profile",choices=["int8","linear-int8","fp32","fp16-weights","int16x8"],default="int8")
    a=p.parse_args();run(a.model.resolve(),a.report,a.profile)
