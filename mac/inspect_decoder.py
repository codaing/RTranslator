#!/usr/bin/env python3
"""Print dtype/shape/producer details for Pow nodes in the projected decoder graph."""
import argparse
from pathlib import Path
import onnx
from onnx import TensorProto, numpy_helper

def shape_of(value):
    dims=[]
    for d in value.type.tensor_type.shape.dim:
        dims.append(d.dim_value if d.HasField("dim_value") else (d.dim_param or "?"))
    return dims

def main():
    p=argparse.ArgumentParser()
    p.add_argument("model",type=Path)
    a=p.parse_args()
    print("onnx",onnx.__version__,"model",a.model,"bytes",a.model.stat().st_size,flush=True)
    model=onnx.load(str(a.model),load_external_data=False)
    try:
        model=onnx.shape_inference.infer_shapes(model,strict_mode=False,data_prop=False)
        print("shape inference: ok",flush=True)
    except Exception as exc:
        print("shape inference warning:",repr(exc),flush=True)
    graph=model.graph
    infos={x.name:x for x in list(graph.input)+list(graph.output)+list(graph.value_info)}
    inits={x.name:x for x in graph.initializer}
    producers={out:n for n in graph.node for out in n.output}
    consumers={}
    for n in graph.node:
        for name in n.input:
            consumers.setdefault(name,[]).append(n)
    zero=[]
    for node in graph.node:
        for name in node.output:
            value=infos.get(name)
            if value is not None and value.type.HasField("tensor_type"):
                dims=shape_of(value)
                if 0 in dims:
                    zero.append((node,name,dims))
    print("\\nZERO-DIMENSION OUTPUTS:",len(zero),flush=True)
    for node,name,dims in zero[:200]:
        print("ZERO",node.op_type,node.name,"output",name,"shape",dims,"inputs",list(node.input),flush=True)
        for input_name in node.input:
            producer=producers.get(input_name)
            if input_name in infos:
                print("  input-shape",input_name,shape_of(infos[input_name]),flush=True)
            if producer is not None:
                print("  input-producer",producer.op_type,producer.name,"outputs",list(producer.output),flush=True)
    empty=producers.get("/Constant_5_output_0")
    if empty is not None:
        print("\\nEMPTY CONSTANT:",empty.name,"consumers",
              [(n.op_type,n.name) for n in consumers.get("/Constant_5_output_0",[])],flush=True)
        for attr in empty.attribute:
            if attr.name=="value":
                t=attr.t
                print("  value",TensorProto.DataType.Name(t.data_type),list(t.dims),
                      numpy_helper.to_array(t).tolist(),flush=True)
    slices=[n for n in graph.node if n.op_type=="Slice" and "text_decoder/layers." in n.name]
    print("\\nDECODER SLICE NODES:",len(slices),flush=True)
    for node in slices[:180]:
        print("SLICE",node.name,"inputs",list(node.input),"outputs",list(node.output),flush=True)
        for input_name in node.input:
            producer=producers.get(input_name)
            if producer is not None and producer.op_type=="Constant":
                for attr in producer.attribute:
                    if attr.name=="value":
                        t=attr.t
                        if __import__("math").prod(t.dims or [1])<=16:
                            print("  CONST",input_name,TensorProto.DataType.Name(t.data_type),
                                  list(t.dims),numpy_helper.to_array(t).tolist(),flush=True)
    nodes=[n for n in graph.node if n.op_type=="Pow"]
    print("\\nPow node count:",len(nodes),flush=True)
    for i,n in enumerate(nodes):
        print("\nPOW",i,"name=",n.name,"inputs=",list(n.input),"outputs=",list(n.output),flush=True)
        for name in list(n.input)+list(n.output):
            if name in inits:
                t=inits[name]
                print(" tensor",name,"dtype",TensorProto.DataType.Name(t.data_type),"shape",list(t.dims),flush=True)
                if t.data_type in (TensorProto.FLOAT,TensorProto.FLOAT16,TensorProto.DOUBLE) and t.dims and __import__("math").prod(t.dims)<=16:
                    print("  value",numpy_helper.to_array(t).tolist(),flush=True)
            elif name in infos:
                v=infos[name]
                dtype=TensorProto.DataType.Name(v.type.tensor_type.elem_type)
                print(" value",name,"dtype",dtype,"shape",shape_of(v),flush=True)
            else:
                print(" value",name,"dtype/shape=unknown",flush=True)
            prod=producers.get(name)
            if prod is not None:
                print("  producer",prod.op_type,prod.name,"inputs",list(prod.input),flush=True)
                if prod.op_type=="Constant":
                    for attr in prod.attribute:
                        if attr.name=="value":
                            t=attr.t
                            print("  constant",TensorProto.DataType.Name(t.data_type),list(t.dims),
                                  numpy_helper.to_array(t).tolist() if __import__("math").prod(t.dims or [1])<=16 else "<large>",flush=True)
            for c in consumers.get(name,[])[:3]:
                print("  consumer",c.op_type,c.name,flush=True)
if __name__=="__main__":
    main()
