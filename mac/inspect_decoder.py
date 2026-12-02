#!/usr/bin/env python3
"""Inspect decoder Slice shapes and constant bounds for Core ML feasibility."""
import argparse
import json
from pathlib import Path

def shape_of(value):
    dims=[]
    for d in value.type.tensor_type.shape.dim:
        dims.append(d.dim_value if d.HasField("dim_value") else (d.dim_param or "?"))
    return dims

def slice_output_shape(input_shape, starts, ends, axes=None, steps=None):
    """Infer a Slice output shape when input dimensions and bounds are static."""
    if input_shape is None or any(not isinstance(d,int) for d in input_shape):
        return None
    if starts is None or ends is None:
        return None
    starts=[int(x) for x in starts];ends=[int(x) for x in ends]
    axes=list(range(len(starts))) if axes is None else [int(x) for x in axes]
    steps=[1]*len(starts) if steps is None else [int(x) for x in steps]
    if not (len(starts)==len(ends)==len(axes)==len(steps)):
        return None
    result=list(input_shape)
    rank=len(result)
    for start,end,axis,step in zip(starts,ends,axes,steps):
        if step==0:return None
        axis=axis+rank if axis<0 else axis
        if not 0<=axis<rank:return None
        result[axis]=len(range(*slice(start,end,step).indices(result[axis])))
    return result

def small_value(value):
    if value is None:return None
    a=value if hasattr(value,"shape") else None
    if a is None:return value
    if hasattr(a,"data_type"):
        from onnx import numpy_helper
        arr=numpy_helper.to_array(a)
    else:arr=a
    if arr.size<=128:return arr.tolist()
    return {"shape":list(arr.shape),"dtype":str(arr.dtype),"elements":int(arr.size)}

def inspect(model_path):
    import onnx
    from onnx import TensorProto, numpy_helper
    model=onnx.load(str(model_path),load_external_data=False)
    inference_error=None
    try:
        model=onnx.shape_inference.infer_shapes(model,strict_mode=False,data_prop=True)
    except Exception as exc:
        inference_error=repr(exc)
    graph=model.graph
    infos={x.name:x for x in list(graph.input)+list(graph.output)+list(graph.value_info)}
    initializers={x.name:x for x in graph.initializer}
    producers={out:n for n in graph.node for out in n.output}
    consumers={}
    for node in graph.node:
        for name in node.input:
            consumers.setdefault(name,[]).append(node)

    def constant(name,depth=0):
        if not name or depth>4:return None
        tensor=initializers.get(name)
        if tensor is not None:
            if tensor.data_location==TensorProto.EXTERNAL:return None
            try:return numpy_helper.to_array(tensor)
            except Exception:return None
        node=producers.get(name)
        if node is None:return None
        if node.op_type=="Constant":
            for attr in node.attribute:
                if attr.name=="value":return numpy_helper.to_array(attr.t)
                if attr.name=="value_int":return attr.i
                if attr.name=="value_ints":return list(attr.ints)
        if node.op_type in ("Identity","Cast") and node.input:
            return constant(node.input[0],depth+1)
        return None

    def as_list(name,default=None):
        value=constant(name)
        if value is None:return default
        if hasattr(value,"tolist"):value=value.tolist()
        if isinstance(value,(int,float)):return [int(value)]
        if isinstance(value,list):
            while len(value)==1 and isinstance(value[0],list):value=value[0]
            return value
        return default

    zero_values=[]
    for name,value in infos.items():
        if value.type.HasField("tensor_type"):
            dims=shape_of(value)
            if 0 in dims:
                zero_values.append({"name":name,"shape":dims,
                                    "producer":None if name not in producers else
                                    {"op":producers[name].op_type,"name":producers[name].name},
                                    "consumers":[{"op":n.op_type,"name":n.name} for n in consumers.get(name,[])[:8]]})

    slices=[]
    for node in graph.node:
        if node.op_type!="Slice":continue
        data=node.input[0] if node.input else ""
        input_shape=shape_of(infos[data]) if data in infos else None
        starts=as_list(node.input[1]) if len(node.input)>1 else None
        ends=as_list(node.input[2]) if len(node.input)>2 else None
        axes=as_list(node.input[3]) if len(node.input)>3 else None
        steps=as_list(node.input[4]) if len(node.input)>4 else None
        computed=slice_output_shape(input_shape,starts,ends,axes,steps)
        output_shapes={name:shape_of(infos[name]) for name in node.output if name in infos}
        inferred_zero=any(0 in shape for shape in output_shapes.values())
        computed_zero=computed is not None and 0 in computed
        relevant=("text_decoder/layers." in node.name or inferred_zero or computed_zero)
        if relevant:
            slices.append({"name":node.name,"inputs":list(node.input),"outputs":list(node.output),
                           "input_shape":input_shape,"starts":starts,"ends":ends,"axes":axes,"steps":steps,
                           "computed_output_shape":computed,"inferred_output_shapes":output_shapes,
                           "zero_length":bool(inferred_zero or computed_zero),
                           "consumers":{name:[{"op":n.op_type,"name":n.name} for n in consumers.get(name,[])[:8]]
                                        for name in node.output}})

    empty_name="/Constant_5_output_0"
    empty=constant(empty_name)
    pow_nodes=[]
    for node in graph.node:
        if node.op_type=="Pow":
            pow_nodes.append({"name":node.name,"inputs":list(node.input),"outputs":list(node.output),
                              "input_shapes":{name:shape_of(infos[name]) for name in node.input if name in infos}})
    return {"onnx_version":onnx.__version__,"model":str(model_path),"model_bytes":model_path.stat().st_size,
            "node_count":len(graph.node),"input_shapes":{x.name:shape_of(x) for x in graph.input},
            "output_shapes":{x.name:shape_of(x) for x in graph.output},
            "shape_inference_error":inference_error,"zero_dimension_values":zero_values,
            "slice_count":sum(n.op_type=="Slice" for n in graph.node),
            "relevant_slices":slices,"zero_length_slice_count":sum(x["zero_length"] for x in slices),
            "pow_node_count":len(pow_nodes),"pow_nodes":pow_nodes,
            "empty_constant":None if empty is None else small_value(empty),
            "empty_constant_consumers":[{"op":n.op_type,"name":n.name} for n in consumers.get(empty_name,[])]}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("model",type=Path)
    p.add_argument("--json",type=Path)
    a=p.parse_args()
    result=inspect(a.model)
    if a.json:
        a.json.parent.mkdir(parents=True,exist_ok=True)
        a.json.write_text(json.dumps(result,indent=2)+"\\n")
    print("ONNX",result["onnx_version"],"nodes",result["node_count"],"slices",result["slice_count"],
          "zero-dimension values",len(result["zero_dimension_values"]),
          "zero-length relevant slices",result["zero_length_slice_count"],
          "Pow nodes",result["pow_node_count"],flush=True)
    if result["shape_inference_error"]:print("SHAPE INFERENCE WARNING",result["shape_inference_error"],flush=True)
    for item in result["zero_dimension_values"]:
        print("ZERO VALUE",json.dumps(item,sort_keys=True),flush=True)
    for item in result["relevant_slices"]:
        if item["zero_length"]:
            print("ZERO SLICE",json.dumps(item,sort_keys=True),flush=True)
    if a.json:print("JSON report",a.json,flush=True)

if __name__=="__main__":main()
