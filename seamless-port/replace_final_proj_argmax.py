"""Replace the final vocabulary MatMul with an exact-token fused CPU op.

The original FP16 vocabulary initializer remains in place and is passed as a
constant input. No weights are quantized, pruned, copied, or rewritten.
"""
import argparse
import hashlib
import json
from pathlib import Path
import onnx
from onnx import TensorProto as T, helper as h

DOMAIN = "seamless.finalproj"
SOURCE = "decoder.cached-step.onnx"
TARGET = "decoder.cached-step.final-proj-argmax.onnx"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def value_map(model):
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=False, data_prop=False)
    return {value.name: value for value in
            list(inferred.graph.input) + list(inferred.graph.value_info) + list(inferred.graph.output)}


def trace_initializer(name, producers, initializers):
    chain = []
    seen = set()
    current = name
    while current not in initializers:
        if current in seen or current not in producers:
            raise ValueError("final projection weight is not a constant initializer")
        seen.add(current)
        node = producers[current]
        if node.op_type not in ("Transpose", "Cast", "Identity") or len(node.input) != 1:
            raise ValueError("unsupported final projection weight transform: " + node.op_type)
        chain.append(node)
        current = node.input[0]
    return initializers[current], chain


def elem_type(values, name):
    value = values.get(name)
    if value is None or not value.type.HasField("tensor_type"):
        raise ValueError("missing tensor type for " + name)
    return value.type.tensor_type.elem_type


def transform(model):
    graph = model.graph
    initializers = {value.name: value for value in graph.initializer}
    producers = {output: node for node in graph.node for output in node.output if output}
    consumers = {}
    for node in graph.node:
        for name in node.input:
            if name:
                consumers.setdefault(name, []).append(node)
    values = value_map(model)

    candidates = [node for node in graph.node
                  if node.op_type == "MatMul" and len(node.input) == 2
                  and ("final_proj" in node.name.lower()
                       or "final_proj" in node.input[1].lower())]
    if len(candidates) != 1:
        raise ValueError("expected exactly one named final_proj MatMul, found " + str(len(candidates)))
    matmul = candidates[0]
    activation_name, weight_name = matmul.input
    weight, weight_chain = trace_initializer(weight_name, producers, initializers)
    if weight.data_type != T.FLOAT16 or len(weight.dims) != 2:
        raise ValueError("final projection source weight must be a rank-2 FP16 initializer")

    vocab, dim = map(int, weight.dims)
    if vocab < 10000 or dim < 128 or dim % 16:
        raise ValueError("unexpected vocabulary projection shape " + str(weight.dims))
    activation_type = elem_type(values, activation_name)
    matmul_type = elem_type(values, matmul.output[0])
    if activation_type not in (T.FLOAT16, T.FLOAT):
        raise ValueError("unsupported final projection activation dtype")
    if matmul_type not in (T.FLOAT16, T.FLOAT):
        raise ValueError("unsupported final projection result dtype")

    weight_vi = values.get(weight_name)
    if weight_vi is not None:
        shape = [d.dim_value if d.HasField("dim_value") else None
                 for d in weight_vi.type.tensor_type.shape.dim]
        if shape != [dim, vocab]:
            raise ValueError("unexpected MatMul weight layout " + str(shape))
    if not any(node.op_type == "Transpose" for node in weight_chain):
        raise ValueError("expected tied [vocab,dim] weight transpose")

    logits_name = "logits"
    outputs = {value.name: value for value in graph.output}
    if logits_name not in outputs:
        raise ValueError("final projection graph output 'logits' missing")

    output_chain = []
    current = matmul.output[0]
    while current != logits_name:
        uses = consumers.get(current, [])
        if len(uses) != 1:
            raise ValueError("final projection output has non-exclusive consumers at " + current)
        node = uses[0]
        if node.op_type not in ("Cast", "Identity") or len(node.input) != 1:
            raise ValueError("unsupported operation between final_proj and logits: " + node.op_type)
        output_chain.append(node)
        current = node.output[0]
    if consumers.get(logits_name):
        raise ValueError("logits output is consumed internally")

    removable_weight_nodes = set()
    allowed_weight_uses = {matmul.name}
    for node in weight_chain:
        if all(all(use.name in allowed_weight_uses for use in consumers.get(output, []))
               for output in node.output):
            removable_weight_nodes.add(node.name)
            allowed_weight_uses.add(node.name)

    op_name = "FinalProjArgMaxFp16" if activation_type == T.FLOAT16 else "FinalProjArgMaxFp32"
    custom = h.make_node(
        op_name, [activation_name, weight.name], ["token_id"],
        name="final_proj/FusedMatMulArgMax", domain=DOMAIN,
        vocab=vocab, dim=dim, round_fp16=1 if matmul_type == T.FLOAT16 else 0,
        threads=4,
    )
    remove_names = {matmul.name} | {node.name for node in output_chain} | removable_weight_nodes
    replacement = []
    for node in graph.node:
        if node.name == matmul.name:
            replacement.append(custom)
        elif node.name not in remove_names:
            replacement.append(node)
    del graph.node[:]
    graph.node.extend(replacement)

    old_output = outputs[logits_name]
    index = next(i for i, value in enumerate(graph.output) if value.name == logits_name)
    graph.output.remove(old_output)
    graph.output.insert(index, h.make_tensor_value_info("token_id", T.INT64, [1, 1]))
    for value in list(graph.value_info):
        if value.name == logits_name:
            graph.value_info.remove(value)
    if not any(item.domain == DOMAIN for item in model.opset_import):
        model.opset_import.append(h.make_opsetid(DOMAIN, 1))

    return {
        "component": "decoder",
        "operation": "fused-final-projection-argmax",
        "activation_type": "float16" if activation_type == T.FLOAT16 else "float32",
        "weight_type": "float16",
        "weight_shape": [vocab, dim],
        "weight_bytes": vocab * dim * 2,
        "matmul_output_type": "float16" if matmul_type == T.FLOAT16 else "float32",
        "round_before_argmax": matmul_type == T.FLOAT16,
        "threads": 4,
        "removed_output_nodes": [matmul.name] + [node.name for node in output_chain],
        "removed_weight_transform_nodes": sorted(removable_weight_nodes),
        "weight_initializer": weight.name,
        "token_output": "token_id",
        "parity": "PENDING",
    }


def main(directory, output=None):
    directory = Path(directory).resolve()
    source = directory / SOURCE
    target = Path(output).resolve() if output else directory / TARGET
    model = onnx.load(str(source), load_external_data=False)
    report = transform(model)
    onnx.save_model(model, str(target))
    # Validate from the patched model's directory so external-data references
    # resolve relative to the original shared FP16 weight sidecar.
    onnx.checker.check_model(str(target))
    report.update({
        "source_graph_sha256": sha(source),
        "patched_graph_sha256": sha(target),
        "model_manifest_sha256": sha(directory / "sha256.json"),
        "source_graph": source.name,
        "patched_graph": target.name,
    })
    target.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_directory", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    main(args.model_directory, args.output)
