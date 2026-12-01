"""Shared GPT-2 weight format helpers.

The on-disk format is documented in docs/weight_format.md. This module does not
import PyTorch, so the conversion tests can run without downloading a model.
"""

import struct
import sys

FORMAT_VERSION = 1
FNV_OFFSET = 2166136261
FNV_PRIME = 16777619

BLOCK_SUFFIXES = (
    "ln_1.weight",
    "ln_1.bias",
    "q.weight",
    "q.bias",
    "k.weight",
    "k.bias",
    "v.weight",
    "v.bias",
    "attn_proj.weight",
    "attn_proj.bias",
    "ln_2.weight",
    "ln_2.bias",
    "fc.weight",
    "fc.bias",
    "proj.weight",
    "proj.bias",
)


def require_little_endian():
    if sys.byteorder != "little":
        raise SystemExit("weight export requires a little-endian machine")


def fnv1a32(data: bytes) -> int:
    hash_value = FNV_OFFSET
    for byte in data:
        hash_value ^= byte
        hash_value = (hash_value * FNV_PRIME) & 0xFFFFFFFF
    return hash_value


def float_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def block_weight_name(layer: int, suffix: str) -> str:
    return f"block.{layer:02d}.{suffix}"


def weight_shape(config, suffix: str):
    hidden = config["hidden_size"]
    intermediate = config["intermediate_size"]
    if suffix in ("q.weight", "k.weight", "v.weight", "attn_proj.weight"):
        return (hidden, hidden)
    if suffix == "fc.weight":
        return (intermediate, hidden)
    if suffix == "fc.bias":
        return (intermediate,)
    if suffix == "proj.weight":
        return (hidden, intermediate)
    return (hidden,)


def iter_weight_specs(config):
    """Yield (name, shape) in the order the C++ loader expects."""
    if config["num_layers"] > 100:
        raise ValueError("layer names use two digits")
    if not config["tie_word_embeddings"]:
        raise ValueError("only tied embeddings are stored")
    hidden = config["hidden_size"]
    yield "wte", (config["vocab_size"], hidden)
    yield "wpe", (config["max_seq_len"], hidden)
    yield "ln_f.weight", (hidden,)
    yield "ln_f.bias", (hidden,)
    for layer in range(config["num_layers"]):
        for suffix in BLOCK_SUFFIXES:
            if suffix.endswith(".bias") and not config["use_bias"]:
                continue
            yield block_weight_name(layer, suffix), weight_shape(config, suffix)


def numel(shape) -> int:
    count = 1
    for dimension in shape:
        count *= dimension
    return count


def parameter_count(config) -> int:
    return sum(numel(shape) for _name, shape in iter_weight_specs(config))


def conv1d_to_linear_lists(matrix):
    """Transpose a Conv1D weight [in, out] into [out, in].

    matrix[in_index][out_index] moves to result[out_index][in_index].
    """
    if not matrix or not matrix[0]:
        raise ValueError("empty Conv1D weight")
    in_features = len(matrix)
    out_features = len(matrix[0])
    for row in matrix:
        if len(row) != out_features:
            raise ValueError("ragged Conv1D weight")
    return [[matrix[in_index][out_index] for in_index in range(in_features)]
            for out_index in range(out_features)]


def split_qkv_lists(weight, bias, hidden: int):
    """Split fused Conv1D QKV into separate [hidden, hidden] matrices.

    weight is [hidden, 3 * hidden] in Hugging Face order [Q | K | V].
    bias is [3 * hidden] in the same order. Neither is interleaved by head.
    """
    if len(weight) != hidden:
        raise ValueError("QKV weight row count is not hidden")
    if any(len(row) != hidden * 3 for row in weight):
        raise ValueError("QKV weight is not [hidden, 3 * hidden]")
    if len(bias) != hidden * 3:
        raise ValueError("QKV bias is not 3 * hidden")
    linear = conv1d_to_linear_lists(weight)
    spans = (
        (0, hidden),
        (hidden, 2 * hidden),
        (2 * hidden, 3 * hidden),
    )
    matrices = [linear[start:stop] for start, stop in spans]
    biases = [bias[start:stop] for start, stop in spans]
    return matrices[0], matrices[1], matrices[2], biases[0], biases[1], biases[2]


def pack_f32(values) -> bytes:
    require_little_endian()
    return b"".join(struct.pack("<f", float(value)) for value in values)


def sample_indices(shape):
    total = numel(shape)
    chosen = {0, total - 1}
    if total > 1:
        chosen.add(1)
    if len(shape) == 2 and shape[0] > 1 and shape[1] > 1:
        chosen.add(shape[1])  # element [1, 0]
        chosen.add(shape[1] + 1)  # element [1, 1]
    return sorted(index for index in chosen if 0 <= index < total)


def write_weight_directory(output_dir, config, tensors, source_model, source_revision):
    """Write manifest.txt, weights.bin, and samples.txt.

    tensors is a list of (name, shape, flat float values) in spec order.
    """
    require_little_endian()
    from pathlib import Path

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    expected = list(iter_weight_specs(config))
    if len(tensors) != len(expected):
        raise ValueError("tensor list does not match the specification")

    payload = bytearray()
    records = []
    sample_lines = ["format gpt2-samples", "format_version 1"]
    for (got_name, shape, values), (name, expected_shape) in zip(tensors, expected):
        if got_name != name or tuple(shape) != tuple(expected_shape):
            raise ValueError(f"unexpected tensor {got_name}, expected {name}")
        if isinstance(values, (bytes, bytearray)):
            raw = bytes(values)
            if len(raw) != numel(shape) * 4:
                raise ValueError(f"{name} has the wrong number of bytes")

            def value_at(index, raw=raw):
                return struct.unpack_from("<f", raw, index * 4)[0]
        else:
            if len(values) != numel(shape):
                raise ValueError(f"{name} has the wrong number of values")
            raw = pack_f32(values)

            def value_at(index, values=values):
                return values[index]
        checksum = fnv1a32(raw)
        records.append((name, len(payload), len(raw), shape, checksum))
        for index in sample_indices(shape):
            sample_lines.append(f"sample {name} {index} {float_bits(value_at(index)):08x}")
        payload.extend(raw)
    sample_lines.append("end")

    eps_bits = float_bits(config["layer_norm_eps"])
    lines = [
        "format gpt2-weights",
        "format_version 1",
        "endian little",
        "dtype fp32",
        f"source_model {source_model}",
        f"source_revision {source_revision}",
        f"parameter_count {parameter_count(config)}",
        f"vocab_size {config['vocab_size']}",
        f"max_seq_len {config['max_seq_len']}",
        f"hidden_size {config['hidden_size']}",
        f"num_layers {config['num_layers']}",
        f"num_heads {config['num_heads']}",
        f"head_dim {config['head_dim']}",
        f"intermediate_size {config['intermediate_size']}",
        f"layer_norm_eps_bits {eps_bits:08x}",
        f"gelu {config['gelu']}",
        f"use_bias {1 if config['use_bias'] else 0}",
        f"tie_word_embeddings {1 if config['tie_word_embeddings'] else 0}",
        "data_file weights.bin",
        f"data_nbytes {len(payload)}",
        f"tensor_count {len(records)}",
    ]
    for name, offset, nbytes, shape, checksum in records:
        dims = " ".join(str(dimension) for dimension in shape)
        lines.append(
            f"tensor {name} fp32 {offset} {nbytes} {len(shape)} {dims} {checksum:08x}"
        )
    lines.append("end")
    (output / "manifest.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (output / "weights.bin").write_bytes(payload)
    (output / "samples.txt").write_text("\n".join(sample_lines) + "\n", encoding="utf-8")
    return {
        "parameter_count": parameter_count(config),
        "tensor_count": len(records),
        "weight_bytes": len(payload),
    }


def tiny_config():
    return {
        "vocab_size": 6,
        "max_seq_len": 4,
        "hidden_size": 4,
        "num_layers": 2,
        "num_heads": 2,
        "head_dim": 2,
        "intermediate_size": 8,
        "layer_norm_eps": 1e-5,
        "gelu": "tanh_approx",
        "use_bias": True,
        "tie_word_embeddings": True,
    }


def tiny_tensors(config=None):
    config = tiny_config() if config is None else config
    tensors = []
    for name, shape in iter_weight_specs(config):
        count = numel(shape)
        values = [float(index + 1) for index in range(count)]
        tensors.append((name, shape, values))
    return tensors


def gpt2_small_config():
    return {
        "vocab_size": 50257,
        "max_seq_len": 1024,
        "hidden_size": 768,
        "num_layers": 12,
        "num_heads": 12,
        "head_dim": 64,
        "intermediate_size": 3072,
        "layer_norm_eps": 1e-5,
        "gelu": "tanh_approx",
        "use_bias": True,
        "tie_word_embeddings": True,
    }
