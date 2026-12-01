#!/usr/bin/env python3
"""Write small PyTorch reference values for the Phase 2 host tests.

The numeric cases are independent of the C++ kernels. Embedding, layer norm,
softmax, causal softmax, GELU, argmax, and a rectangular linear layer are
computed here with PyTorch or with an explicit loop, then stored as FP32 bits.
"""

import struct
import sys
from pathlib import Path

import torch
import torch.nn.functional as F


def det_float(index):
    value = ((index + 1) * 0x9E3779B1) & 0xFFFFFFFF
    value ^= value >> 16
    value = (value * 0x7FEB352D) & 0xFFFFFFFF
    value ^= value >> 15
    return (value / 4294967296.0) * 4.0 - 2.0


def bits(value):
    raw = struct.pack("<f", float(torch.tensor(value, dtype=torch.float32)))
    return struct.unpack("<I", raw)[0]


def fmt(values):
    return " ".join(f"{bits(value):08x}" for value in values)


def tensor_from(values):
    return torch.tensor(values, dtype=torch.float32)


def main():
    output = Path(sys.argv[1] if len(sys.argv) > 1 else "tests/fixtures/ops/reference.txt")
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = ["format gpt2-ops-ref", "format_version 1"]

    tokens = [1, 0, 1]
    positions = [0, 2, 1]
    hidden = 2
    wte = [0.5, -1.0, 2.0, 4.0, -3.0, 0.25]
    wpe = [0.25, 0.5, 1.0, -2.0, 0.0, 3.0]
    # Explicit lookup, not F.embedding, so a bad table layout fails this file too.
    expected = []
    for token, position in zip(tokens, positions):
        for h in range(hidden):
            expected.append(wte[token * hidden + h] + wpe[position * hidden + h])
    torch_embed = F.embedding(tensor_from(tokens).long(), tensor_from(wte).view(3, 2))
    torch_pos = F.embedding(tensor_from(positions).long(), tensor_from(wpe).view(3, 2))
    if not torch.equal(torch_embed + torch_pos, tensor_from(expected).view(3, 2)):
        raise SystemExit("embedding reference does not match the explicit lookup")
    lines += [
        "case embedding",
        "kind embedding",
        "int batch 1",
        "int seq 3",
        "int hidden 2",
        "int vocab 3",
        "int positions 3",
        "int token " + " ".join(str(v) for v in tokens),
        "int position " + " ".join(str(v) for v in positions),
        "float wte " + fmt(wte),
        "float wpe " + fmt(wpe),
        "float out " + fmt(expected),
        "end",
    ]

    rows, width = 2, 4
    values = [det_float(i) for i in range(rows * width)]
    gamma = [0.5, 1.0, 1.5, 2.0]
    beta = [-1.0, 0.0, 0.5, 2.0]
    norm = F.layer_norm(tensor_from(values).view(rows, width), (width,), tensor_from(gamma),
                        tensor_from(beta), 1e-5)
    lines += [
        "case layernorm",
        "kind layernorm",
        "int rows 2",
        "int hidden 4",
        "float eps " + fmt([1e-5]),
        "float input " + fmt(values),
        "float gamma " + fmt(gamma),
        "float beta " + fmt(beta),
        "float out " + fmt(norm.reshape(-1).tolist()),
        "end",
    ]

    wide = [det_float(1000 + i) for i in range(768)]
    gamma_w = [det_float(2000 + i) for i in range(768)]
    beta_w = [det_float(3000 + i) for i in range(768)]
    norm_w = F.layer_norm(tensor_from(wide), (768,), tensor_from(gamma_w), tensor_from(beta_w), 1e-5)
    sample_index = [0, 1, 17, 255, 256, 767]
    lines += [
        "case layernorm768",
        "kind layernorm",
        "int rows 1",
        "int hidden 768",
        "float eps " + fmt([1e-5]),
        "float input " + fmt(wide),
        "float gamma " + fmt(gamma_w),
        "float beta " + fmt(beta_w),
        "float out " + fmt(norm_w.tolist()),
        "int sample " + " ".join(str(i) for i in sample_index),
        "end",
    ]

    for width in (1, 4, 31, 32, 33):
        logits = [det_float(4000 + width * 100 + i) for i in range(width)]
        probs = torch.softmax(tensor_from(logits), dim=0)
        lines += [
            f"case softmax_{width}",
            "kind softmax",
            "int rows 1",
            f"int width {width}",
            "float input " + fmt(logits),
            "float out " + fmt(probs.tolist()),
            "end",
        ]

    scores = [det_float(5000 + i) for i in range(2 * 1 * 4 * 4)]
    scale = 0.5
    raw = tensor_from(scores).view(2, 1, 4, 4) * scale
    query = torch.arange(4).view(1, 1, 4, 1)
    key = torch.arange(4).view(1, 1, 1, 4)
    masked = raw.masked_fill(key > query, float("-inf"))
    causal = torch.softmax(masked, dim=-1)
    # Fully masked rows are defined as zeros in our kernel. This square mask
    # always keeps the diagonal, so every row has a finite logit.
    if not torch.isfinite(causal).all():
        raise SystemExit("square causal reference produced a non-finite row")
    lines += [
        "case causal_square",
        "kind causal",
        "int batch 2",
        "int heads 1",
        "int query 4",
        "int key 4",
        "int query_offset 0",
        "int key_offset 0",
        "float scale " + fmt([0.5]),
        "float input " + fmt(scores),
        "float out " + fmt(causal.reshape(-1).tolist()),
        "end",
    ]

    decode_scores = [det_float(6000 + i) for i in range(5)]
    decode = tensor_from(decode_scores).view(1, 1, 1, 5) * scale
    decode_probs = torch.softmax(decode, dim=-1)
    lines += [
        "case causal_decode",
        "kind causal",
        "int batch 1",
        "int heads 1",
        "int query 1",
        "int key 5",
        "int query_offset 4",
        "int key_offset 0",
        "float scale " + fmt([0.5]),
        "float input " + fmt(decode_scores),
        "float out " + fmt(decode_probs.reshape(-1).tolist()),
        "end",
    ]

    gelu_in = [0.0, -0.0, 1.0, -1.0, 0.0001, -4.0, 3.5] + [det_float(7000 + i) for i in range(9)]
    gelu_out = F.gelu(tensor_from(gelu_in), approximate="tanh")
    lines += [
        "case gelu",
        "kind gelu",
        "float input " + fmt(gelu_in),
        "float out " + fmt(gelu_out.tolist()),
        "end",
    ]

    logits = [1.0, 3.0, 3.0, -2.0, 0.5, 4.0, 4.0]
    choice = int(torch.argmax(tensor_from(logits)).item())
    if choice != 5:
        raise SystemExit("argmax tie broke toward a higher index")
    lines += [
        "case argmax",
        "kind argmax",
        "int batch 1",
        "int vocab 7",
        "float input " + fmt(logits),
        "int token 5",
        "end",
    ]

    x = [[1.0, 2.0, 3.0], [4.0, 0.0, -1.0]]
    weight = [[1.0, 0.0, 1.0], [0.0, 1.0, -1.0], [2.0, 2.0, 2.0], [0.5, 0.0, 0.0]]
    # Y = X @ W^T, explicit so a square or symmetric shortcut cannot hide a transpose.
    manual = []
    for row in x:
        for wrow in weight:
            manual.append(sum(a * b for a, b in zip(row, wrow)))
    torch_y = tensor_from(x) @ tensor_from(weight).t()
    if not torch.allclose(torch_y.reshape(-1), tensor_from(manual)):
        raise SystemExit("linear reference does not match the explicit product")
    lines += [
        "case linear",
        "kind linear",
        "int tokens 2",
        "int in 3",
        "int out 4",
        "float alpha " + fmt([1.0]),
        "float beta " + fmt([0.0]),
        "float x " + fmt([v for row in x for v in row]),
        "float weight " + fmt([v for row in weight for v in row]),
        "float y " + fmt(manual),
        "end",
    ]
    lines.append("endfile")
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {output}")
    print(f"torch {torch.__version__}")


if __name__ == "__main__":
    main()
