#!/usr/bin/env python3
"""Independent GPT-2 forward references.

The synthetic fixture is produced with torch.nn.functional.linear, layer_norm,
matmul, and softmax. It is not a transcription of the C++ index arithmetic.
A second path loads the same weights into Hugging Face GPT2LMHeadModel and
refuses to write the fixture if the two logit tensors disagree.

The optional pretrained path reads weights/gpt2, which Phase 1 already
exported, and writes a binary logit file. That file is not committed.
"""

import argparse
import struct
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]


def f32(value):
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def hex_floats(tensor):
    flat = tensor.detach().to(dtype=torch.float32).contiguous().view(-1).cpu()
    return " ".join(f"{struct.unpack('<I', struct.pack('<f', float(v)))[0]:08x}" for v in flat)


def fill(shape, salt):
    count = 1
    for dim in shape:
        count *= dim
    values = []
    state = salt & 0xFFFFFFFF
    for index in range(count):
        state = (state * 1664525 + 1013904223 + index) & 0xFFFFFFFF
        values.append(f32(state / 4294967296.0 - 0.5))
    return torch.tensor(values, dtype=torch.float32).view(*shape)


def gelu_new(x):
    # Hugging Face NewGELUActivation / OpenAI gelu_new. torch ops, not the C++ kernel.
    inner = 0.7978845608028654 * (x + 0.044715 * x * x * x)
    return 0.5 * x * (1.0 + torch.tanh(inner))


def split_heads(x, heads):
    batch, seq, hidden = x.shape
    dim = hidden // heads
    return x.view(batch, seq, heads, dim).transpose(1, 2).contiguous()


def merge_heads(x):
    batch, heads, seq, dim = x.shape
    return x.transpose(1, 2).contiguous().view(batch, seq, heads * dim)


def attention(x, weights, heads, eps):
    norm = F.layer_norm(x, (x.shape[-1],), weights["ln_1.weight"], weights["ln_1.bias"], eps)
    q = F.linear(norm, weights["q.weight"], weights["q.bias"])
    k = F.linear(norm, weights["k.weight"], weights["k.bias"])
    v = F.linear(norm, weights["v.weight"], weights["v.bias"])
    qh = split_heads(q, heads)
    kh = split_heads(k, heads)
    vh = split_heads(v, heads)
    scale = (q.shape[-1] // heads) ** -0.5
    scores = torch.matmul(qh, kh.transpose(-1, -2)) * scale
    seq = x.shape[1]
    future = torch.triu(torch.ones(seq, seq, dtype=torch.bool), diagonal=1)
    probs = torch.softmax(scores.masked_fill(future, float("-inf")), dim=-1)
    context = merge_heads(torch.matmul(probs, vh))
    out = F.linear(context, weights["attn_proj.weight"], weights["attn_proj.bias"])
    return out, probs


def feed_forward(x, weights, eps):
    norm = F.layer_norm(x, (x.shape[-1],), weights["ln_2.weight"], weights["ln_2.bias"], eps)
    hidden = gelu_new(F.linear(norm, weights["fc.weight"], weights["fc.bias"]))
    return F.linear(hidden, weights["proj.weight"], weights["proj.bias"])


def block(x, weights, heads, eps):
    attn, probs = attention(x, weights, heads, eps)
    x = x + attn
    y = x + feed_forward(x, weights, eps)
    return y, attn, probs


def assign_hf(model, weights, layer_count):
    with torch.no_grad():
        model.transformer.wte.weight.copy_(weights["wte"])
        model.transformer.wpe.weight.copy_(weights["wpe"])
        model.transformer.ln_f.weight.copy_(weights["ln_f.weight"])
        model.transformer.ln_f.bias.copy_(weights["ln_f.bias"])
        model.lm_head.weight = model.transformer.wte.weight
        for layer in range(layer_count):
            prefix = f"block.{layer:02d}."
            block_weights = {name[len(prefix) :]: value for name, value in weights.items() if name.startswith(prefix)}
            hf_block = model.transformer.h[layer]
            qkv_w = torch.cat(
                [block_weights["q.weight"], block_weights["k.weight"], block_weights["v.weight"]], dim=0
            ).t()
            qkv_b = torch.cat(
                [block_weights["q.bias"], block_weights["k.bias"], block_weights["v.bias"]], dim=0
            )
            hf_block.attn.c_attn.weight.copy_(qkv_w)
            hf_block.attn.c_attn.bias.copy_(qkv_b)
            hf_block.attn.c_proj.weight.copy_(block_weights["attn_proj.weight"].t())
            hf_block.attn.c_proj.bias.copy_(block_weights["attn_proj.bias"])
            hf_block.mlp.c_fc.weight.copy_(block_weights["fc.weight"].t())
            hf_block.mlp.c_fc.bias.copy_(block_weights["fc.bias"])
            hf_block.mlp.c_proj.weight.copy_(block_weights["proj.weight"].t())
            hf_block.mlp.c_proj.bias.copy_(block_weights["proj.bias"])
            hf_block.ln_1.weight.copy_(block_weights["ln_1.weight"])
            hf_block.ln_1.bias.copy_(block_weights["ln_1.bias"])
            hf_block.ln_2.weight.copy_(block_weights["ln_2.weight"])
            hf_block.ln_2.bias.copy_(block_weights["ln_2.bias"])


def manual_model(tokens, positions, weights, heads, layers, eps):
    batch, seq = tokens.shape
    hidden = F.embedding(tokens, weights["wte"]) + F.embedding(positions, weights["wpe"])
    embedding = hidden
    outputs = []
    for layer in range(layers):
        prefix = f"block.{layer:02d}."
        layer_weights = {name[len(prefix) :]: value for name, value in weights.items() if name.startswith(prefix)}
        hidden, _, _ = block(hidden, layer_weights, heads, eps)
        outputs.append(hidden)
    final = F.layer_norm(hidden, (hidden.shape[-1],), weights["ln_f.weight"], weights["ln_f.bias"], eps)
    logits = F.linear(final, weights["wte"], None)
    return embedding, outputs, final, logits


def write_array(handle, kind, name, tensor):
    handle.write(f"{kind} {name} {hex_floats(tensor)}\n")


def synthetic(path):
    from transformers import GPT2Config, GPT2LMHeadModel

    vocab = 7
    positions = 6
    hidden = 8
    layers = 2
    heads = 2
    intermediate = 16
    eps = f32(struct.unpack("<f", bytes.fromhex("3727c5ac"))[0])
    spec = {
        "wte": (vocab, hidden),
        "wpe": (positions, hidden),
        "ln_f.weight": (hidden,),
        "ln_f.bias": (hidden,),
    }
    for layer in range(layers):
        prefix = f"block.{layer:02d}."
        spec[prefix + "ln_1.weight"] = (hidden,)
        spec[prefix + "ln_1.bias"] = (hidden,)
        spec[prefix + "q.weight"] = (hidden, hidden)
        spec[prefix + "q.bias"] = (hidden,)
        spec[prefix + "k.weight"] = (hidden, hidden)
        spec[prefix + "k.bias"] = (hidden,)
        spec[prefix + "v.weight"] = (hidden, hidden)
        spec[prefix + "v.bias"] = (hidden,)
        spec[prefix + "attn_proj.weight"] = (hidden, hidden)
        spec[prefix + "attn_proj.bias"] = (hidden,)
        spec[prefix + "ln_2.weight"] = (hidden,)
        spec[prefix + "ln_2.bias"] = (hidden,)
        spec[prefix + "fc.weight"] = (intermediate, hidden)
        spec[prefix + "fc.bias"] = (intermediate,)
        spec[prefix + "proj.weight"] = (hidden, intermediate)
        spec[prefix + "proj.bias"] = (hidden,)
    weights = {}
    for index, (name, shape) in enumerate(spec.items()):
        weights[name] = fill(shape, 1000 + index * 97)

    config = GPT2Config(
        vocab_size=vocab,
        n_positions=positions,
        n_embd=hidden,
        n_layer=layers,
        n_head=heads,
        n_inner=intermediate,
        activation_function="gelu_new",
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
        layer_norm_epsilon=eps,
        bos_token_id=0,
        eos_token_id=0,
        attn_implementation="eager",
    )
    hf = GPT2LMHeadModel(config)
    hf.eval()
    assign_hf(hf, weights, layers)

    activation = fill((2, 3, hidden), 42)
    layer0 = {name[len("block.00.") :]: value for name, value in weights.items() if name.startswith("block.00.")}
    attn_out, probs = attention(activation, layer0, heads, eps)
    ff_out = feed_forward(activation, layer0, eps)
    block_out, _, _ = block(activation, layer0, heads, eps)
    layout = torch.arange(2 * 3 * hidden, dtype=torch.float32).view(2, 3, hidden)
    layout_heads = split_heads(layout, heads)

    cases = [
        ("components", torch.tensor([[1, 0, 2], [3, 3, 1]], dtype=torch.long),
         torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)),
        ("seq1", torch.tensor([[4]], dtype=torch.long), torch.tensor([[0]], dtype=torch.long)),
        ("offset", torch.tensor([[2, 5]], dtype=torch.long), torch.tensor([[1, 2]], dtype=torch.long)),
    ]
    checked = []
    for name, tokens, positions in cases:
        embedding, outputs, final, logits = manual_model(tokens, positions, weights, heads, layers, eps)
        with torch.no_grad():
            hf_logits = hf(input_ids=tokens, position_ids=positions, use_cache=False).logits
        delta = (logits - hf_logits).abs().max().item()
        if delta > 1e-5:
            raise SystemExit(f"{name}: manual logits disagree with Hugging Face by {delta}")
        checked.append((name, tokens, positions, embedding, outputs, final, logits, delta))
        print(f"synthetic {name} hf_max_abs {delta:.3e} logits {tuple(logits.shape)}")

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write("format gpt2-forward-ref\n")
        handle.write("format_version 1\n")
        handle.write(f"torch {torch.__version__}\n")
        handle.write("int vocab 7\n")
        handle.write("int max_seq 6\n")
        handle.write("int hidden 8\n")
        handle.write("int layers 2\n")
        handle.write("int heads 2\n")
        handle.write("int head_dim 4\n")
        handle.write("int intermediate 16\n")
        handle.write("float eps 3727c5ac\n")
        for name, value in weights.items():
            write_array(handle, "weight", name, value)
        write_array(handle, "float", "layout_in", layout)
        write_array(handle, "float", "layout_heads", layout_heads)
        write_array(handle, "float", "component_in", activation)
        write_array(handle, "float", "attn_out", attn_out)
        write_array(handle, "float", "attn_probs", probs)
        write_array(handle, "float", "ff_out", ff_out)
        write_array(handle, "float", "block_out", block_out)
        for name, tokens, positions, embedding, outputs, final, logits, _delta in checked:
            handle.write(f"case {name}\n")
            handle.write("int token " + " ".join(str(int(v)) for v in tokens.view(-1)) + "\n")
            handle.write("int position " + " ".join(str(int(v)) for v in positions.view(-1)) + "\n")
            handle.write(f"int batch {tokens.shape[0]}\n")
            handle.write(f"int seq {tokens.shape[1]}\n")
            write_array(handle, "float", "embedding", embedding)
            for index, output in enumerate(outputs):
                write_array(handle, "float", f"block{index}", output)
            write_array(handle, "float", "final", final)
            write_array(handle, "float", "logits", logits)
            handle.write("end\n")
        handle.write("end\n")
    print(f"wrote {path}")


def load_exported(directory):
    directory = Path(directory)
    manifest = {"tensors": []}
    int_fields = {
        "vocab_size",
        "max_seq_len",
        "hidden_size",
        "num_layers",
        "num_heads",
        "head_dim",
        "intermediate_size",
    }
    for line in (directory / "manifest.txt").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts or parts[0].startswith("#"):
            continue
        if parts[0] == "end":
            break
        if parts[0] == "tensor":
            rank = int(parts[5])
            manifest["tensors"].append(
                {
                    "name": parts[1],
                    "offset": int(parts[3]),
                    "nbytes": int(parts[4]),
                    "shape": [int(part) for part in parts[6 : 6 + rank]],
                }
            )
        elif parts[0] == "layer_norm_eps_bits":
            manifest["layer_norm_eps"] = struct.unpack("<f", bytes.fromhex(parts[1]))[0]
        elif parts[0] in int_fields:
            manifest[parts[0]] = int(parts[1])
        elif parts[0] in ("source_revision", "data_file"):
            manifest[parts[0]] = parts[1]
    payload = (directory / manifest["data_file"]).read_bytes()
    blobs = {}
    for tensor in manifest["tensors"]:
        raw = payload[tensor["offset"] : tensor["offset"] + tensor["nbytes"]]
        values = torch.frombuffer(bytearray(raw), dtype=torch.float32).clone()
        blobs[tensor["name"]] = values.view(*tensor["shape"])
    return manifest, blobs


def pretrained(weights_dir, output):
    from transformers import GPT2Config, GPT2LMHeadModel

    manifest, weights = load_exported(weights_dir)
    config = GPT2Config(
        vocab_size=manifest["vocab_size"],
        n_positions=manifest["max_seq_len"],
        n_embd=manifest["hidden_size"],
        n_layer=manifest["num_layers"],
        n_head=manifest["num_heads"],
        n_inner=manifest["intermediate_size"],
        activation_function="gelu_new",
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
        layer_norm_epsilon=manifest["layer_norm_eps"],
        attn_implementation="eager",
    )
    model = GPT2LMHeadModel(config)
    model.eval()
    assign_hf(model, weights, manifest["num_layers"])
    cases = [
        [[15496]],
        [[15496, 995]],
        [[464, 3180], [15496, 995]],
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as handle:
        handle.write(b"GPT2FWD1")
        handle.write(struct.pack("<iii", 1, len(cases), manifest["vocab_size"]))
        handle.write(manifest["source_revision"].encode("ascii").ljust(40, b"\0")[:40])
        for tokens in cases:
            batch = len(tokens)
            seq = len(tokens[0])
            flat = [item for row in tokens for item in row]
            ids = torch.tensor(tokens, dtype=torch.long)
            positions = torch.arange(seq).view(1, seq).expand(batch, seq)
            with torch.no_grad():
                logits = model(input_ids=ids, position_ids=positions, use_cache=False).logits
            handle.write(struct.pack("<ii", batch, seq))
            handle.write(struct.pack(f"<{batch * seq}i", *flat))
            handle.write(logits.contiguous().numpy().tobytes())
            print(f"pretrained batch {batch} seq {seq} finite {torch.isfinite(logits).all().item()}")
    print(f"wrote {output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", type=Path, default=ROOT / "tests/fixtures/forward/synthetic.txt")
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--pretrained-out", type=Path, default=ROOT / "tests/fixtures/forward/pretrained.bin")
    args = parser.parse_args()
    torch.manual_seed(0)
    synthetic(args.synthetic)
    if args.weights is not None:
        pretrained(args.weights, args.pretrained_out)


if __name__ == "__main__":
    main()
