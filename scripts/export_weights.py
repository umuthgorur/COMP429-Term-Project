#!/usr/bin/env python3
"""Export official GPT-2 Small weights to the Phase 1 binary format.

PyTorch and Hugging Face are used only to read the checkpoint. The inference
engine does not link either library.

This script does not download anything until you run it. Example:

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r scripts/requirements.txt
    python scripts/export_weights.py --output weights/gpt2
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import weight_format


OFFICIAL_CONFIG = weight_format.gpt2_small_config()


def parse_args():
    parser = argparse.ArgumentParser(description="Export GPT-2 Small FP32 weights")
    parser.add_argument("--model", default="openai-community/gpt2",
                        help="Hugging Face model id. The config must be GPT-2 Small.")
    parser.add_argument("--revision", default=None,
                        help="Optional model revision, commit, or tag.")
    parser.add_argument("--output", required=True, help="Directory to write.")
    parser.add_argument("--cache-dir", default=None, help="Optional Hugging Face cache.")
    return parser.parse_args()


def load_checkpoint(model_id, revision, cache_dir):
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "PyTorch and transformers are not installed. Create a virtual "
            "environment and install scripts/requirements.txt. " + str(exc)
        ) from exc

    weight_format.require_little_endian()
    common = {
        "revision": revision,
        "cache_dir": cache_dir,
        "trust_remote_code": False,
    }

    def from_pretrained(local_only):
        model_args = dict(common)
        model_args["use_safetensors"] = True
        model_args["low_cpu_mem_usage"] = True
        model_args["local_files_only"] = local_only
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_id, dtype=torch.float32, **model_args
            )
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                model_id, torch_dtype=torch.float32, **model_args
            )
        tokenizer = AutoTokenizer.from_pretrained(
            model_id, use_fast=True, local_files_only=local_only, **common
        )
        return model, tokenizer

    try:
        model, tokenizer = from_pretrained(True)
        print("loaded checkpoint from the local Hugging Face cache", file=sys.stderr)
    except (OSError, ValueError):
        model, tokenizer = from_pretrained(False)
    model.to("cpu")
    model.eval()
    return torch, model, tokenizer


def resolved_revision(model, model_id, revision):
    commit = getattr(model.config, "_commit_hash", None)
    if commit:
        return commit
    try:
        from huggingface_hub import model_info
        return model_info(model_id, revision=revision).sha
    except Exception as exc:
        print(f"warning: could not resolve the model revision ({exc})", file=sys.stderr)
        return "unknown"


def reject_incompatible_config(config):
    inner = config.n_inner if config.n_inner is not None else 4 * config.n_embd
    actual = {
        "vocab_size": config.vocab_size,
        "max_seq_len": config.n_positions,
        "hidden_size": config.n_embd,
        "num_layers": config.n_layer,
        "num_heads": config.n_head,
        "intermediate_size": inner,
        "activation": config.activation_function,
        "eps": float(config.layer_norm_epsilon),
        "tie": bool(config.tie_word_embeddings),
    }
    problems = []
    for key in ("vocab_size", "max_seq_len", "hidden_size", "num_layers", "num_heads",
                "intermediate_size"):
        if actual[key] != OFFICIAL_CONFIG[key]:
            problems.append(f"{key}: checkpoint has {actual[key]}, expected {OFFICIAL_CONFIG[key]}")
    if config.n_embd != config.n_head * OFFICIAL_CONFIG["head_dim"]:
        problems.append("head dimension is not 64")
    if actual["activation"] != "gelu_new":
        problems.append(f"activation {actual['activation']} is not gelu_new")
    if abs(actual["eps"] - 1e-5) > 1e-12:
        problems.append(f"layer norm epsilon {actual['eps']} is not 1e-5")
    if not actual["tie"]:
        problems.append("word embeddings are not tied")
    if problems:
        raise SystemExit("incompatible checkpoint:\n  " + "\n  ".join(problems))


def as_fp32(torch, tensor):
    return tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()


def validate_tied_lm_head(torch, input_weight, output_weight):
    """Accept one shared LM head, or two allocations with identical values.

    Current Transformers keeps GPT-2's output embedding tied to wte, then
    named_parameters() yields that Parameter only once. A pointer check against
    the missing name is the wrong test. Different values are still an error:
    the file stores the matrix once and must not drop a distinct head.
    """
    if output_weight is None:
        raise SystemExit("the model has no output embedding weight")
    input_shape = tuple(input_weight.shape)
    output_shape = tuple(output_weight.shape)
    if len(input_shape) != 2 or len(output_shape) != 2 or input_shape != output_shape:
        raise SystemExit(
            "tied embedding shape mismatch: "
            f"input {input_shape}, output {output_shape}"
        )
    if input_weight.data_ptr() == output_weight.data_ptr():
        return
    if torch.equal(input_weight.detach(), output_weight.detach()):
        return
    raise SystemExit(
        "lm_head.weight values differ from the token embedding; "
        "refusing to store only one of them"
    )


def spot_check_transpose(torch, original, converted, label):
    in_features, out_features = original.shape
    pairs = [(0, min(1, out_features - 1))]
    if in_features > 1 and out_features > 1:
        pairs.extend([(1, 0), (1, out_features - 1)])
    for in_index, out_index in pairs:
        expected = original[in_index, out_index].item()
        got = converted[out_index, in_index].item()
        if got != expected:
            raise SystemExit(
                f"{label} transpose check failed at in={in_index} out={out_index}"
            )
    if not torch.equal(converted, original.transpose(0, 1).contiguous()):
        raise SystemExit(f"{label} is not the Conv1D transpose")


def spot_check_qkv(original, bias, parts, label):
    hidden = original.shape[0]
    query, key, value, query_bias, key_bias, value_bias = parts
    row, col = (0, 1) if hidden > 1 else (0, 0)
    checks = (
        (query[row, col].item(), original[col, row].item(), "Q"),
        (key[row, col].item(), original[col, hidden + row].item(), "K"),
        (value[row, col].item(), original[col, 2 * hidden + row].item(), "V"),
        (query_bias[row].item(), bias[row].item(), "Q bias"),
        (key_bias[row].item(), bias[hidden + row].item(), "K bias"),
        (value_bias[row].item(), bias[2 * hidden + row].item(), "V bias"),
    )
    for got, expected, part in checks:
        if got != expected:
            raise SystemExit(f"{label} {part} ordering check failed")


def convert_checkpoint(torch, model):
    reject_incompatible_config(model.config)
    named = dict(model.named_parameters())
    input_embedding = model.get_input_embeddings()
    output_embedding = model.get_output_embeddings()
    if input_embedding is None or output_embedding is None:
        raise SystemExit("the model is missing an input or output embedding")
    validate_tied_lm_head(torch, input_embedding.weight, output_embedding.weight)

    consumed = set()

    def take(name):
        if name not in named:
            raise SystemExit(f"checkpoint is missing {name}")
        consumed.add(name)
        return as_fp32(torch, named[name])

    def linear_from_conv1d(name):
        original = take(name)
        if original.ndim != 2:
            raise SystemExit(f"{name} is not a matrix")
        converted = original.transpose(0, 1).contiguous()
        spot_check_transpose(torch, original, converted, name)
        return converted

    def vector(name):
        value = take(name)
        if value.ndim != 1:
            raise SystemExit(f"{name} is not a vector")
        return value

    tensors = []

    def add(name, tensor):
        raw = tensor.detach().cpu().contiguous().numpy().tobytes()
        tensors.append((name, tuple(tensor.shape), raw))

    add("wte", take("transformer.wte.weight"))
    add("wpe", take("transformer.wpe.weight"))
    add("ln_f.weight", vector("transformer.ln_f.weight"))
    add("ln_f.bias", vector("transformer.ln_f.bias"))

    for layer in range(model.config.n_layer):
        prefix = f"transformer.h.{layer}"
        add(weight_format.block_weight_name(layer, "ln_1.weight"), vector(f"{prefix}.ln_1.weight"))
        add(weight_format.block_weight_name(layer, "ln_1.bias"), vector(f"{prefix}.ln_1.bias"))

        fused = take(f"{prefix}.attn.c_attn.weight")
        fused_bias = take(f"{prefix}.attn.c_attn.bias")
        hidden = fused.shape[0]
        if fused.shape != (hidden, hidden * 3) or fused_bias.shape != (hidden * 3,):
            raise SystemExit(f"{prefix}.attn.c_attn has an unexpected shape {tuple(fused.shape)}")
        converted = fused.transpose(0, 1).contiguous()
        query, key, value = converted.split(hidden, dim=0)
        query_bias, key_bias, value_bias = fused_bias.split(hidden, dim=0)
        parts = tuple(part.contiguous() for part in (query, key, value, query_bias, key_bias, value_bias))
        spot_check_qkv(fused, fused_bias, parts, prefix)
        for suffix, part in (
            ("q.weight", parts[0]),
            ("q.bias", parts[3]),
            ("k.weight", parts[1]),
            ("k.bias", parts[4]),
            ("v.weight", parts[2]),
            ("v.bias", parts[5]),
        ):
            add(weight_format.block_weight_name(layer, suffix), part)

        add(weight_format.block_weight_name(layer, "attn_proj.weight"),
            linear_from_conv1d(f"{prefix}.attn.c_proj.weight"))
        add(weight_format.block_weight_name(layer, "attn_proj.bias"),
            vector(f"{prefix}.attn.c_proj.bias"))
        add(weight_format.block_weight_name(layer, "ln_2.weight"), vector(f"{prefix}.ln_2.weight"))
        add(weight_format.block_weight_name(layer, "ln_2.bias"), vector(f"{prefix}.ln_2.bias"))
        add(weight_format.block_weight_name(layer, "fc.weight"),
            linear_from_conv1d(f"{prefix}.mlp.c_fc.weight"))
        add(weight_format.block_weight_name(layer, "fc.bias"), vector(f"{prefix}.mlp.c_fc.bias"))
        add(weight_format.block_weight_name(layer, "proj.weight"),
            linear_from_conv1d(f"{prefix}.mlp.c_proj.weight"))
        add(weight_format.block_weight_name(layer, "proj.bias"),
            vector(f"{prefix}.mlp.c_proj.bias"))

    # The LM head is wte. Consume every parameter that is that allocation, and
    # the conventional name when Transformers keeps a second equal tensor.
    for name, value in named.items():
        if value.data_ptr() == output_embedding.weight.data_ptr():
            consumed.add(name)
    consumed.add("lm_head.weight")
    missing = sorted(set(named) - consumed)
    if missing:
        raise SystemExit("unexpected checkpoint parameters: " + ", ".join(missing))

    count = weight_format.parameter_count(OFFICIAL_CONFIG)
    exported = sum(len(raw) // 4 for _name, _shape, raw in tensors)
    if exported != count or count != 124439808:
        raise SystemExit(f"unique parameter count is {exported}, expected 124439808")
    return tensors


def write_environment(output, torch):
    import transformers
    versions = [f"torch={torch.__version__}", f"transformers={transformers.__version__}"]
    try:
        import safetensors
        versions.append(f"safetensors={safetensors.__version__}")
    except ImportError:
        versions.append("safetensors=not-imported")
    try:
        import huggingface_hub
        versions.append(f"huggingface_hub={huggingface_hub.__version__}")
    except ImportError:
        versions.append("huggingface_hub=not-imported")
    try:
        import tokenizers
        versions.append(f"tokenizers={tokenizers.__version__}")
    except ImportError:
        versions.append("tokenizers=not-imported")
    try:
        import numpy
        versions.append(f"numpy={numpy.__version__}")
    except ImportError:
        versions.append("numpy=not-imported")
    (Path(output) / "environment.txt").write_text("\n".join(versions) + "\n", encoding="utf-8")


def main():
    args = parse_args()
    torch, model, tokenizer = load_checkpoint(args.model, args.revision, args.cache_dir)
    revision = resolved_revision(model, args.model, args.revision)
    with torch.no_grad():
        tensors = convert_checkpoint(torch, model)
    summary = weight_format.write_weight_directory(
        args.output, OFFICIAL_CONFIG, tensors, args.model, revision
    )
    tokenizer.save_pretrained(args.output)
    model.config.to_json_file(str(Path(args.output) / "hf_config.json"))
    write_environment(args.output, torch)
    print(f"source_model {args.model}")
    print(f"source_revision {revision}")
    print(f"tensors {summary['tensor_count']}")
    print(f"parameter_count {summary['parameter_count']}")
    print(f"weight_bytes {summary['weight_bytes']}")
    print(f"output {args.output}")


if __name__ == "__main__":
    main()
