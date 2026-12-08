#!/usr/bin/env python3
"""Write a Hugging Face greedy-generation fixture for the C++ validator.

The script uses the cached openai-community/gpt2 checkpoint. It does not
download a revision and it does not call our C++ runtime.
"""

import argparse
import struct

REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
MODEL_ID = "openai-community/gpt2"
VOCAB = 50257
EOS = 50256
HELLO_PREFIX = [11, 314, 1101, 407]


def pad(text, width):
    raw = text.encode("utf-8")
    if len(raw) > width:
        raise SystemExit("text field is longer than %d bytes" % width)
    return raw + b"\0" * (width - len(raw))


def pack_i32(value):
    return struct.pack("<i", int(value))


def past_length(past):
    if past is None:
        return 0
    if hasattr(past, "get_seq_length"):
        return int(past.get_seq_length())
    return int(past[0][0].shape[-2])


def load_model(revision):
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit("PyTorch and transformers are required: " + str(exc))
    common = {
        "revision": revision,
        "local_files_only": True,
        "trust_remote_code": False,
        "low_cpu_mem_usage": True,
    }
    try:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, dtype=torch.float32, attn_implementation="eager", **common
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, torch_dtype=torch.float32, attn_implementation="eager", **common
        )
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, revision=revision, use_fast=True, local_files_only=True
    )
    model.to("cpu")
    model.eval()
    torch.set_grad_enabled(False)
    commit = getattr(model.config, "_commit_hash", None)
    if commit != revision:
        raise SystemExit("loaded revision %s, expected %s" % (commit, revision))
    return torch, model, tokenizer


def manifest_revision(path):
    revision = None
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("source_revision "):
                revision = line.split()[1].strip()
    if revision != REVISION:
        raise SystemExit("weight manifest revision is %s" % revision)
    return revision


def tokenize(tokenizer, text):
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not ids:
        raise SystemExit("prompt tokenized to nothing: " + text)
    return ids


def forward_logits(torch, model, token_rows, past):
    ids = torch.tensor(token_rows, dtype=torch.long)
    batch, width = ids.shape
    if past is None:
        positions = torch.arange(width).unsqueeze(0).expand(batch, -1)
        mask = torch.ones(batch, width, dtype=torch.long)
        output = model(
            input_ids=ids, position_ids=positions, attention_mask=mask, use_cache=True
        )
    else:
        seen = past_length(past)
        positions = torch.full((batch, 1), seen, dtype=torch.long)
        mask = torch.ones(batch, seen + 1, dtype=torch.long)
        output = model(
            input_ids=ids,
            position_ids=positions,
            attention_mask=mask,
            past_key_values=past,
            use_cache=True,
        )
    return output.logits[:, -1, :].float(), output.past_key_values


def uncached_logits(torch, model, token_rows):
    ids = torch.tensor(token_rows, dtype=torch.long)
    batch, width = ids.shape
    positions = torch.arange(width).unsqueeze(0).expand(batch, -1)
    mask = torch.ones(batch, width, dtype=torch.long)
    output = model(
        input_ids=ids, position_ids=positions, attention_mask=mask, use_cache=False
    )
    return output.logits[:, -1, :].float()


def run_case(torch, model, token_rows, max_new, check_steps):
    rows = [list(row) for row in token_rows]
    past = None
    generated = [[] for _ in rows]
    logit_steps = []
    uncached_error = 0.0
    uncached_checks = 0
    for step in range(max_new):
        current = rows if step == 0 else [row[-1:] for row in rows]
        logits, past = forward_logits(torch, model, current, past)
        if step < check_steps:
            error = float((logits - uncached_logits(torch, model, rows)).abs().max())
            uncached_error = max(uncached_error, error)
            uncached_checks += 1
        chosen = [int(token) for token in torch.argmax(logits, dim=-1).tolist()]
        if EOS in chosen:
            raise SystemExit("a reference case emitted EOS; pick another prompt")
        logit_steps.append(logits.detach().cpu().numpy().astype("float32"))
        for index, token in enumerate(chosen):
            rows[index].append(token)
            generated[index].append(token)
    return generated, logit_steps, uncached_error, uncached_checks


def short_note(text):
    raw = text.encode("utf-8")
    if len(raw) <= 96:
        return text
    return raw[:96].decode("utf-8", errors="ignore")


def write_case(handle, case, generated, logit_steps):
    handle.write(pad(case["id"], 32))
    handle.write(pad(short_note(case["text"]), 96))
    handle.write(pack_i32(len(case["rows"])))
    handle.write(pack_i32(len(case["rows"][0])))
    handle.write(pack_i32(case["max_new"]))
    handle.write(pack_i32(case["max_new"]))
    handle.write(pack_i32(EOS))
    handle.write(pack_i32(1))
    handle.write(pack_i32(1 if case["quick"] else 0))
    handle.write(pack_i32(0))
    handle.write(pad("max_tokens", 16))
    for row in case["rows"]:
        for token in row:
            handle.write(pack_i32(token))
    for row in generated:
        for token in row:
            handle.write(pack_i32(token))
    for step in logit_steps:
        handle.write(step.tobytes())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="tests/fixtures/generation/hf_generation.bin")
    parser.add_argument("--manifest", default="weights/gpt2/manifest.txt")
    args = parser.parse_args()
    manifest_revision(args.manifest)
    torch, model, tokenizer = load_model(REVISION)
    import transformers

    cases = [
        {"id": "single", "text": "The", "quick": True, "max_new": 1},
        {"id": "hello4", "text": "Hello world", "quick": True, "max_new": 4},
        {"id": "capital", "text": "The capital of France is", "quick": True, "max_new": 2},
        {"id": "zero", "text": "Hello world", "quick": True, "max_new": 0},
        {
            "id": "batch2",
            "text": "Hello world | The capital",
            "quick": True,
            "max_new": 2,
            "prompts": ["Hello world", "The capital"],
        },
        {
            "id": "medium",
            "text": "In a small village near the river, people gathered",
            "quick": False,
            "max_new": 4,
        },
        {
            "id": "long",
            "text": (
                "The old library stood at the end of a quiet street. Its windows "
                "were tall, and the reading room stayed open until evening. "
                "Students came after class with notebooks, and the librarian kept "
                "a list of books that needed repair. Rain on the glass made the "
                "lamps look warmer than the street outside."
            ),
            "quick": False,
            "max_new": 2,
        },
        {"id": "hello20", "text": "Hello world", "quick": False, "max_new": 20},
    ]
    prepared = []
    for case in cases:
        texts = case.get("prompts", [case["text"]])
        rows = [tokenize(tokenizer, text) for text in texts]
        width = min(len(row) for row in rows)
        if case["id"] == "medium" and not (8 <= width <= 16):
            raise SystemExit("medium prompt has %d tokens" % width)
        if case["id"] == "long" and not (32 <= width <= 64):
            raise SystemExit("long prompt has %d tokens" % width)
        case["rows"] = [row[:width] for row in rows]
        case["text"] = " | ".join(texts)
        prepared.append(case)

    first = None
    total_uncached = 0
    worst_uncached = 0.0
    encoded = []
    for case in prepared:
        checks = 1 if case["quick"] and case["max_new"] > 0 else 0
        generated, logits, error, count = run_case(
            torch, model, case["rows"], case["max_new"], checks
        )
        if case["id"] == "hello4":
            if generated[0] != HELLO_PREFIX:
                raise SystemExit("hello4 tokens %s" % generated[0])
            again, again_logits, _, _ = run_case(
                torch, model, case["rows"], case["max_new"], 0
            )
            if again != generated or any(
                not (left == right).all() for left, right in zip(logits, again_logits)
            ):
                raise SystemExit("hello4 was not reproducible")
        total_uncached += count
        worst_uncached = max(worst_uncached, error)
        encoded.append((case, generated, logits))
        print(case["id"], "prompt", len(case["rows"][0]), "new", case["max_new"], generated)

    sidecar = args.output.rsplit(".", 1)[0] + ".txt"
    with open(sidecar, "w", encoding="utf-8") as handle:
        handle.write("revision %s\n" % REVISION)
        handle.write("model %s\n" % MODEL_ID)
        handle.write("python %s\n" % sys_version())
        handle.write("torch %s\n" % torch.__version__)
        handle.write("transformers %s\n" % transformers.__version__)
        handle.write("hf_uncached_checks %d\n" % total_uncached)
        handle.write("hf_uncached_max_abs %.8g\n" % worst_uncached)
        handle.write("position_ids contiguous from 0\n")
        handle.write("selection greedy argmax lowest index on ties\n")
        handle.write("eos %d stop_on_eos 1\n" % EOS)
        for case, generated, _logits in encoded:
            handle.write("case %s quick %d batch %d prompt_len %d max_new %d\n" % (
                case["id"], 1 if case["quick"] else 0, len(case["rows"]),
                len(case["rows"][0]), case["max_new"]))
            handle.write("text %s\n" % case["text"])
            for row_index, (prompt, tokens) in enumerate(zip(case["rows"], generated)):
                handle.write("row %d prompt %s\n" % (row_index, " ".join(str(t) for t in prompt)))
                handle.write("row %d generated %s\n" % (row_index, " ".join(str(t) for t in tokens)))
    print("wrote", sidecar)

    with open(args.output, "wb") as handle:
        handle.write(b"GPT2GEN2")
        handle.write(pack_i32(1))
        handle.write(pack_i32(VOCAB))
        handle.write(pad(REVISION, 40))
        handle.write(pad(MODEL_ID, 64))
        handle.write(pad(sys_version(), 32))
        handle.write(pad(torch.__version__, 32))
        handle.write(pad(transformers.__version__, 32))
        handle.write(pack_i32(len(encoded)))
        handle.write(pack_i32(total_uncached))
        handle.write(struct.pack("<f", worst_uncached))
        for case, generated, logits in encoded:
            write_case(handle, case, generated, logits)
    print("wrote", args.output)
    print("hf_uncached_checks", total_uncached, "hf_uncached_max_abs", worst_uncached)


def sys_version():
    import sys

    return "%d.%d.%d" % sys.version_info[:3]


if __name__ == "__main__":
    main()
