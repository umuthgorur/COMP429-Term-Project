#!/usr/bin/env python3
"""Write a few Hugging Face greedy token ids. Does not download if the cache is present."""

import argparse
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="openai-community/gpt2")
    parser.add_argument("--revision", default="607a30d783dfa663caf39e06633721c8d4cfcd7e")
    parser.add_argument("--tokens", default="15496,995")
    parser.add_argument("--max-new-tokens", type=int, default=4)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        import torch
        from transformers import AutoModelForCausalLM
    except ImportError as exc:
        raise SystemExit("PyTorch and transformers are required: " + str(exc))
    prompt = [int(item) for item in args.tokens.split(",") if item]
    common = {
        "revision": args.revision,
        "local_files_only": True,
        "trust_remote_code": False,
        "low_cpu_mem_usage": True,
    }
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, **common)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.float32, **common
        )
    model.to("cpu")
    model.eval()
    ids = torch.tensor([prompt], dtype=torch.long)
    with torch.no_grad():
        output = model.generate(
            ids,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            pad_token_id=50256,
        )
    generated = output[0, ids.shape[1] :].tolist()
    with open(args.output, "w", encoding="utf-8") as handle:
        handle.write("revision " + args.revision + "\n")
        handle.write("prompt " + " ".join(str(token) for token in prompt) + "\n")
        handle.write("generated " + " ".join(str(token) for token in generated) + "\n")
        handle.write("settings greedy max_new_tokens %d eos 50256\n" % args.max_new_tokens)
    print("wrote", args.output, file=sys.stderr)


if __name__ == "__main__":
    main()
