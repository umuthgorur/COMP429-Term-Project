#!/usr/bin/env python3
"""Turn GPT-2 token ids into text with the local tokenizer. No model forward."""

import argparse
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="openai-community/gpt2")
    parser.add_argument("--revision", default="607a30d783dfa663caf39e06633721c8d4cfcd7e")
    parser.add_argument("--tokens", required=True, help="Comma-separated token ids.")
    args = parser.parse_args()
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise SystemExit("transformers is not installed: " + str(exc))
    token_ids = [int(item) for item in args.tokens.split(",") if item]
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, revision=args.revision, use_fast=True, local_files_only=True
    )
    sys.stdout.write(tokenizer.decode(token_ids))
    if not sys.stdout.isatty():
        sys.stdout.write("\n")


if __name__ == "__main__":
    main()
