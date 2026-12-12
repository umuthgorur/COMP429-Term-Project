# Generation validation

Phase 5 compares single-device greedy generation with the original Hugging Face GPT-2 Small checkpoint. The C++ runtime does not link PyTorch. The reference is a file produced by `scripts/generate_generation_reference.py`, and `gpt2_validate_generation` reads that file.

The same file is the reference for every tensor-parallel size. It has no GPU count and no shard size. Case ids, token ids, and the numeric limits below stay fixed. `--tp 2` and `--tp 4` read this file unchanged. `--tp 1` stays on the single-device engine.

## Checkpoint

The generator loads `openai-community/gpt2` at revision `607a30d783dfa663caf39e06633721c8d4cfcd7e` with `local_files_only=True`. It refuses a different `_commit_hash`, and it refuses a `weights/gpt2/manifest.txt` whose `source_revision` is different. The model is FP32, `eval()`, with gradients disabled and eager attention. Positions are `0, 1, 2, ...`. Greedy selection is `argmax`, and a tie keeps the lowest index. EOS is 50256. No extra logits processor is applied.

`model.generate` is not used. Step 0 is a full forward of the prompt with `use_cache=True`. Later steps pass the last token, position equal to the cache length, and an attention mask of that length plus one. Selected quick steps are also run with `use_cache=False`. The largest absolute difference is stored in the file header. The Hello-world case is generated twice and must match exactly, including the logits.

## Two comparisons

Free-running generation calls `InferenceEngine::generate` on the prompt and the same `max_new_tokens`. The validator compares token ids from the start of the sequence. It prints the first row and step that differ, and it does not treat later free-running logits as comparable, because the two histories are no longer the same. The call is repeated. The second token sequence must match the first. The stop reason must be the one stored in the file. For these cases that reason is `max_tokens`. The cache length must be `prompt_len + gen_len - 1` when `gen_len > 0`, and 0 when no new token was requested. The last sampled token is not in the cache.

Teacher-forced comparison does not follow our argmax. Step 0 prefills the prompt. Each later step decodes the Hugging Face token from the previous step. The full vocabulary row is compared. A top-1 mismatch fails even when the top-1 and top-2 reference logits are close. The margin is printed so that case can be inspected. It is not turned into a pass.

Quick cases also compare our cached prefill with our uncached prefill. That check uses the Phase 4 limits, absolute `1e-3`, mean absolute `2e-4`, and relative `1e-4`. It does not replace `gpt2_test_generation_full`.

Temperature samples are not compared with Hugging Face. The two RNGs are different. Same-backend seed checks stay in the generation tests.

## Numeric limits

These limits were fixed before the VALAR run. They are the Phase 3 Hugging Face limits and are not a new, looser budget.

| Quantity | Limit |
| --- | --- |
| Maximum absolute error | `5e-3` |
| Mean absolute error | `2e-3` |
| Maximum relative error | `1e-3` |
| RMSE | `2e-3` |

Relative error divides by `max(|reference|, 1)`. A NaN or an infinity fails the step. Top-1 must equal the reference argmax and the stored token id. The Phase 3 last-token tolerance of `1e-6` and the Phase 4 cached-versus-uncached limits are unchanged.

## Cases

`scripts/generate_generation_reference.py` writes eight cases. Quick cases are the CPU subset.

| Id | What it checks | Quick |
| --- | --- | --- |
| `single` | One prompt token, one new token | yes |
| `hello4` | Tokens `15496 995` ("Hello world"), four new tokens | yes |
| `capital` | A short sentence, two new tokens | yes |
| `zero` | `max_new_tokens` 0, no forward | yes |
| `batch2` | Two equal-length prompts, batch 2, two new tokens | yes |
| `medium` | About 8–16 prompt tokens, four new tokens | no |
| `long` | About 32–64 prompt tokens, two new tokens | no |
| `hello20` | The same Hello-world prompt, 20 new tokens | no |

The script rejects a real case that emits EOS 50256. EOS, a full context, and cache reset stay in `gpt2_test_generation`, which uses the synthetic model. The validator still checks that a second `generate` on the same request returns the same ids.

## File format

`tests/fixtures/generation/hf_generation.bin` is little-endian and is not committed. Magic is `GPT2GEN2`, version is 1. The header stores the revision, model id, Python, PyTorch, and Transformers versions, the case count, the number of Hugging Face cached-versus-uncached checks, and that maximum absolute error.

Each case stores a 32-byte id, a 96-byte prompt note, batch, prompt length, generated length, `max_new_tokens`, EOS id, stop-on-EOS, the quick flag, position mode 0, and a 16-byte stop reason. Then come the prompt ids, the generated ids, and `gen_len * batch * vocab` FP32 logits. The reader rejects a short file, a bad version, a trailing byte, an id outside the vocabulary, a non-finite logit, and a position mode other than 0.

`tests/fixtures/generation/hf_generation.txt` is the same run without logits. `greedy_smoke.txt` remains the small Phase 4 text fixture. `tests/fixtures/forward/pretrained.bin` is not rewritten.

## Commands

Generate the reference on a machine that already has the checkpoint cached:

```bash
.venv/bin/python scripts/generate_generation_reference.py \
  --manifest weights/gpt2/manifest.txt \
  --output tests/fixtures/generation/hf_generation.bin
```

CPU subset, then the full file:

```bash
./build/gpt2_validate_generation \
  --weights weights/gpt2 \
  --reference tests/fixtures/generation/hf_generation.bin \
  --device cpu --quick \
  --results results/generation_validation_cpu.csv
./build/gpt2_validate_generation \
  --weights weights/gpt2 \
  --reference tests/fixtures/generation/hf_generation.bin \
  --device cpu \
  --results results/generation_validation_cpu_full.csv
```

CUDA, after the file has been copied to VALAR:

```bash
./build/gpt2_validate_generation \
  --weights weights/gpt2 \
  --reference tests/fixtures/generation/hf_generation.bin \
  --device cuda \
  --results results/generation_validation.csv
```

The CSV has one row per teacher-forced step and batch row: case id, device, batch, prompt length, step, batch row, expected token, actual top-1, match, max abs, mean abs, max rel, RMSE, finite, top-1 margin, and pass or fail. `results/` is not committed. A failing check returns exit code 1.

Copy `tests/fixtures/generation/hf_generation.bin` to VALAR. Do not regenerate `weights/gpt2` or `tests/fixtures/forward/pretrained.bin`. The text sidecar is optional. The cluster steps are in `slurm/test_generation_validation.sbatch`.

## Reading a mismatch

A free-running line `first_divergence` is the first token that differs. Later free-running tokens are a different continuation. The teacher-forced lines for that case still compare logits on the Hugging Face history. If top-1 differs and `margin` is near zero, rounding can explain the argmax, but the step still fails. If top-1 matches and a limit fails, the error lines are the measurement. Do not raise the table above to absorb that step without a separate investigation.
