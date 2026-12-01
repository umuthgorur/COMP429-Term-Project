# Weight format

Phase 1 stores GPT-2 weights as little-endian IEEE 754 FP32. The directory is plain text plus one binary file, so the C++ loader does not need a third-party parser. PyTorch is not linked into the inference binary.

## Directory

```
manifest.txt      required. Format version, model config, tensor table.
weights.bin       required. Concatenated FP32 payloads named by data_file.
samples.txt       required for gpt2_check_weights. Reference values from the exporter.
hf_config.json    Hugging Face config, ignored by the loader.
environment.txt   Package versions used for that export, ignored by the loader.
tokenizer files   Saved for a later phase. C++ does not tokenize yet.
```

`weights.bin` must be a file name in the same directory. `..` and absolute paths are rejected.

## Byte order and layout

Every value is little-endian FP32. The loader rejects a big-endian host. Matrices are row-major: the last dimension is contiguous, and a weight matrix is `[out_features, in_features]`.

Vectors are rank 1. Matrices are rank 2. There is no padding between tensors. The payloads are packed in the order listed in the manifest, and that order is also the order `expected_weight_specs` returns.

## manifest.txt

UTF-8 text, one record per line. Blank lines and lines starting with `#` are ignored. A trailing `\r` is ignored. The file ends at the `end` record. Anything after that is an error.

```
format gpt2-weights
format_version 1
endian little
dtype fp32
source_model openai-community/gpt2
source_revision <commit sha, or unknown>
parameter_count <unique element count>
vocab_size <int>
max_seq_len <int>
hidden_size <int>
num_layers <int>
num_heads <int>
head_dim <int>
intermediate_size <int>
layer_norm_eps_bits <8 lowercase hex digits>
gelu tanh_approx
use_bias 1
tie_word_embeddings 1
data_file weights.bin
data_nbytes <byte size of weights.bin>
tensor_count <N>
tensor <name> fp32 <offset> <nbytes> <rank> <dim>... <fnv1a32>
end
```

`format_version` other than 1 is rejected. `endian` must be `little` and `dtype` must be `fp32`. `tie_word_embeddings` must be 1. Unknown fields, duplicate fields, and duplicate tensor names are rejected.

`layer_norm_eps_bits` is the raw FP32 bit pattern. GPT-2 Small uses `3727c5ac`, which is the float32 value of `1e-5`.

Each tensor record:

- `offset` is the byte offset from the start of `weights.bin`.
- `nbytes` is `numel * 4` and must match the shape.
- Offsets must increase with no gaps and no overlaps. The last byte of the last tensor is the last byte of the file.
- `fnv1a32` is the FNV-1a 32-bit hash of those bytes, written as 8 hex digits. The offset basis is `2166136261` and the prime is `16777619`.

The loader also checks the manifest configuration against the `ModelConfig` of the `GPT2Model` being filled. A checkpoint with a different vocabulary, width, depth, activation, or epsilon is rejected. The loader does not resize the model to fit an incompatible file.

`parameter_count` counts each stored element once. For GPT-2 Small that is `124439808`, which is `497759232` bytes (497.76 MB, 474.7 MiB).

## Tied embeddings

The token embedding `wte` has shape `[vocab, hidden]`. The language-model head uses that same matrix as `[out_features, in_features] = [vocab, hidden]`. The file does not contain `lm_head.weight`. After a successful load, `GPT2Model::lm_head_weight()` is the same allocation as `token_embedding()`.

Hugging Face ties `lm_head.weight` to `transformer.wte.weight`. With current Transformers, `named_parameters()` lists that shared Parameter only under `transformer.wte.weight`. The exporter reads both embeddings through `get_input_embeddings()` and `get_output_embeddings()`. It stores `wte` once when the two tensors share storage or contain exactly the same FP32 values. Different values are an error.

## Tensor names

Global tensors:

| Name | Shape |
| --- | --- |
| `wte` | `[vocab, hidden]` |
| `wpe` | `[max_seq, hidden]` |
| `ln_f.weight` | `[hidden]` |
| `ln_f.bias` | `[hidden]` |

Layer names use a two-digit index, `block.00` through `block.11` for GPT-2 Small:

| Suffix | Shape | Hugging Face source |
| --- | --- | --- |
| `ln_1.weight`, `ln_1.bias` | `[hidden]` | `h.{i}.ln_1`, copied |
| `q.weight`, `k.weight`, `v.weight` | `[hidden, hidden]` | split of `attn.c_attn` after transpose |
| `q.bias`, `k.bias`, `v.bias` | `[hidden]` | split of `attn.c_attn.bias` |
| `attn_proj.weight` | `[hidden, hidden]` | `attn.c_proj.weight`, transposed |
| `attn_proj.bias` | `[hidden]` | `attn.c_proj.bias`, copied |
| `ln_2.weight`, `ln_2.bias` | `[hidden]` | `h.{i}.ln_2`, copied |
| `fc.weight` | `[intermediate, hidden]` | `mlp.c_fc.weight`, transposed |
| `fc.bias` | `[intermediate]` | `mlp.c_fc.bias`, copied |
| `proj.weight` | `[hidden, intermediate]` | `mlp.c_proj.weight`, transposed |
| `proj.bias` | `[hidden]` | `mlp.c_proj.bias`, copied |

Heads stay in GPT-2 order inside Q, K, and V. The first `head_dim` rows of `q.weight` are head 0. They are not interleaved with K or V.

Conv1D weights arrive as `[in_features, out_features]`. The exporter transposes them to `[out_features, in_features]`. Token embeddings, position embeddings, LayerNorm parameters, and bias vectors are not transposed. The fused QKV matrix is transposed first, then split into contiguous thirds `[Q | K | V]`.

Column-parallel Phase 6 shards (Q, K, V, and `fc.weight`) are contiguous row ranges of these matrices. Row-parallel shards (`attn_proj.weight` and `proj.weight`) are slices of the last dimension. Phase 1 does not shard them. Tensor parallel sizes 2 and 4 throw `NotImplemented` from `WeightLoader::load`.

Attention mask buffers are not parameters and are not stored.

## samples.txt

```
format gpt2-samples
format_version 1
sample <name> <linear index> <8 hex digits of float bits>
end
```

The index is row-major. The exporter writes several indices per tensor, including both `[0, 1]` and `[1, 0]` on matrices, so a missed transpose does not compare equal. `gpt2_check_weights` requires this file unless `--skip-samples` is passed. Skipping samples only proves that the file is internally consistent.

## Tiny fixture

`tests/fixtures/tiny` is a synthetic model, not GPT-2. It has 392 parameters and exists so the loader tests do not download a checkpoint. `gpt2_check_weights` constructs GPT-2 Small and will reject that fixture, which is what we want for a real checkpoint check.
