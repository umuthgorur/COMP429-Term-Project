# Single-device forward pass

Phase 3 runs one GPT-2 forward on CPU or on one GPU. The uncached path does not read a KV cache. Generation is Phase 4. Neither path uses NCCL.

## Computation

```
X = WTE[token] + WPE[position]          # [B, S, H]
for each layer:
    A = LayerNorm1(X)
    X = X + Attention(A)
    M = LayerNorm2(X)
    X = X + FeedForward(M)
H = LayerNorm_final(X)
logits = H * WTE^T                       # [B, S, V], no softmax and no bias
```

`H` is 768 for GPT-2 Small. `V` is 50257. The LM head is the token-embedding allocation. `lm_head_weight()` returns that same pointer.

LayerNorm is the pre-norm. Dropout is absent. Every block uses its own pretrained tensors. The residual add reads the pre-norm activation after attention or the MLP has finished, so the residual is not overwritten first.

A position id is `position_ids[b, s]` when that host pointer is set. Otherwise it is `position_offset + s`, and a normal full-sequence call uses offset 0. The offset changes only the position embedding. Attention in this phase is over the supplied sequence, so the causal mask uses query offset 0 and key offset 0. An embedding offset does not read earlier keys.

## Layouts

Row-major. The last dimension is contiguous.

| Tensor | Shape |
| --- | --- |
| Token ids | `[B, S]` INT32 |
| Token-major Q, K, V, residuals, MLP output | `[B, S, H]` |
| Head-major Q, K, V, context | `[B, heads, S, head_dim]` |
| Scores and probabilities | `[B, heads, S, S]` |
| MLP expansion | `[B, S, intermediate]` |
| Logits | `[B, S, V]`, or `[B, V]` when `last_token_only` is set |

`H = heads * head_dim`. For GPT-2 Small that is 12 heads of 64. At tensor-parallel size 1 the local head count is the full head count. The split does not assume the two layouts share an address.

Token-major index `(b, s, head, d)`:

```
((b * S + s) * H) + head * head_dim + d
```

Head-major index:

```
((b * heads + head) * S + s) * head_dim + d
```

`split_heads` and `merge_heads` copy between those orders. Split followed by merge restores the token-major tensor.

## Projections and cuBLAS

Weights are `[out_features, in_features]`. A projection is

```
Y = X * W^T + bias
```

`linear` calls row-major `gemm` with `W` transposed. On CUDA that is one `cublasSgemm` with the operands swapped, as documented in [cuda_kernels.md](cuda_kernels.md). The bias is a separate `add_bias` after the product, so it is not inside the GEMM. For tensor-parallel size 1 that is the full bias. A later row-parallel rank must add the output-projection bias and the MLP down-projection bias once, after all-reduce, not inside this GEMM.

Attention scores for every batch row and head:

```
Scores = Q * K^T
```

`Q` and `K` are `[S, head_dim]` in head-major order, so one strided batch of `B * heads` products computes every head. The call is `gemm_strided_batched` with alpha 1. Context is `P * V` the same way. The CUDA implementation is one `cublasSgemmStridedBatched` on the handle stored in the forward workspace. The handle is created on the first CUDA forward and reused. It is not created per head or per layer.

## Scale and mask

```
P = softmax(Scores / sqrt(head_dim) + causal mask)
```

`causal_softmax` multiplies by `attention_scale(head_dim)`, which is `1/sqrt(head_dim)`, once. The GEMM does not also scale. A key is visible when its index is less than or equal to the query index. Masked probabilities are exactly 0. A sequence of length 1 is a single probability of 1.

Q, K, and V stay separate. The MLP expansion and contraction stay separate. Those are the column-parallel and row-parallel cut points for Phase 6. This phase does not all-reduce.

## Execution

Host token ids are checked with `validate_embedding_ids` before any copy to the device. An invalid token or position throws. The embedding kernel's zero-row fallback is not used as a way to accept bad model inputs. If the id tensor is already on the device, the forward copies it back, checks it, and then launches the embedding kernel on the original device pointer.

Weights stay on the device they were loaded to. Activations, QKV, scores, and the MLP buffer are allocated in `ForwardWorkspace` on that device and reused across the 12 layers and across later calls with the same shape. The workspace is a mutable member of `GPT2Model`. Two threads must not call `forward` on the same model. The next forward overwrites the workspace. Logits are caller-owned and are not overwritten by a later call unless the caller passes the same tensor.

`stream` on `ForwardRequest` is a `cudaStream_t`, or null for the default stream. Kernels return without synchronizing. `copy_to_host` and `gpt2_forward --time` synchronize before the host reads the result.

CPU code calls the Phase 2 reference kernels. CUDA code does not fall back to those kernels.

## Memory

Attention scores are `O(B * heads * S^2)` floats. Logits are `O(B * S * V)` floats. Both sizes go through checked 64-bit multiplication and throw on overflow. A Tesla T4 does not have room for every batch and sequence up to 1024 together with the 498 MB checkpoint. Short sequences are the correctness target.

`last_token_only` gathers the last hidden row of each batch and multiplies that `[B, H]` matrix by `WTE^T`, producing `[B, V]`.

## Reference

`scripts/generate_forward_reference.py` builds a 2-layer model with hidden size 8, 2 heads, and vocabulary 7. Values come from a fixed integer mix, not from the C++ loops. The script runs the block with `torch.nn.functional.linear`, `layer_norm`, `matmul`, and `softmax`, then loads the same weights into Hugging Face `GPT2LMHeadModel` (`eval`, eager attention, `use_cache=False`, dropout 0). It writes the fixture only after those two logit tensors agree. The committed file is `tests/fixtures/forward/synthetic.txt`.

The same script can read `weights/gpt2` and write `tests/fixtures/forward/pretrained.bin`. That file is gitignored. Cases are token ids `[15496]`, `[15496, 995]`, and batch `[[464, 3180], [15496, 995]]`, with positions `0 .. S-1`. The checkpoint revision stored beside the export is `607a30d783dfa663caf39e06633721c8d4cfcd7e`.

## Tolerances

Synthetic comparisons use absolute tolerance `1e-4` and relative tolerance `1e-4`. Relative error divides by `max(|expected|, 1)`. The largest local CPU error against PyTorch was `6.11e-5` absolute, on the attention output.

Last-token logits are a separate GEMM with `M = B`, while the full sequence uses `M = B * S`. Those calls match bitwise on the CPU reference loop. On the T4, cuBLAS changed the last row by `2.98e-8`. The comparison between those two results uses absolute and relative tolerance `1e-6`. The PyTorch and Hugging Face tolerances are unchanged. The gather itself is still checked for exact equality.

The pretrained comparison uses:

| Limit | Value |
| --- | --- |
| Maximum absolute error | `5e-3` |
| Mean absolute error | `2e-3` |
| Maximum relative error, denominator `max(|reference|, 1)` | `1e-3` |
| RMSE | `2e-3` |
| Top-1 id at the last position of each batch row | must match |

The local CPU run measured maximum absolute error `1.91e-3`, mean absolute error `7.11e-4`, RMSE `8.77e-4`, and maximum relative error `2.48e-5`. The limits sit above that measurement so a CUDA matmul has a small amount of room. They were chosen before the VALAR GPU run. Top-1 agreement is reported and is not treated as the numerical proof.

## Later paths

A null cache is the uncached forward above. A cache runs prefill or decode, described in [generation_and_kv_cache.md](generation_and_kv_cache.md). `GPT2Model::forward` still rejects a tensor-parallel size other than 1. Sizes 2 and 4 run through `TensorParallelSession`, described in [tensor_parallelism.md](tensor_parallelism.md). Timing is in [benchmarking.md](benchmarking.md). VALAR checks for those two paths are still pending.
