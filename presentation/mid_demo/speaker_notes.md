# Speaker notes

These notes are the spoken script for Umut Hikmet Görür alone. The full English and Turkish texts are in `speech_en.md` and `speech_tr.md`. Target length is about 4 to 4.5 minutes. Do not read the slide bullets word for word.

## Slide 1

I am Umut Hikmet Görür. This mid-demo is Mini Multi-GPU AI Inference: GPT-2 Small in C++ and CUDA, with tensor parallelism.

## Slide 2

The model is the pretrained checkpoint. I am not training it. On the GPU, the elementwise transformer steps are custom CUDA kernels, and the matrix multiplies go through cuBLAS. After that I generate tokens with a KV cache and split the work across one, two, and four GPUs. The parallel questions are speedup, parallel efficiency, and how much time goes to computation versus communication. Only one-GPU correctness is finished.

## Slide 3

Phases 0 through 5 are validated on one Tesla T4. The loader places FP32 weights on the device. Each block is layer norm, attention, and the feed-forward layer. Softmax, GELU, residuals, and sampling are custom kernels. The large products are cuBLAS. Prefill writes keys and values. Decode sends one new token and reads the cache instead of recomputing history. Hugging Face is outside the binary: a reference file is compared with the greedy ids and logits from my engine.

## Slide 4

Tensor parallelism keeps the same tokens on every GPU and splits the heads and the feed-forward width. At two GPUs each rank owns six heads. QKV and the feed-forward expansion are column-parallel. The projections are row-parallel, so each rank holds a partial hidden vector. NCCL AllReduce sums those partials, and the full bias is added after the sum. That is two AllReduces per layer and 24 per forward. One GPU does not call NCCL. Each rank stores only its local cache.

The course tradeoff is compute versus communication. Splitting the GEMMs reduces work per GPU, but the AllReduce still carries the full hidden state. In decode the matrices are small, so communication can dominate. I will report speedup and parallel efficiency only after the multi-GPU correctness gate. That gate is still open. I have no accepted timing.

## Slide 5

The result I can show is the historical Phase 5 run on one T4: 13 CTest tests, 8 Hugging Face cases, and 37 greedy tokens. The largest absolute logit error was 0.000610352, under the 5e-3 limit. That run is older than the tensor-parallel and cleanup commits. I am not presenting a speedup. The planned measurements are prefill throughput, decode latency, generation throughput, speedup, and parallel efficiency at one, two, and four GPUs. NCCL time will come from a profile, not from adding intervals across ranks.

## Slide 6

Phases 0 through 5 are validated. Phases 6, 7, and 7.5 are implemented, and their VALAR checks are pending. Phase 8 has not started. After the demo I will rebuild the current revision on VALAR, rerun the tensor-parallel CPU test, and run the multi-GPU correctness tests the allocation allows. Then I will run the benchmark matrix and the Nsight profiles. The final presentation date is not confirmed.

## Slide 7

Thank you. I am happy to take questions.

## If asked about a live demo

A CPU generation or the short one-device check is enough. I will not treat a multi-GPU run as part of the talk unless the machine is actually available. Commands are in `demo_commands.md`.
