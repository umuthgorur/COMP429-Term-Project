# Mid-demo speech — English

Presenter: Umut Hikmet Görür  
Target: about 4 to 4.5 minutes. Stay under five minutes.  
Speak this text. The slides carry the figures and the numbers.

## Slide 1 — Title

Good morning. I am Umut Hikmet Görür. This is my COMP429 mid-project demo, Mini Multi-GPU AI Inference: a C++ and CUDA GPT-2 engine with tensor parallelism.

## Slide 2 — Overview

The task is GPT-2 Small inference from the pretrained checkpoint. I am not training the model. The parallel work is on the GPU. Custom CUDA kernels cover the elementwise steps: embedding, layer norm, causal softmax, GELU, residuals, and sampling. The matrix multiplies go through cuBLAS. I then generate tokens with a KV cache, and I split the model across one, two, and four GPUs. The questions I still have to measure are speedup, parallel efficiency, and how much time is computation versus communication. Only one-GPU correctness is finished.

## Slide 3 — Single GPU

On one GPU the path is complete, and phases 0 through 5 were checked on VALAR. The weights are exported, then loaded as FP32 tensors. Each of the twelve blocks runs layer norm, attention, and the feed-forward layer. Prefill writes keys and values for the whole prompt. Each later step sends one token and reads the cache, so history is not recomputed. Hugging Face stays outside the binary. A reference file is compared with the greedy token ids and logits from my engine. The single-GPU CUDA kernels and the cuBLAS products are the baseline that the multi-GPU split has to match.

## Slide 4 — Multi-GPU

Tensor parallelism is not data parallelism. Every GPU sees the same tokens. At two GPUs each rank owns six of the twelve heads. Queries, keys, and values, and the feed-forward expansion, are column-parallel. The two projections are row-parallel, so each rank produces a partial hidden vector. NCCL AllReduce sums those partials. The full bias is added only after the sum. That is two AllReduces per layer, and twenty-four in one forward. Size one does not call NCCL. Each rank keeps a local KV cache.

This is the computation versus communication tradeoff. Splitting the GEMMs reduces work on each GPU, but the AllReduce still moves the full hidden state. During decode the matrices are small, so communication can dominate. I will report speedup and parallel efficiency only after the multi-GPU correctness gate. That gate is still open. The benchmark and Nsight scripts are implemented. I do not have an accepted timing.

## Slide 5 — Results

The result I can show is the historical Phase 5 run on one Tesla T4. Thirteen CTest tests passed, eight Hugging Face cases passed, and thirty-seven greedy tokens matched. The largest absolute logit error was 0.000610352, under the limit of five thousandths. That run is older than the tensor-parallel and cleanup commits, so it is not a check of today’s revision. There is no multi-GPU speedup on this slide. The planned measurements, on VALAR with T4s, CUDA 12.9.1, and NCCL 2.28.9, are prefill throughput, decode latency, generation throughput, speedup, and parallel efficiency at one, two, and four GPUs.

## Slide 6 — Progress

Phases 0 through 5 are validated. Phases 6, 7, and 7.5 are implemented, and their VALAR checks are still pending. The report has not started. After this demo I will rebuild the current revision on VALAR, rerun the tensor-parallel CPU test, and run the multi-GPU correctness tests the allocation allows. Then I will run the benchmark matrix and read the Nsight profiles, keeping kernel time separate from NCCL time. The final presentation date is not confirmed. Until those VALAR runs exist, I will not quote a speedup.

## Slide 7 — Close

Thank you. I am happy to take questions.
