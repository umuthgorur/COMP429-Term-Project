# Mid-project demo — slide content

Course: COMP429/529 Parallel Programming, Koç University, Fall 2026  
Instructor: Didem Unat  
Presenter: Umut Hikmet Görür  
Demo date: Tuesday, 22 December 2026  
Spoken length: under five minutes, about 4–4.5 minutes

The deck is `COMP429_Mid_Demo_Umut.pptx`. It keeps the instructor branding, the title background, the closing background, and the technical figures already on the slides.

Status words:

- **Validated** — ran successfully on VALAR.
- **Implemented — validation pending** — present in the repository; the matching VALAR run is still open.
- **Planned** — not started.

---

## Slide 1 — Title

**Title:** Mini Multi-GPU AI Inference

**Subtitle:** A C++/CUDA GPT-2 Inference Engine with Tensor Parallelism

**On-slide text:**

- Umut Hikmet Görür
- COMP429/529 | Mid-project demo
- Didem Unat · Fall 2026

**Layout:** Title background unchanged. One presenter name.

---

## Slide 2 — Project overview

**Title:** Project Overview & Objectives

**On-slide text:**

- A pretrained GPT-2 Small inference engine — not a training framework
- Input tokens → GPT-2 inference engine → Generated tokens
- CUDA kernels, cuBLAS, KV cache, 1, 2, or 4 GPUs
- Correctness: match Hugging Face token IDs and logits; one GPU validated
- Performance: measure prefill, decode and scaling on 1, 2 and 4 GPUs
- 124.4M parameters · 12 layers · 12 attention heads · hidden size 768
- FP32 · context 1,024 · KV-cached autoregressive generation

**Asset:** the overview figure already on the slide.

---

## Slide 3 — Single-GPU implementation

**Title:** Single-GPU Implementation

**On-slide text:**

- Phases 0–5 validated on one Tesla T4
- Checkpoint → export → WeightLoader → device-resident FP32 weights
- 12 pre-norm blocks: custom kernels and cuBLAS
- Prefill writes the cache. Decode does not recompute history.
- P5: independent Hugging Face token and logit validation. No NCCL on TP=1.

**Asset:** the single-GPU figure already on the slide.

---

## Slide 4 — Multi-GPU implementation

**Title:** Multi-GPU Implementation

**On-slide text:**

- One transformer layer at 2 GPUs
- Implemented · VALAR run pending
- Rank-local heads, local KV cache, partial projections
- NCCL AllReduce after attention projection and after FFN contraction
- Full bias after the sum
- 24 AllReduces / forward · Rank 0 LM head · TP=4: 3 heads/rank · TP=1: no NCCL
- P7 benchmarking and Nsight · P7.5 cleanup · VALAR validation pending

**Asset:** the tensor-parallel figure already on the slide. No speedup number.

---

## Slide 5 — Results and plan

**Title:** Preliminary Results & Experimental Plan

**On-slide text:**

- Historical Phase 5 run · one Tesla T4 · not a retest of the current revision
- 13/13 CPU + GPU tests · 8/8 HF cases · 37/37 greedy tokens
- Max absolute 0.000610352 / 5e-3 · 12.2% of the limit
- Max mean abs. 0.000503083 / 2e-3 · 25.2%
- Max relative 7.70284e-06 / 1e-3 · 0.77%
- Max RMSE 0.000503547 / 2e-3 · 25.2%
- CPU-only CTest: 7/7
- VALAR: Tesla T4 · CUDA 12.9.1 · NCCL 2.28.9 · Slurm · FP32
- Planned: 1 / 2 / 4 GPUs, batch and prompt length, prefill / decode / generation, speedup and parallel efficiency, Nsight NCCL overhead
- No accepted multi-GPU timings yet

**Layout:** Results on the left, environment and plan on the right. No speedup chart.

---

## Slide 6 — Progress and next steps

**Title:** Project Progress & Next Steps

**On-slide text:**

- Green, validated: P0 Architecture, P1 Weights, P2 CUDA kernels, P3 Forward, P4 KV cache, P5 HF check
- Amber, validation pending: P6 TP + NCCL, P7 Benchmarks, P7.5 Cleanup
- Gray, planned: P8 Report
- 22 Dec: Mid-demo. No multi-GPU result is claimed.
- After demo: VALAR rebuild; TP CPU retest; 1/2/4-GPU correctness.
- Then: Benchmark matrix, speedup, efficiency, Nsight, report.
- Final presentation date TBC

**Layout:** Phase roadmap, then the remaining plan. No contribution columns.

---

## Slide 7 — Thank you

**Title:** Thank you!

**On-slide text:** the template closing slide, unchanged.

**Asset:** none.
