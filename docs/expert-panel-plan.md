# Expert Panel Agreement & Optimization Plan: Qwen3.8-Flash-Next on Single DGX Spark (GB10)

**Date**: 2026-11-29  
**Panel**: Gemini (Chair / Manager & Reviewer), Codex (CUDA / PTX / Microarchitecture), Claude Mythos 5.2 (Inference Stack / Speculative Decoding / Execution Worker)  
**Target Stack**: TensorFold v1.2.7 (`93a2e93`) Zig + CUDA native engine (`tensorfold-native`) serving `nvidia/Qwen3.8-Flash-Next-FP4-Local` on a single NVIDIA GB10 (Blackwell `sm_121a`, 48 SMs, 128 GiB unified LPDDR5X, 273 GB/s peak bandwidth).

---

## 1. Verified Live Baseline (2026-11-29)

Measured on the running default container (`tensorfold-qwen38:v1.2.7-93a2e93`, `KV_DTYPE=fp8`, `TF_FLASHNEXT_DRAFT_HEAD=affine4`, `TF_FLASHNEXT_PROMPT_EXPERT_TILE=2`, `TF_FLASHNEXT_PROMPT_MX128=1024`, `TF_FLASHNEXT_CHUNK=3072`, `PARALLEL=5`) via `tools/bench_streams.py`:

| Workload | Baseline |
| --- | ---: |
| Decode prose (1 stream) | **52.2 tok/s** (TTFT 61 ms) |
| Decode prose (5 streams) | **213.0 tok/s total** (42.6 tok/s/stream, TTFT 217 ms) |
| Decode code (1 stream) | **45.5 tok/s** (TTFT 60 ms) |
| Decode code (5 streams) | **184.3 tok/s total** (36.9 tok/s/stream, TTFT 189 ms) |
| Prefill (3,996 tok, 44 cached) | **1,883 tok/s** (2.10 s) |
| Prefill (15,784 tok, 44 cached) | **1,971 tok/s** (7.99 s) |

---

## 2. Unanimous Roofline Diagnosis

1. **Decode is bandwidth- and sync-bound on GB10 (273 GB/s peak / ~235 GB/s sustained)**:
   - Each routed NVFP4 expert is ~2.5–2.77 MB (`3 × 640 × 2560` at 4-bit + scales). At C=1 (`M=7` verify rows, ~45–55 unique experts/layer × 48 layers), routed MoE alone reads ~6–8 GB (~25–30 ms). At C=5 (`M=35` rows, ~150–175 unique experts/layer), routed MoE reads ~20–23 GB (~75–85 ms).
   - Main `lm_head` (BF16, `248,320 × 2560`) reads **1.271 GB** (~4.7–5.5 ms) every verify round.
   - The remaining ~15–40 ms per round is non-weight overhead: **6–12 per-step CPU-GPU `stream.synchronize()` stalls** in MTP drafting (`cuda_mtp_ops.zig`), per-stream `st.synchronize()` in multi-stream verify (`cuda_lanes_verify.zig`), unfused `n<64` GDN (6 kernels + 2 D2D copies × 36 layers), unfused `n<64` `hcWritebackNorm` (96 extra launches + `s.h` DRAM round-trips), dead `XSM` group-sum computation, per-lane FP8 QSA launches (`TF_FLASHNEXT_ATTN_LANES` rejects `.fp8`), and Block-FP8 MTP routed experts (2× BW of NVFP4).

2. **Prefill is compute-, occupancy-, and redundant-DRAM-bound (~0.51–0.53 ms/token)**:
   - **NVFP4 MoE (`nvfp4_experts_tile.cu`)**: Software FP4→BF16 dequant + BF16 `m16n8k16` MMA + scalar per-16-group FP32 scale FMAs. `tf_nvfp4_tile_swiglu` uses **255 registers/thread (8.3% occupancy, 1 CTA/SM)**; `down_f32` has `RTMAX=2` (re-reads weights 2× per 64-pair tile). Meanwhile, TensorFold *already* has a Blackwell `sm_121a` native `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` 128×128 4-stage kernel (`ck_experts.cu` / `mma4.cuh`, 114–128 regs, 2 CTAs/SM), only wired for Nemotron (`RELU2`), not FlashNext (`SwiGLU`).
   - **GDN Prefill (36/48 layers, `flashnext_gdn_fused.cuh`)**: 100% sequential token-by-token scalar FP32 SIMT (`3,072–8,192` sequential steps/chunk × 36 layers), 1 CTA/SM, compiled with `--fmad=false` (halving FP32 throughput!). Zero chunkwise parallel WY tensor-core math.
   - **QSA Sparse Attention Prefill (12/48 layers, `flashnext_attn.cu`)**: `fn_attn_fused_kv8` assigns **1 CTA per query token**, re-reading up to 2,048 FP8 KV tokens per query (~78 GB redundant KV traffic per 3,072-row chunk across 12 layers), plus SIMT FP32 scores and `--fmad=false --prec-div=true --prec-sqrt=true`.
   - **MXFP8 Dense & Shared Prefill (`qmmf.cu` + patch 0004)**: Uses BF16 `m16n8k16` + software `fp8pair_unit`; `shared_expert` doesn't even use the prompt tile; `TF_FLASHNEXT_PROMPT_BF16=1` is off; `-Dnative-fp-decode` defaults to `false`.

---

## 3. Signed-Off 6-Phase Execution Plan

All three experts (**Gemini, Codex, Claude Mythos 5.2**) reached unanimous agreement on the following phased plan and guardrails.

### Phase 0 — Ground-Truth Profile & Fast Local Build Loop *(Gatekeeper)*
- **Actions**:
  1. Profile the live stack with `TF_FLASHNEXT_PROFILE=1` and `nsys` across: C=1 decode, C=5 decode, 4k prefill, and 16k prefill. Capture exact ms and % share per kernel/stage (MoE, MXFP8 dense/shared, GDN, QSA, HC, `lm_head`, MTP draft, host syncs, PLE).
  2. Set up a fast local incremental build environment (Zig 0.17.0 + host `nvcc` 13.x) targeting `/home/zurih/.cache/tensorfold-qwen38/tf-src` so kernel/Zig iterations compile in seconds rather than full Docker rebuilds.
  3. Record baseline exactness outputs (`tools/exact.py`) and benchmark baselines (`tools/bench_streams.py`).
- **Rule (Claude Amendment #4)**: **Phase 0 can re-rank OR kill phases.** Any phase whose profiled wall-time share is under ~5% is dropped immediately.

### Phase 1 — Exact Decode Quick Wins *(100% Bit/Math Exact, Low Risk)*
- **Actions**:
  1. Enable fused `hcWritebackNorm` for decode (`n < 64`) — eliminates 96 launches and `s.h`/`s.pss` DRAM round-trips per pass.
  2. Skip dead `XSM` group-sum computation in `fn_hc_dense_mix8`, `fn_attn_gate`, `fn_gdn_norm` when weights are native `qmmf` (MXFP8/BF16/NVFP4).
  3. Fix `fc_e`/`fc_h` in `cuda_mtp_pieces.zig` to write `.bf16` directly instead of `sk=4` + `cuMemsetD8Async` + `fn_sum_slices`.
  4. Batch `draws()` across all active lanes in `cuda_lanes_verify.zig` (1 `stream.synchronize()` + 1 D2H transfer instead of per-stream syncs).
  5. Extend `TF_FLASHNEXT_ATTN_LANES` to support `--kv-cache fp8` and enable by default (cuts ~500 launches at multi-stream concurrency).
  6. Fuse sub-64 GDN decode (`front + chain + norm + shift`) with explicit `float4` state R/W, keeping `gq/gk/gv/ggb/ys` in registers/SMEM.
  7. Test `-Dnative-fp-decode=true` (`cvt.rn.bf16x2.e2m1x2` / `e4m3x2`) with a bitwise/parity check.
- **Target**: +10–25% C=1 decode, +15–35% C=5 decode.
- **Gate**: 100% pass on `tools/exact.py`, repeatable gain on `tools/bench_streams.py`.

### Phase 2 — Device-Resident MTP Loop, Two-Stage Exact `lm_head`, & Drafter Bandwidth *(Output-Exact)*
- **Actions**:
  1. **GPU-resident MTP draft loop**: Move `fn_row_best`, confidence stop check, and token/position staging on-device (unrolled device loop or CUDA Graph conditional node) -> **1 host sync per round** instead of 6–12.
  2. **Two-Stage Exact `lm_head` Verification**:
     - Keep a 4-bit (`affine4` or NVFP4, ~360 MB = ~1.3 ms) shortlist copy of `lm_head`.
     - Run the 4-bit shortlist pass to find top-64 candidates (+ draft token), then compute exact BF16 `lm_head` only on those ≤128 rows (~0.002 ms).
     - **Provable Exactness Bound (Claude Amendment #2)**: Precompute per-row quantization error bound `ε_i = ||w_i - w_hat_i||_2`. Accept the shortlist result *only* when `exact_top1 - (best_non_shortlisted_4bit + ε_max * ||h||_2) > 0`; otherwise automatically fall back to full BF16 `lm_head`. Restrict to **greedy** and **top-k ≤ 64**; full-distribution sampling (`top_p` / pure temperature) retains the full BF16 head.
     - Saves ~3.5–4.0 ms per verify round.
  3. **NVFP4 MTP Routed Experts (Output-Exact, Draft-Lossy — Claude Amendment #1)**: Requantize the 1-layer MTP head's routed experts from Block-FP8 to NVFP4 (halving draft MoE bandwidth). Gate strictly on measured acceptance rate AND net tok/s.
  4. **BW-Aware Adaptive Draft Depth `K(C, conf)`**: Dynamically cap draft depth per stream based on cumulative draft log-prob vs marginal MoE verify byte cost (especially impactful at C=5 where extra verify rows expand unique experts/layer).
- **Target**: Combined with Phase 1, push Decode C=1 **52 → 65–72 tok/s** and C=5 **213 → 280–320 tok/s**.

### Phase 3 — Blackwell `sm_121a` Native MoE & MXFP8 Prefill *(Opt-in Flag + Drift Gate)*
- **Actions**:
  1. Wire FlashNext SwiGLU onto existing `ck_experts.cu` / `mma4.cuh` (`mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` on `sm_121a`, 128×128 4-stage tile, ≤128 regs, 2 CTAs/SM).
  2. **Hybrid Gate (Codex Guardrail #1)**: Gate `gate_up_proj` and `down_proj` **independently** on logit drift + `tools/exact.py` parity (since post-SwiGLU activations in `down_proj` have sharper outliers). If either fails the drift gate, apply the exact **W4A16 fallback** on `nvfp4_experts_tile.cu` (cut registers 255 → ≤128, `RTMAX=4`, 16B `cp.async`, hardware `cvt.rn.bf16x2.e2m1x2`).
  3. Route `shared_expert.{gate,up,down}_proj` through the prompt MXFP8 tile (lowering `mx_min_n` to 640) and enable `TF_FLASHNEXT_PROMPT_BF16=1` for BF16 projections (`hc_w`, `lm_head`).
- **Target**: ~2–3× faster MoE prefill (+40–55% overall prefill).

### Phase 4 — Chunkwise Parallel WY GDN Prefill *(36/48 Layers, Opt-in Flag + Drift Gate)*
- **Actions**:
  1. Replace sequential token-by-token `--fmad=false` `fn_gdn_fused` with a `BT=64` chunked parallel WY representation (intra-chunk `64×64` lower-triangular `I - L` solve + inter-chunk `128×128` state update via BF16/TF32 tensor-core GEMMs).
  2. **Stability Guardrail (Codex Guardrail #3)**: Keep cumulative decay `exp(g_i - g_j)` and the triangular `I - L` solve in FP32; allow FMA contraction (`--fmad=true`) on the new prompt-only WY kernel.
- **Target**: 5–10× faster GDN prefill.

### Phase 5 — Query-Blocked / Key-Tile-Centric QSA Prefill *(12/48 Layers, Opt-in Flag + Drift Gate)*
- **Actions**:
  1. Batch `Q_BLOCK=16..32` query rows per CTA against shared KV tiles (dense-then-mask below 8k context, unioned top-512 blocks above 8k) to eliminate the ~78 GB/chunk redundant FP8 KV DRAM reads.
  2. Move `qsa_tile::scores` from scalar FP32 SIMT to BF16 tensor cores (`m16n8k16`).
- **Target**: 3–5× faster QSA prefill. Combined Phases 3–5 target: Prefill **1.9k → 4.0–5.5k tok/s**.

---

## 4. Explicit Non-Goals (Agreed Traps)

- **No tree speculative drafting**: On 273 GB/s GB10 with 512 top-10 experts (2.77 MB/expert), expanding verify rows explodes unique experts/layer and causes a net slowdown.
- **No skipping MTP during prefill**: Corrupts the MTP head's KV cache and destroys decode draft acceptance.
- **No heuristic/lossy vocab pruning**: `lm_head` acceleration must carry a provable error bound with automatic exact BF16 fallback.
- **No blind recompilation for `sm_121a` without kernel changes**: Only pays off when kernels actually emit `sm_121a` instructions (`mxf4nvf4`, `cvt.rn.bf16x2.e2m1x2/e4m3x2`).

---

## 5. Governance & Verification Protocol (Unattended Overnight Run)

- **Role Split**: Claude Mythos 5.2 executes all profiling, coding, building, and benchmarking. Gemini acts as manager and reviewer, inspecting every diff, profile, exactness check, and benchmark delta before approving promotion or moving to the next phase.
- **Per-Phase Acceptance Gate**:
  1. Clean compilation (`zig build fatbins native`) with zero warnings/errors.
  2. Correctness check (`tools/exact.py` + `tools/toolcheck.py` / parity check; Phases 3–5 behind toggleable env flags with measured logit drift).
  3. Repeatable speedup on `tools/bench_streams.py` with no >2% regression on any other workload.
  4. Exported cleanly as numbered patch(es) in `patches/` and verified in the repo.

---

## 6. Final Measured Results & Shipped Patches (Wave 5, 2026-11-29)

### Shipped patches (`efffeef..opt-wave4` in the tf-src checkout, exported with `git diff`)

| Patch | Source | What it does | Switch (default) | Exact? |
| --- | --- | --- | --- | --- |
| `0006-flashnext-hc-upmix-shared-down` | `6f30776` | `fn_hc_up_mix_k32`: HC up-projection with the dense mix as its epilogue (the `[M, 10240]` up rows never reach memory); MXFP8 shared-expert down writes its slot directly (no `fn_shared_scatter`). Dev-only `TF_FATBIN_DIR` (`cuda/module.zig`, `cuda/kernels.zig`) **left out**. | `TF_FLASHNEXT_HC_UPMIX=1` | bit-exact |
| `0007-flashnext-two-stage-lm-head` | `47d8e28` | Two-stage exact verify `lm_head`; one synchronize for a group's draws | `TF_FLASHNEXT_HEAD_TWOSTAGE=1` | bit-exact |
| `0008-flashnext-nvfp4-tc-moe` | `ade93d1` | Routed MoE `gate_up` on the `sm_121a` block-scaled FP4 mma (`mxf4nvf4`, W4A4) | `TF_FLASHNEXT_PROMPT_FP4_TC=0` (opt-in) | lossy when on |
| `0009-flashnext-attn-raw-fp8` | `bb0451a` | `fn_attn_fused_kv8_raw`: prompt attention stages raw fp8 KV codes and converts in registers | `TF_FLASHNEXT_ATTN_RAW=1` | bit-exact |

`0001..0009` apply in order with `git apply --check` on a fresh worktree of TensorFold `93a2e93`. The resulting tree equals `opt-wave4` except for the 52 dev-only `TF_FATBIN_DIR` lines. The new switches are documented and exported in `scripts/config.sh`. The image `tensorfold-qwen38:v1.2.7-93a2e93` (`0b8c65016032`, `tf.patches=991dc60cf212`) was rebuilt with `PULL=0 ./scripts/prepare.sh`.

### Production container, Before vs After (same session, `start.sh` defaults, `--reps 1`)

Before = the previous production image (`821953de1021`, patches 0001–0005), started with `PREPARE=0`. After = the rebuilt image. "pre4k/pre16k" and "dec5d" are `wave4/wl.py`; "dec5d" is 5 distinct prompts at once (median of 3 runs; the first run is the cold one).

| Workload | Before | After, exact default | Δ | After, `FP4_TC=1` | Δ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Decode prose, 1 stream | 52.4 | 55.8 | +6.5% | 54.1 | +3.2% |
| Decode prose, 5 streams (total) | 212.9 | 223.0 | +4.7% | 216.4 | +1.6% |
| Decode code, 1 stream | 45.1 | 48.4 | +7.3% | 51.7* | +14.6% |
| Decode code, 5 streams (total) | 185.6 | 195.0 | +5.1% | 215.8* | +16.3% |
| dec5d, 5 distinct prompts (total) | 120.4 | 123.9 | +2.9% | 129.9 | +7.9% |
| Prefill ~4k tok (bench_streams) | 1,919 | 2,017 | +5.1% | 2,143 | +11.7% |
| Prefill ~16k tok (bench_streams) | 1,984 | 2,106 | +6.1% | 2,268 | +14.3% |
| Prefill pre4k (wl.py, best of 2) | 2,020 | 2,129 | +5.4% | 2,290 | +13.4% |
| Prefill pre16k (wl.py, best of 2) | 2,039 | 2,162 | +6.0% | 2,352 | +15.4% |

\* With `FP4_TC=1` the prompt numerics change, so replies (and MTP acceptance) differ. The decode deltas there are not a like-for-like kernel speedup. A second default run (`after0`) reproduced the After column within ±1%.

### Verification (rebuilt production container, `:8888`)

| Check | Before | After default | After `FP4_TC=1` |
| --- | --- | --- | --- |
| `tools/exact.py` | PASS | PASS; all 6 text and 6 token hashes **identical** to Before (= wave 4 `w4m0`) | PASS (draft/conc self-consistent); hashes differ from Phase 0, as expected for W4A4 |
| `tools/exact.py --pad 3000` | PASS | PASS; all 6 hashes **identical** to Before | PASS |
| `tools/toolcheck.py` | 3/3 | 3/3 | 3/3 |
| `/health` | ok | ok (left running) | ok |

Repo tests: 8 of the 10 `tools/test_*.py` pass. `test_astra_patches.py` (needs numpy and `TF_SRC`) and `test_copy_draft_rows.py` (needs an older `qwen4_exp` Python tree) cannot run here and do not touch `patches/` or `config.sh`.

---

## 7. Wave 6: the remaining plan items (2026-11-29, `opt-wave6` in the tf-src checkout)

Baseline for every A/B below is the wave 4 binary (`tf-d1` = the production image's code) or `tf-e2` (wave 4 plus patch 0010 with the switch unset), served as the stock command in a second container, one benchmark at a time. Prefill numbers are `wave4/wl.py` tok/s, two to three seeds per cell. The bar: a measured end-to-end gain under 2% on the target workload, or a regression over 2% elsewhere, is not shipped.

### 7.1 Shipped: patch 0010, `TF_FLASHNEXT_QSA_TC=1` (opt-in, not bit-exact)

`fn_qsa_scores_tc` (`flashnext_qsa_tc.cuh`) computes `relu(q . k)` summed over the four indexer heads with `mma.sync m16n8k16` bf16 and fp32 accumulation, 16 query rows (64 mma rows, 4 heads each) by 256 pooled blocks a CTA, each warp 32 blocks, the head sum by two lane shuffles. Products and operands are the SIMT kernel's; only the add order differs (the SIMT kernel's shuffle tree is part of its bits, so tensor cores cannot reproduce it). Prompt passes only; paged caches and the decode lanes keep the exact kernel. The switch joins the prompt-cache policy key only when on.

| Measurement | SIMT (default) | `QSA_TC=1` |
| --- | ---: | ---: |
| Kernel, 3,072 rows at position 60k, synthetic (`bench/h7.cu`) | 8.4 ms | 2.5 ms (3.4x) |
| Kernel, 1,024 rows at 12k | 0.59-0.63 ms | 0.19-0.23 ms (2.7-3.1x) |
| Prefill 64k (`wl.py pre64k`, 2 seeds, 2 runs) | 2,090 / 2,133 / 2,106 / 2,133 | 2,164 / 2,192 / 2,168 / 2,197 (+2.8%) |
| Prefill 16k (2 seeds, 2 runs) | 2,074 / 2,126 / 2,076 / 2,129 | 2,092 / 2,144 / 2,090 / 2,136 (+0.8%) |
| `bench_streams` decode prose 1 / 5, code 1 / 5 (2 runs) | 54.9 / 222.2 / 47.7 / 196.1 | 54.7 / 221.9 / 47.9 / 195.9 (noise) |
| `bench_streams` prefill 4k / 16k | 1,983 / 2,083-2,092 | 1,976-2,005 / 2,100-2,107 |

Drift and quality gates:

- Selection overlap, synthetic gaussian and correlated queries and blocks, 5 shapes up to 3,072 rows at 60k: top-512 sets identical to the SIMT kernel's in every sampled row (512 of 512); max relative score difference 2e-4 to 3e-4 (an ulp-scale add-order effect). One score of 3,072 x 15k came out 0 where SIMT had a tiny non-zero value.
- `tools/exact.py` and `--pad 3000` with the switch on: PASS (draft, concurrency and chunking self-consistency hold). The `--pad 3000` hashes equal the exact path's (the flips need an actual near-tie).
- `tools/toolcheck.py`: 3/3.
- Replies, greedy, vs the exact path: 4k/16k prompts (`wave4/q.py`) 5 of 8 identical (docs4k-sum diverges at word 13 of 92, docs16k-sum at 50 of 94, docs16k-q at 30 of 89; the code and needle replies are identical and every needle is right); 76k-token prompts (`wave6/q64.py`: three needles at 20/55/90% depth and a listing) 4 of 4 identical.
- With the switch unset (`tf-e2`): `exact.py`, `--pad 3000` and the 8 long-prompt replies are identical to the production image's.

What it changes: the top-512 block selection of the 12 QSA layers can resolve a near-tie differently for contexts above 2,048 tokens, so a reply can diverge from the exact path in wording. It does not change anything below 2,048 tokens of context or anything in decode kernels other than verify passes that score above the top-512 threshold.

### 7.2 Measured negatives and items not built

| Item | Result | Why it is not shipped |
| --- | --- | --- |
| 1. `fn_qsa_select` in three radix passes (11/11/10 bits) | Identical `ids`/`nkr`/`spr` on 10 adversarial score distributions (ties, signed zeros, infinities, wide exponents, keys differing only in low or middle bits) and 6 shapes. But **slower**: +4% to +10% at 512 rows at 60k, +13% at 256 rows at 120k, +20-26% at 3k-12k positions (0.213 to 0.256 ms, 0.093 to 0.117 ms). The 2,048-bin histogram costs more shared-memory atomics and the cut scan spills (80 bytes of stack) | Slower, not faster; the expected 0.2% was never available |
| 2. MTP head attention on the fused path | `TF_FLASHNEXT_ATTN_FUSED_MIN=128` routed the head's 256-row pieces to `fn_attn_fused`: prefill 16k 2,074/2,130 to 2,082/2,128, 64k 2,088/2,134 to 2,108/2,131 (all inside the +-1% run noise). The head's non-fused attention is 76 ms at 16k and 334 ms at 64k (about 1% of the pass), so even eliminating it could not reach 2% | Under the 2% bar, measured |
| 3. Shared expert on the prompt MXFP8 tile (`TF_FLASHNEXT_PROMPT_SHARED_MX=1`, already in 0006) | Prefill 16k 2,077/2,131/2,145 to 2,095/2,142/2,158 (+0.8%); 4k 2,151/2,156/2,163 to 2,165/2,183/2,200 (+1.0%); a repeat of the default and the switch gave +0.1% at 16k. It also changes one `exact.py` hash (wave 1) | Under the 2% bar and not bit-exact |
| 4. Warp-specialised or pipelined `fn_attn_fused_kv8_raw` | Not built. The kernel is 429 ms of the 16k pass (6.1%) and about 4.8% at 64k (600 calls x 2.5 ms); a 5% kernel gain is 0.3% end to end, and the 2% bar would need roughly 40% faster. Two earlier restructurings (paired tiles +15% slower, heads-outer scores 3.2x slower) and the occupancy probes in the wave 4 report (kernel scales almost linearly with CTAs/SM, 4 per SM already) leave no credible route to that | Bounded below the bar by the profile; no kernel written |
| 6. NVFP4 requantised MTP routed experts | Not built. The whole MTP draft chain is 8.7 ms of a 67 ms C=1 round (13%, phase 0), of which the routed experts are a part; halving only their bytes cannot reach 2% net, and requantising the head to 4 bit lowers draft acceptance, which costs verify rows (each about 2.6 ms) | Bounded below the bar by the profile; no loader written |
| 7. Chunkwise WY GDN prefill | Not built. `fn_gdn_fused` is 672 ms of the 16k pass (9.0%); a chunked FP32 form does about 3x the arithmetic of the sequential recurrence, so an SIMT version gains about 2.5x at best (roughly 5% end to end) and a tensor-core version needs a new triangular-solve, decay and state-update kernel, a drift gate against a recurrence that rounds through bf16 in several places, and the existing producer/chain overlap rewritten. Judged a multi-day task that this unattended run did not start | Not attempted in wave 6; built and shipped as patch 0011 in wave 7 (section 8) |

Build notes: each rebuild with `phase0/build_img.sh` took 3 m 40 s to 3 m 55 s, with the same warnings as waves 1-5. Items 5 (scores on tensor cores) is 7.1.

### 7.3 Final production container, before vs after wave 6

Image rebuilt once with `PULL=0 ./scripts/prepare.sh` (patches 0001-0010, `b0112d4e8293`; the previous image is kept as `tensorfold-qwen38:pre-wave6`, `0b8c65016032`) and started with `./start.sh` defaults (so `TF_FLASHNEXT_QSA_TC=0`). "Before" = the section 6 "After, exact default" column (patches 0001-0009).

| Workload | Before (section 6) | After wave 6, default | Note |
| --- | ---: | ---: | --- |
| Decode prose, 1 stream | 55.8 | 55.7 | noise |
| Decode prose, 5 streams (total) | 223.0 | 223.6 | noise |
| Decode code, 1 stream | 48.4 | 48.3 | noise |
| Decode code, 5 streams (total) | 195.0 | 196.3 | noise |
| dec5d, 5 distinct prompts (total) | 123.9 | 123.6-124.0 (3 runs) | noise |
| Prefill ~4k tok (bench_streams) | 2,017 | 1,978 | the same code ran 1,983 in the `tf-e2` default A/B of the same day: session drift, not the patch |
| Prefill ~16k tok (bench_streams) | 2,106 | 2,094 | same |
| Prefill ~63k tok (bench_streams) | not measured in section 6 | 2,104 | exact path; `QSA_TC=1` gave +2.8% in 7.1 |

The default image's behaviour is unchanged by design: patch 0010 only adds a kernel and a switch that is off. `tools/exact.py` and `--pad 3000` PASS with every text and token hash identical to the 0001-0009 image (`diff` of the id/hash columns against `wave4/q/w4m0_exact*.txt`: none), `tools/toolcheck.py` 3/3, `/health` ok. Wave 6 therefore adds one opt-in switch and four recorded negatives; it does not change the default numbers in section 6.

---

## 8. Wave 7: chunkwise (WY) GDN prefill, patch 0011 (2026-11-29, `opt-wave7` in the tf-src checkout)

Phase 4 / item 7, built and shipped as opt-in `TF_FLASHNEXT_GDN_WY=1` (default 0). Kernel `fn_gdn_wy` (`flashnext_gdn_wy.cuh`, in the `flashnext_batch` image), launched in place of `fn_gdn_fused` for a lone stream's pass of 128 rows or more on the whole heads with no prompt-cache mark inside; every other pass (decode, verify, short, marked, lanes, the `_h8` rank halves) keeps the sequential kernel.

### 8.1 How the existing recurrence rounds (what the drift is measured against)

State and arithmetic are fp32 and compiled `--fmad=false`; there is no bf16 in the recurrence itself. bf16 enters at the edges: the conv+silu output of q, k and v is rounded to bf16 (q and k then L2-normalised in fp32), beta = bf16(sigmoid), the readout `o` is rounded to bf16 per element, and the gated norm rounds `y*rinv`, `*norm_w` and `*sigmoid(z)` to bf16 again before the bf16 output. g = exp(-exp(a_log) softplus(a+dt)) stays fp32. So against a double-precision recurrence on the same q/k/v/g/beta (`bench/h8.cu`, 4-8 heads, 3,072 to 16,384 rows, real a_log/dt/conv/norm weights of layers 0, 17 and 40, state warmed over 2,048 rows) the existing kernel's error is its output rounding: mean 1.0e-3 of the row rms (0.18 bf16 ulp), state error 1e-8 to 1e-5 relative.

### 8.2 Drift of the new kernel (same harness, same inputs, 8,192 rows, correlated keys, sigma 3, layer 40)

| Operands per product (A fp32 split hi+lo in bf16; terms) | readout error / row rms vs double (existing kernel: 1.00e-3) | state rel. L2 vs the existing kernel | outputs differing from the existing kernel | kernel time, 8,192 rows (4-producer-warp build; the shipped kernel takes 3.96 ms) |
| --- | ---: | ---: | ---: | ---: |
| all three terms hi*hi, lo*hi, hi*lo (shipped) | 1.00e-3 | 1.0e-5 | 0.64% (one bf16 ulp) | 4.78 ms |
| bf16, one term everywhere | 2.78e-3 | 3.0e-3 | 55% | 4.77 ms |
| fp16, one term everywhere | 1.08e-3 | 3.7e-4 | 15% | 4.99 ms |
| bf16, one term on `q S^T` and `P delta` only | 1.98e-3 | 8.5e-6 | 44% | 7.72 ms (older build) |

One bf16 term is 2.8x the existing noise and fp16 has a range hazard on the state, and neither is measurably faster (the kernel is bound by its non-tensor phases, below), so all products take the three terms. Adversarial inputs (near-identical keys across 4,096 rows, beta near 1, decay near 1, sigma up to 10): readout error equal to the existing kernel's (9.6e-4 to 1.05e-3 both), state 4e-5 to 6e-5 relative to the existing kernel, nothing diverged. Row counts 1, 5, 16, 17, 31, 33, 47, 64, 100, 129, 1,000: all as above (no hang, partial chunks right).

### 8.3 What was built, and the 64-row chunk that did not fit

A CTA may hold 99 KB of shared memory on this part (101,376 bytes opt-in, 48 SMs), so the plan's BT = 64 with fp32 operands does not fit (K, Q, V and Wm alone are 128 KB). `fn_gdn_wy` uses 16-row chunks: per value head, with c the running sum of log g in the chunk, `(I + A) Z = [beta v | beta gamma k]` by fp32 forward substitution (A[j][l] = beta_j e^(c_j-c_l) k_j.k_l), `delta = Um - Wm S^T`, `y = gamma q S^T + P delta` (P[j][l] = e^(c_j-c_l) q_j.k_l), `S' = gamma_C S + delta^T (e^(c_C-c_l) k_l)`. The decays are exp of differences of the fp32 running sum, the solve is fp32 FMA, the products are `mma m16n8k16` bf16 with fp32 accumulate and hi/lo operand splits. A warp owns 16 value rows of the state in the accumulator layout, so every product reads the state as the A operand and the update writes it back as the C operand; the state never leaves registers. 8 consumer warps run the products and the gated norm, 8 producer warps make the next chunk's conv/silu/norms/gates, A, P and the solve into the second of two buffer sets (named barriers FULL/EMPTY), 90,176 bytes of shared memory, 512 threads, 128 registers, no spills. A plain SIMT version was not built: a chunked fp32 form does about 1.5x the arithmetic of the recurrence, and 15 TFLOP/s of fp32 FMA against the sequential kernel's 5.5 gave an optimistic 2.3x (about 5% end to end), above the 3% stop rule, while the tensor-core form was the one that could clear it with margin.

Kernel time, 3,072 rows (one prompt chunk of one layer), `fn_gdn_fused` 3.59 ms in the same harness (3.09 ms in the phase 0 trace of the real pass):

| Stage | Time | vs the existing |
| --- | ---: | ---: |
| 32-row chunks, one CTA, all phases in turn, 3-term mma | 3.92 ms | 0.92x |
| + L2 prefetch of the next chunk, branch-free loads, fast exp/div in the front and the gated norm | 2.15 ms | 1.67x |
| 16-row chunks, 4 producer + 8 consumer warps, double buffered | 1.83 ms | 1.96x |
| + next chunk's loads in flight during the solve, 8 producer warps | 1.53-1.61 ms | 2.2-2.35x |

Final, shipped kernel against `fn_gdn_fused`: 256 rows 0.155 vs 0.346 ms (2.24x), 1,024 rows 0.548 vs 1.245 (2.27x), 3,072 rows 1.53 vs 3.60 (2.36x), 8,192 rows 3.96 vs 9.44 (2.39x), 16,384 rows 7.86 vs 19.3 (2.46x). Measured mma peak on this part is 5.5 clocks per `m16n8k16` per SM (86 TFLOP/s bf16); the consumers' three-term products are about 60% of that and the rest is latency in the producers' conv/silu, write, solve and the gated norm, which is why fewer terms did not help.

### 8.4 End to end (tf-src build `tf-w1`, same binary with the switch off and on, `wl.py`, same seeds, then the rebuilt image)

| Measurement | Switch off | `TF_FLASHNEXT_GDN_WY=1` | Gain |
| --- | ---: | ---: | ---: |
| Prefill 16k, dev binary, seeds 11-15 | 2,083 / 2,136 / 2,157 / 2,173 / 2,174 | 2,177 / 2,230 / 2,253 / 2,318 / 2,316 | +5.3% (means) |
| Prefill 4k, dev binary, seeds 21-23 | 2,170 / 2,183 / 2,189 | 2,231 / 2,245 / 2,253 | +2.8% |
| Prefill 64k, dev binary, seeds 31-32 | 2,130 / 2,143 | 2,223 / 2,234 | +4.3% |
| Prefill 16k, final image, seeds 11-13 | 2,186 / 2,195 / 2,208 | 2,334 / 2,342 / 2,330 | +6.6% |
| Prefill 64k, final image, seeds 31-32 | 2,073 / 2,112 | 2,243 / 2,264 | +7.0% |
| `bench_streams` prefill 4k / 16k / 63k, final image, `--reps 1` | 1,969 / 2,097 / 2,105 | 2,086 / 2,209 / 2,177 | +5.9% / +5.3% / +3.4% |
| `bench_streams` decode prose 1 / 5, code 1 / 5 | 55.9 / 221.5 / 48.1 / 196.0 | 55.7 / 223.4 / 48.1 / 196.7 | noise (decode never uses the kernel) |

The phase 0 profile said GDN was 9.0% of the 16k pass (672 ms) and capped the gain at +9.9%; the measured gain is 55% to 65% of that cap; from the kernel ratio the 36 layers' recurrence went from about 672 ms to about 280 ms at 16k.

### 8.5 Gates

- Switch off: `exact.py`, `exact.py --pad 3000` and the 8 + 4 long-prompt replies are identical to the wave 6 image's (hash columns `diff` clean, `qcmp` 8/8 and 4/4), on the dev binary and on the rebuilt image.
- Switch on: `exact.py` PASS (draft and concurrency self-consistency; its prompts are under 128 rows, so the hashes equal the exact path's), `exact.py --pad 3000` PASS (the 3,000-token prompts do take the kernel; the hashes also equal the exact path's), `toolcheck.py` 3/3, on the dev binary and on the rebuilt image.
- Reply quality, greedy, against the exact path: 4k/16k prompts (`wave4/q.py`) 3 of 8 identical (docs4k-sum diverges at word 30 of 92, docs4k-q 41/90, docs16k-sum 50/94, docs16k-q 71/89, code16k 10/53; code4k and both needles identical and every needle right); 76k-token prompts (`wave6/q64.py`: three needles at 20/55/90% depth and a listing) 4 of 4 identical. The diverging replies read as equivalent answers worded differently (a one-token near-tie flips and the rest follows); with `QSA_TC=1` in wave 6 it was 5 of 8 identical.

### 8.6 Production container

Image rebuilt once with `PULL=0 ./scripts/prepare.sh` (patches 0001-0011, `ce70af7963b6`; the previous image is kept as `tensorfold-qwen38:pre-wave7`, `b0112d4e8293`) and started with `./start.sh` defaults, so `TF_FLASHNEXT_GDN_WY=0`: every hash and reply is the wave 6 image's, and the switch is one `TF_FLASHNEXT_GDN_WY=1 ./start.sh restart` away.
