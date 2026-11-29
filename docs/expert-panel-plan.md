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
