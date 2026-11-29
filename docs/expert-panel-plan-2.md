# Expert Panel Agreement 2: untried speedups after patches 0001-0011

**Date**: 2026-11-30
**Panel**: Claude Opus 5.5 (CUDA / PTX / microarchitecture seat), Claude Fable 5.2 (inference stack / speculative decoding / scheduling seat, the "Mythos 5.2" seat), Claude Sonnet 5.5 (chair, wrote this file).
**Not on the panel**: Codex 6.2 Astra. No Codex client is installed on this machine, so its seat was filled by the Opus seat. This is a deviation from the request, not a Codex opinion.
**Process**: round 1, each seat proposed untried ideas from the existing nsys traces (`~/.cache/tensorfold-qwen38/phase0/prof/w4d1m0_*.sqlite`) and the tf-src source; round 2, each critiqued the other's list and voted a joint ranking. The two rankings agreed on the set and nearly on the order. No GPU benchmarks were run during the discussion: every gain below is a bound from the traces, not a measurement.

## 1. What changed in the diagnosis

Earlier waves looked for faster kernels. Both seats now agree the remaining exact headroom is **GPU idle time on the host side**, mostly one cause the first plan never named: the 26.8 GiB n-gram (PLE) table is read from NVMe through the page cache on the critical path (about 24 GiB of page cache against a 26.8 GiB table, so it cannot stay resident).

| Workload | GPU idle | Dominant cause |
| --- | ---: | --- |
| Prefill 16k | 9.5% of wall (735 of 7,775 ms) | 550 ms host-only gaps before each chunk, 127 ms wait for chunk 1's PLE upload |
| dec5d (5 distinct prompts) | 8.1% | 719 ms mid-pass wait for the PLE upload after layer 0 (avg 7.08 ms x 102 rounds) |
| C=1 decode | 8.5% | 4.8 ms/round host gap between `fn_row_best` and `tf_embed_rows_bf16_copies` (about 7.4%), likely the gather |

One correction recorded during round 2: the CUDA seat first claimed C=1 was 97% GPU-busy and dropped a GPU-resident MTP loop (at most 1.2%); re-measured, the idle share is 8.5%, but its location (before the verify pass) points at the n-gram gather, not at the MTP loop. The MTP-loop idea stays dropped.

Measurement trap: page-cache state alone moves a prefill by 3-7% (14 ms of gaps warm against 214 ms cold on the same 4k shape). Every prefill A/B in this plan uses never-used prompt seeds.

## 2. Agreed plan (sequential, one GPU, bit-exact items first)

**Step 0: probes, about 2.5 h, config and measurement only.** Each gates later items.
- `TF_FLASHNEXT_CHUNK_SOLO=8192` on the PARALLEL=5 server, fresh seeds. Go at +2% with hashes unchanged. (`docs/astra-overnight.md` records 8,192 as slower on an older build, so expect a likely kill.)
- FP8 block-scaled mma peak line in `wave3/bench/peak.cu`. Go at 150 TFLOP/s or more (gates item 7).
- Draft acceptance with `TF_FLASHNEXT_DRAFT_HEAD=bf16` against `affine4` (gates item 5).
- First-run against repeated-run dec5d gather times plus `fincore` on the table shards: is the decode wait cold NVMe or serial pool wake-ups (gates item 2).
- Per-site GB/s for out_proj, HC down, HC up from the traces (gates item 3).

**Bit-exact items**

| # | Item | Effort | Expected | Go / kill |
| --- | --- | --- | ---: | --- |
| 1 | Prefill n-gram read-ahead off the driver thread: `cuda_ple_ahead.zig:warm` issues one `posix_fadvise(WILLNEED)` per head row synchronously, called from `cuda_lanes.zig:354` before the current chunk launches (about 41 us per hinted row, 120-160 ms gap before each full chunk). Move to a helper thread or the chunk's `Gather` thread. | 3-4 h | +4-7% prefill on fresh prompts | Go: embed gaps under 20 ms. Kill: under +2% at 16k fresh seeds |
| 2 | Decode n-gram gather off the critical path: gather or hint row j when draft token j is drawn, one flattened pool dispatch instead of the per-lane serial loop in `cuda_batch_state.zig`; fold in the C=1 verify graph recapture fix (`cuda_window_graph.zig`, `cuGraphExecUpdate` each round, about 1-1.5% by itself) | 8-10 h | up to +7% C=1, +6% dec5d | Kill: gather explains under half of the 4.8 ms / 6.6 ms gaps, or net under +2% |
| 3 | Bit-exact re-tiling of under-filled decode GEMVs (out_proj 4.35, HC down 4.4, HC up 3.8, router chain 2.0 ms/round), PDL optional (PDL alone is bounded at 0.75%) | 8-12 h | +3-5% C=1 | Only sites under 180 GB/s. Kill: under 1.2 ms/round saved in nsys. Measure after item 2 |
| 4 | Exact two-stage head for sampled top-k: seed from the exact k-th value among the top few hundred first-stage candidates (wave 2's unbuilt follow-up; the opt-in `HEAD2_TOPK` fell back on 37-46% of rows). Add a sampled workload (temperature 1, top_k 20, the server default) to the gates. | 4-8 h | +2-5% on sampled requests | Go: fallback under 2% at top_k 20. Kill: over 10%, or under 2% on sampled C=1 |

**Draft-only change (replies identical)**

| 5 | MTP-layer dense projections BF16 to affine4 (or MXFP8). Only if step 0 shows acceptance moves 1% or less between bf16 and affine4 drafts. `fc_e`/`fc_h` are already Q4, so the BF16 remainder is the head layer's HC mixer and router; the 3.7 ms/round attribution is inferred from call counts. | 5-8 h | +3-4% C=1 at best | Kill: acceptance falls over 2.5%, or net under +2% |

**Opt-in, not bit-exact (shared drift gate: `exact.py`, `--pad 3000` at every pass size, `q.py`/`q64.py` needles, `toolcheck.py`)**

| 6 | `CHUNK_SOLO=8192` as default for lone prefills | measured in step 0 | +2-4% | Ship only if hashes identical |
| 7 | Prompt dense GEMMs on the native MXFP8 block-scaled mma (`kind::mxf8f6f4`, m16n8k32, e4m3 + ue8m0 per 32: the checkpoint's own format, no repack; needs a row-quantization kernel; must run at every pass size) | 12-16 h | +5-7% prefill (bound +11%) | Kill: kernel under 1.35x on 3072x2560x16512, or under +3% end to end, or decode cost over 2% |
| 8 | MoE output slots stored bf16 instead of fp32 (down kernel writes 315 MB per chunk-layer; writeback reads 112.6 KB/row). Must also cover the decode expert-wave path and patch 0006's direct slot write, and needs its own prompt-cache policy key. | 5-8 h | +4-5% prefill | Go at +3% fresh-seed 16k with and without `FP4_TC`. Kill: under 250 ms saved at 16k, or `--pad 3000` fails. Do after 7 |

Order: 0, 1, 2, 3, 4, then 5 (if gated in), 6, 7, 8. Items 1 and 2 share the n-gram path and are done back to back; 3 shares graph code with part of 2.

## 3. Dropped by the panel

GPU-resident MTP loop (at most 1.2%); concurrent CUDA graphs at C=5 (0.7%); two-stage draft head on its own (the draft head is already affine4 at 553 us per step, and drafting needs only an argmax); 3-bit lm_head first stage (under 1%); bf16 GDN decode state (drifts); using the CPU for extra bandwidth (same DRAM); routed-MoE overlap/prefetch tricks (kernels already at 225-235 GB/s); slot-major expert waves (same 225 KB per row of traffic); tail-chunk rule (at most 1.3%).

## 4. Expected result (bounds, not promises)

If the exact items land: prefill +5-10% on fresh prompts, dec5d +4-6%, C=1 about 56 to 59-64 tok/s (the seats differ on the top of this range). Opt-ins 7 and 8 add roughly +9-12% prefill on top. Nothing exact above 10% was found; beyond this, decode needs fewer weight bytes per round or better drafts.

## 5. Governance

Same bar as plan 1: an item under 2% end to end on its target workload, or with more than 2% regression elsewhere in `tools/bench_streams.py`, is not shipped; its measurement is recorded as a negative result. Exact items must keep every `exact.py` hash (also `--pad 3000`) identical to the current image. Patches continue the series at 0012. Nothing is pushed.
