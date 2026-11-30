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

## 6. Results (wave 8, 2026-11-30, `opt-wave8` in the tf-src checkout)

Worker run of this plan on the dev build (`tf-src` @ `opt-wave8`, builds `wave8/bin/tf-a1`, served as a test container with the production environment, `PARALLEL=5`). All prefill A/Bs use never-used prompt seeds; every arm of an A/B is a fresh server on the same binary with only the switch changed. Hash baselines are the wave 7 image's (`wave7/final/exact.txt`, `pad.txt`).

### 6.1 Step 0 probes

| Probe | Result | Consequence |
| --- | --- | --- |
| `TF_FLASHNEXT_CHUNK_SOLO=8192` on `PARALLEL=5`, fresh seeds | 16k: 2,082/2,114/2,146 to 2,166/2,220/2,240 tok/s (**+4.5%**); 4k: 2,150/2,156/2,167 to 2,203/2,297/2,234 (**+3.5%**). `exact.py`, `--pad 3000` hashes identical; the 8 + 4 long-prompt replies (`q.py`, `q64.py`) identical (8/8, 4/4) | Go. The scratch for 8,192 rows takes the model line from 75.18 to 77.82 GiB and the prompt cache from 4.4 GiB to 1.2 GiB, and a request arriving during a lone prefill waits up to one 8,192-row pass, so it ships as a documented opt-in (item 6) |
| FP8 block-scaled mma peak (`wave8/bench/peak8.cu`, `kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32`, e4m3 + ue8m0) | **175.2 TFLOP/s** against 87.3 for bf16 `m16n8k16` in the same loop (2.0x) | Passes the 150 gate for item 7 |
| Draft acceptance, `DRAFT_HEAD=bf16` against `affine4` (dec1 x2 + dec5d x2, 3,028 tokens each) | affine4: 1,922 accepted of 3,322 proposed (0.579), 2.748 tokens a round; bf16: 1,946 of 3,260 (0.597), 2.809 tokens a round. bf16 drafts are 2.2% better in yield (and 7% slower in decode, 53.7 against 58.0 tok/s) | Fails the gate (acceptance must move 1% or less): item 5 not built |
| First-run against repeated-run decode, never-used prompts (same greedy tokens, so the same table rows), page cache as left by the server | one stream, first/repeat: 46.4/49.2, 47.7/50.9, 48.4/51.5 tok/s (**-6.0%**, -6.3%, -6.0%); five distinct prompts: 122.8/134.1, 123.1/133.5, 124.8/134.5 (-8.4%, includes the other streams' prefill) | The decode wait is cold-table reads (`fincore`-style `mincore` on the table shards: 15% resident). Warming the table recovers most of it (next row) |
| Same with `TF_FLASHNEXT_TABLE_WARM=1` (26.8 GiB read ahead after load) | one stream first/repeat: 52.1/53.8, 51.5/52.5, 55.8/56.8 (**-3.2%, -1.9%, -1.8%**); five streams still -8%/-6% (not the NVMe: prefill of the five prompts and mapped-page faults) | Wave 8 ships `TABLE_WARM=1`; the rest of the one-stream gap is under 2%, so item 2's draft-time gather is not built |
| Per-site GB/s from `w4d1m0_dec1.sqlite` (weights over kernel time, 48 layers) | out_proj (40,1,8): 95 us, about 170 GB/s; HC down (11,1,8): 41 us, 160-190 GB/s; HC low-rank (20,1,4): 39 us, 167 GB/s; HC up (160,1,1): 33 us, 196 GB/s. The ceiling here is 225-236 GB/s | Only out_proj and HC down are under 180; ideal savings at the ceiling about 1.3 and 0.8 ms a round, see item 3 |

### 6.2 Item 1: shipped, patch 0012 (bit-exact, `TF_FLASHNEXT_WARM_ASYNC`, default on)

`cuda_lanes.zig` `step` hinted the next chunk's n-gram rows (`cuda_ple_ahead.zig:warm`, one `posix_fadvise(WILLNEED)` a row, about 41 us each) on the driver thread before the current chunk launched. `warmAsync` runs it on a helper thread that `step` joins when its pass returns (no borrowed prompt or shard outlives the pass). Same binary, switch off then on, fresh seeds on fresh servers:

| Workload | `WARM_ASYNC=0` | `WARM_ASYNC=1` | Gain |
| --- | --- | --- | ---: |
| Prefill 16k, seeds 121-124 / 131-134 | 2,071 / 2,118 / 2,101 / 2,135 | 2,192 / 2,218 / 2,257 / 2,262 | **+6.0%** (means 2,106 to 2,232) |
| Prefill 4k, seeds 221-223 / 231-232 | 2,169 / 2,163 / 2,113 | 2,184 / 2,191 | +2% |
| Prefill 16k with `TABLE_WARM=1`, seeds 141-144 | - | 2,271 / 2,269 / 2,292 / 2,303 | 2,284 mean, +2.3% over async alone |
| Prefill 4k with `TABLE_WARM=1`, seeds 241-243 | - | 2,272 / 2,220 / 2,272 | 2,255 mean |

Gates: `exact.py` and `exact.py --pad 3000` hashes identical to the wave 7 image's with the switch on, with `TABLE_WARM=1` too; `toolcheck.py` 3/3.

### 6.3 Item 2: not built (probe says the remainder is under 2%)

See 6.1: the decode first-run penalty is cold n-gram reads; `TF_FLASHNEXT_TABLE_WARM=1` (existing, exact) takes the one-stream penalty from 6% to 2%, so a draft-time gather or hint could win at most the remaining 2% at C=1 (and nothing measured at C=5). The C=1 verify graph recapture fix is bounded at 1-1.5% by itself. Both are under the 2% bar. `TABLE_WARM` is shipped instead (config only).

### 6.4 Item 3: not built (sweep flat, bound under the bar)

The bit-exact retiling lever that exists is the 32-column half tile (`TF_QMMF_HALF_BELOW`, same sums; K slices are fixed by the weight shape, so a different split would change the bits). Steady-state decode, fixed prompts, `TABLE_WARM=1`:

| `HALF_BELOW` | dec1 x4 (tok/s) | dec5 x2 | dec5d x3 |
| --- | --- | --- | --- |
| 0 (never half tiles) | 56.8 / 57.8 / 58.2 / 58.1 | 220.0 / 223.4 | 119.1 / 123.6 / 123.2 |
| 96 (default) | 57.6 / 58.9 / 58.7 / 58.7 | 220.5 / 224.8 | 119.8 / 124.1 / 123.9 |
| 400 | 57.1 / 58.7 / 58.7 / 58.9 | 223.0 / 225.1 | 118.5 / 124.1 / 124.3 |
| 1000 | 57.9 / 58.8 / 58.7 / 58.7 | 218.6 / 224.2 | 119.1 / 124.2 / 124.1 |
| 4000 | 57.6 / 58.6 / 58.7 / 58.6 | 221.7 / 224.3 | 120.1 / 123.8 / 123.7 |

Flat (the first iteration of each is warm-up). A new kernel would have to move out_proj and HC down from 160-190 to the 225 GB/s ceiling at bit-identical sums: about 1.3 + 0.8 ms of a roughly 40 ms round at the ideal (5%), with PDL bounded at 0.75%. Not built: the realistic half of the ideal is at the 2% bar and the work is 8-12 h of kernel and dispatch changes.

### 6.5 Item 4: killed (fallback 46% at top_k 20, not under 2%)

Built the seed change: score the y4's best 64 columns exactly and take the threshold from the k-th largest exact value among them (instead of the smallest of the k seeds). `check-differs 0` (still exact), but at temperature 1, top_k 20, top_p 0.95, one stream, `TF_FLASHNEXT_HEAD2_TOPK=1` + `HEAD2_STATS=1`, fallback to the full row fell from **52.1% to 46.6%** at one stream (55.6% for five streams with the old seeds), 20,000 kept columns a row on average (cap 16,384). The cause is the affine4 bound itself: with a flat top-20 the slack `|y4|/256 + c|h|` keeps tens of thousands of columns whatever the threshold, and each flagged row costs a full-head pass. Sampled decode (server defaults, 256 tokens): `HEAD2_TOPK=0` (shipped default) 39.9 / 63.1 / 49.6 / 42.8 tok/s at one stream (mean 48.8) and 101.2 / 106.9 at five streams; `HEAD2_TOPK=1` with the new seeds 42.9 / 37.5 / 43.8 (mean 41.4) at one stream and 73.1 at five streams: slower. The change is reverted, nothing shipped. Sampled streams run at 40-50 tok/s at C=1 and about 105 total at C=5 (greedy 58 and 222): the sampled-workload number for the final table is the `HEAD2_TOPK=0` row.

### 6.6 Item 5: not built (probe)

See 6.1: acceptance moves 2.2% in yield between bf16 and affine4 drafts, over the 1% gate, and quantizing more of the draft head can only lower it.

### 6.7 Item 6: `CHUNK_SOLO=8192`, documented opt-in

Exact (hashes and long replies identical) and +3.5% to +4.5% prefill, but memory and latency costs (6.1). A server with `--parallel 1` already takes 8,192-row passes by default. Left unset in `config.sh`; `TF_FLASHNEXT_CHUNK_SOLO=8192 ./start.sh restart` turns it on.

### 6.8 Item 7: not built (probe passes, build is out of an unattended run's reach)

The FP8 peak probe passes (175 TFLOP/s). From the phase 0 trace of the 16k prefill (`w4d1m0_pre16k.sqlite`) the current prompt tile (`tf_qmmf_prompt_mx_bf16`, GDN `in_proj` N=16,512, K=2,560, 3,072 rows = 260 GFLOP in 3.39 ms) already runs at **76 TFLOP/s, 88% of the 87 TFLOP/s bf16 mma peak**, so the headroom is the 2.0x of the instruction, on the dense MXFP8 kernels' 1.4-1.5 s of a 7.6 s pass at most (`prompt_mx_bf16` 978 ms, `prompt_mx_f32` 395 ms, shared 69 ms, part of `qmmf_kernel` 732 ms): a bound of about +10% before the pieces the plan itself lists: a row-quantization kernel (activations to e4m3 + ue8m0, W8A8, a second numerics change), weights that the engine keeps in its own bf16-fragment packing and would need a second copy in the m16n8k32 layout (a few GB out of the 25.8 GiB left for streams and the prompt cache), and a kernel that must reach 103 TFLOP/s (59% of the FP8 peak, 1.35x the current tile) on 3,072 x 2,560 x 16,512 and run at every pass size. A first kernel prototype alone is more than a day of tuning; the go/kill measurement is not available cheaply, so nothing was built and nothing is claimed. It remains the largest untried prefill item.

### 6.9 Item 8: shipped as opt-in, patch 0013 (`TF_FLASHNEXT_MOE_B16=1`, default off)

What it changes: `tf_nvfp4_tile_down_b16` (the existing down tile with epilogue 3, a plain bf16 store), the MXFP8 shared down's bf16 launches (`tf_qmmf_shared*_mx_b16`, the strided body with `F32=false`), and `fn_hc_writeback_moe_b16` / `fn_hc_writeback_norm_moe_b16` read bf16 slot rows. Passes of 256 rows or more with the W4A16 down tile (`PROMPT_EXPERT_TILE=2`), one rank, an MXFP8 shared down that the strided launch takes, no pockets and nothing kept use bf16 rows; every other pass (decode, verify windows, short passes, the MTP head's block-FP8 experts, `PROMPT_FP4_TC=2`) keeps fp32 rows and its write-back kernels round each slot to bf16 as they read it (`fn_hc_writeback_*_r`), which is the value a bf16 row holds (both stores round to nearest even from the same fp32 sum). The first version used bf16 rows only for 256-row passes and failed `exact.py --pad 3000` (a reply resumed from the prompt cache differs from one prefilled whole, because the two took different slot precisions): that is why every pass rounds. The switch joins the prompt-cache policy key.

Prefill on fresh prompts, same binary (`tf-c2`), a fresh server per arm, a discarded warm-up request first:

| Workload | Switch off | `TF_FLASHNEXT_MOE_B16=1` | Gain |
| --- | --- | --- | ---: |
| 16k, seeds 201-205 / 211-215 | 2,268 / 2,292 / 2,298 / 2,283 / 2,297 | 2,367 / 2,371 / 2,384 / 2,389 / 2,353 | **+3.7%** (means 2,288 to 2,373, 7.0 s to 6.74 s) |
| 4k, seeds 301-303 / 311-313 | 2,275 / 2,266 / 2,255 | 2,389 / 2,389 / 2,324 | +4.5% |
| 64k, seeds 451-452 / 461-462 | 2,190 / 2,237 | 2,285 / 2,334 | +4.3% |
| 16k with `PROMPT_FP4_TC=1`, seeds 410-414 / 420-424 | 2,430 / 2,420 / 2,481 / 2,495 / 2,497 | 2,536 / 2,580 / 2,512 / 2,516 / 2,611 | +3.5% |
| Decode (steady state, fixed prompts) | dec1 58.1-59.1, dec5 219.6-224.1 | dec1 59.3-60.6, dec5 228.1-231.7 | not like-for-like (different replies, different draft acceptance); no decode kernel changed except the write-back's round on read |

Go line (plan): +3% at 16k and 250 ms saved: met (260 ms) with `FP4_TC` off, 3.5% with it on. (A first build that applied bf16 rows only to a subset of passes measured +2.5% at 16k with FP4_TC off and +4.7% with it on; the final build engages every 256-row pass.)

Drift gate (switch on, dev binary): `exact.py` PASS (draft and concurrency self-consistency), `exact.py --pad 3000` PASS, `toolcheck.py` 3/3. Against the exact path: 3 of the 6 `exact.py` hashes differ (prompts 1, 3, 4: the rounding applies to decode too, so even short prompts leave the exact path), `q.py` 4k/16k greedy replies 3 of 8 identical (docs4k-sum diverges at word 13 of 92, docs4k-q 26/90, docs16k-sum 13/94, code4k 65/91, code16k 6/53; docs16k-q, both needles identical, every needle right), `q64.py` 76k replies 4 of 4 identical. Divergences are one-token near-ties flipping, as in waves 6 and 7, but earlier and more often than those two (the rounding touches every token step of every layer, not only prompts). Default off for that reason: the image keeps its hashes.

### 6.10 Final production container, before and after wave 8 (the rebuilt image, `start.sh` defaults, `bench_streams --streams 1,5 --sizes 5000,20000,80000 --reps 1`)

"Before" is the same image with `TF_FLASHNEXT_WARM_ASYNC=0` and `TF_FLASHNEXT_TABLE_WARM=0` (the pre-wave-8 behaviour; the numerics are untouched, so every hash is the wave 7 image's), run in the same session; the wave 7 image's own numbers (`wave7/final/bs_default.txt`) are given for reference. The image was rebuilt once (patches 0001-0013, `7c5c169e55b5`, `tf.patches` label `2d53e041c157`; the wave 7 image is kept as `tensorfold-qwen38:pre-wave8`, `ce70af7963b6`; `start.sh` built it before the first run because the patch set had changed).

| Measurement | wave 7 image | before (switches off) | after (defaults) | after, `MOE_B16=1` (opt-in) |
| --- | ---: | ---: | ---: | ---: |
| decode prose 1 / 5 streams (tok/s) | 55.9 / 221.5 | 55.1 / 223.6 | 56.6 / 223.2 | 58.2 / 232.1 |
| decode code 1 / 5 streams | 48.1 / 196.0 | 48.2 / 196.1 | 49.0 / 196.7 | 46.7 / 192.4 |
| prefill 4k (tok/s) | 1,969 | 1,981 | **2,160** (+9.0%) | 2,252 |
| prefill 16k | 2,097 | 2,079 | **2,260** (+8.7%) | 2,372 |
| prefill 63k | 2,105 | 2,093 | **2,222** (+6.2%) | 2,326 |
| prefill, fresh seeds 16k (`wl.py`, three seeds each) | - | 2,178 / 2,193 / 2,193 | 2,295 / 2,294 / 2,302 (**+5.0%**) | 2,409 / 2,405 / 2,403 |
| prefill, fresh seeds 4k | - | 2,194 / 2,202 / 2,188 | 2,262 / 2,265 / 2,230 (+2.6%) | 2,369 / 2,347 / 2,373 |
| sampled decode (temperature 1, top_k 20, 256 tokens), 1 stream, mean of 4 | - | 44.2 | 45.3 | - |
| sampled decode, 5 streams, mean of 3 | - | 109.6 | 109.0 | - |

Decode rows are within run-to-run noise (the prose and code replies are the same; the `MOE_B16` column's decode text differs, so its decode figures are not like-for-like, and its code 1-stream figure is 4.7% lower for that reason, not a kernel). The "before" and "after" prefill gains are partly the n-gram table being resident (TABLE_WARM) and partly the helper thread (patch 0012); in the dev A/B (6.2) the thread alone was +6.0% at 16k on fresh prompts, the table warm-up another +2.3%.

Gates on the final image with defaults: `exact.py` PASS and its six hashes identical to the wave 7 image's; `exact.py --pad 3000` PASS, hashes identical; `toolcheck.py` 3/3. With `MOE_B16=1`: `exact.py` and `--pad 3000` PASS (self-consistency), `toolcheck.py` 3/3, hashes differ as described in 6.9.

### 6.11 Summary of wave 8

| Item | Outcome |
| --- | --- |
| 0 probes | `CHUNK_SOLO=8192` +4.5% / +3.5% and exact; FP8 mma peak 175 TFLOP/s (pass); acceptance moves 2.2% (fail); decode first-run penalty is cold n-gram reads (6%, down to 2% with the table warm-up) |
| 1 prefill read-ahead off the driver thread | **Shipped**, patch 0012, exact, default on: +6.0% prefill at 16k on fresh prompts |
| (2) table warm-up | **Shipped** as config (`TABLE_WARM=1`, exact): +2.3% prefill, first-run decode penalty 6% to 2%; item 2's draft-time gather not built (remainder under 2%) |
| 3 decode GEMV retiling | Not built: `HALF_BELOW` sweep flat, ideal bound 5%, realistic under the bar |
| 4 sampled two-stage head | Killed: fallback 46% at top_k 20 (52% before the seed change), sampled decode slower with it on |
| 5 MTP-layer 4-bit | Not built (acceptance gate failed) |
| 6 `CHUNK_SOLO=8192` | Exact; documented opt-in (costs 2.6 GiB of the prompt cache and a longer wait for a request that arrives during a lone prefill) |
| 7 FP8 block-scaled prompt GEMM | Not built (a day-scale kernel; bound about +10%) |
| 8 bf16 MoE slots | **Shipped as opt-in**, patch 0013 (`MOE_B16=1`): +3.7% to +5.0% prefill, not bit-exact |

Needs the owner's decision: whether `TF_FLASHNEXT_TABLE_WARM=1` (now default: 26.8 GiB of reclaimable page cache, `free` shows about 1 GiB free) is acceptable beside the other containers; whether to enable `CHUNK_SOLO=8192` and `MOE_B16=1`.
