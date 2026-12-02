# Changelog

Newest first. This recipe serves one DGX Spark. The image is `tensorfold-qwen38:v1.3.8-fb00ac3`, built by
`scripts/prepare.sh` from TensorFold v1.3.8 (`fb00ac31`) plus `patches/` (0002 to 0015).

## Unreleased

**2026-12-02: TensorFold v1.3.7 to v1.3.8 (`fb00ac31`): same replies, all 14 patches (`0002`–`0015`) still apply.**
- `TF_REF`, the release archive (`libtfgrammar.so`, SHA-256 `908d5444…`, the release's own `.sha256`) and the image tag (`tensorfold-qwen38:v1.3.8-fb00ac3`)
  move to v1.3.8. Zig 0.17.0 and FFmpeg 9.0.2 are unchanged. Flash Next on CUDA still has no YaRN, no fp8 KV, no video path, and none of `0006`–`0015` were upstreamed, so all 14 patches (`0002`–`0015`) remain active.
- 9 of the 14 patches (`0002`–`0006`, `0009`–`0011`, `0013`) apply unchanged with zero offset on `fb00ac31`. `0007` adds `= null` default to `Engine.head2` for v1.3.8's struct-default engine init guard; `0008` drops `experts_tile.mode` (removed upstream) and keeps `const std = @import("std")` for `fp4Mode`/`fp4Env`; `0012` and `0014` refresh context to zero offset; `0015` updates `environment_flashnext_test.zig`'s strict-env counts (`69` settings: `47` switches, `13` integers, `3` reals, `6` structured) alongside v1.3.8's 5 new `TF_FLASHNEXT_*` sampling settings.
- Full default-recipe check on v1.3.8 + `0002`–`0015` (2026-12-02, one Spark, `./start.sh restart` defaults: `VISION=1`, `CONTEXT=262144`, `PARALLEL=5`, `fp8` KV, `VIDEO=0`, patches `4c214d959835`): `zig build test-cuda-host` (0 failed), `zig build compile-cuda-tests`, `zig build check-native-cuda-host`, full `scripts/prepare.sh` image build (`fatbins native video`), `scripts/harden.sh` boot gate, load in 60.5 s with window self-check (1,176/1,176 widths 1–48), `exact.py` (538 drafts accepted, every reply hash bit-identical to v1.3.7), `exact.py --pad 3000` (555 drafts accepted, every reply hash bit-identical to v1.3.7), `toolcheck.py` 3/3, `visioncheck.py` OK, `prompt_reuse.py 30000` (cold 31,557 tokens in 11.39 s, follow-ups worst 99.3% in 0.32–0.33 s), 200k `needle.py` (199,730 tokens, needle at 60%, prefill **81.02 s**, found yes), `context_boundary.py --context 262144` (16 checks), and full `bench_streams.py` (prose 1..5: **62.2 / 121.0 / 172.5 / 218.6 / 253.9** tok/s; code 1..5: **53.4 / 102.9 / 148.1 / 188.9 / 224.8** tok/s; prefill 4k/8k/16k/31k/63k/126k: **2,750 / 2,912 / 2,947 / 2,906 / 2,830 / 2,699** tok/s), all passing.

**2026-12-01: Rebase `main`'s patches `0006`–`0013` and `CHECKPOINT=int4` refusal onto TensorFold v1.3.7 (`b3366549`) alongside Spark stack (`0014`–`0015`).**
- All eight newly landed optimization patches from `main` (`0006` HC upmix + strided shared down, `0007` exact two-stage verify `lm_head`, `0008` opt-in W4A4 FP4 TC MoE, `0009` raw-fp8 prompt attention with native `sm_121a` `e4m3x2->bf16x2`, `0010` opt-in tensor-core QSA scores, `0011` opt-in WY DeltaNet prefill, `0012` async PLE hints + `TF_FLASHNEXT_TABLE_WARM=1`, `0013` opt-in bf16 MoE slots) are rebased cleanly onto TensorFold `v1.3.7` (zero offset; `0007` composes with `v1.3.7`'s batched `cuda_draw_batch.drawsMany`; `0006`/`0013` rename `TF_SHARED_DOWN_MX*`'s macro param so `v1.3.7`'s PDL scanner stays clean).
- Our Spark optimization patches (`0014` grouped MXFP8 shared_expert gate+up + strided `prompt_mx`, deduplicated against `0006`/`0013`; `0015` BF16 scale-folded NVFP4 prompt experts `TF_FLASHNEXT_PROMPT_EXPERT_FAST=1`, `TF_FLASHNEXT_PDL=1`, and strict `environment.zig` registration for all 14 new `TF_FLASHNEXT_*` settings) layer cleanly on top.
- `start.sh` carries `main`'s `CHECKPOINT=int4` refusal (#98, updated for TensorFold 1.3.7) and `tools/test_int4_refused.py`.
- Full default-recipe check on merged `v1.3.7` + `0002`–`0015` (2026-12-01, one Spark, `./start.sh restart` defaults: `VISION=1`, `CONTEXT=262144`, `PARALLEL=5`, `fp8` KV, `VIDEO=0`, patches `465eca687dee`): `zig build test-cuda-host` (524/524 steps, 0 failed), `zig build compile-cuda-tests`, full `scripts/prepare.sh` image build (`fatbins native video`), `scripts/harden.sh` boot gate, window self-check (1,176/1,176 widths 1–48), `exact.py` (538 drafts accepted, every reply hash bit-identical to pre-merge `v1.3.7`), `exact.py --pad 3000` (555 drafts accepted, every reply hash bit-identical to pre-merge `v1.3.7`), `toolcheck.py` 3/3, `visioncheck.py` OK, `prompt_reuse.py 30000` (cold 31,557 tokens in 11.37 s, follow-ups worst 99.3% in 0.32–0.35 s), 200k `needle.py` (199,730 tokens, needle at 60%, prefill **80.98 s**, found yes), `context_boundary.py --context 262144` (16 checks), and full `bench_streams.py` (prose 1..5: **62.2 / 121.2 / 172.3 / 218.2 / 253.1** tok/s; code 1..5: **53.3 / 102.9 / 147.8 / 188.5 / 224.6** tok/s; prefill 4k/8k/16k/31k/63k/126k: **2,733 / 2,913 / 2,961 / 2,911 / 2,835 / 2,705** tok/s), all passing.

**2026-11-28: TensorFold v1.3.6 to v1.3.7 (`b3366549`, 355 commits): upstream fixes `TF_FLASHNEXT_PREFILL_MTP_LEAN` (#5358 / #5332), patch `0006` retired.**
- `TF_REF`, the release archive (`libtfgrammar.so`, SHA-256 `9487e83d…`, the release's own `.sha256`) and the image tag (`tensorfold-qwen38:v1.3.7-b336654`)
  move to v1.3.7. Zig 0.17.0 and FFmpeg 9.0.2 are unchanged. Flash Next on CUDA still has no YaRN.
- `0006-flashnext-prefill-mtp-lean-fix` is retired: TensorFold v1.3.7 fixes `TF_FLASHNEXT_PREFILL_MTP_LEAN=1` upstream (#5358, closing
  ashhart/TensorFold#5332) via `plan.prefillPiece(s.cap)`, so lean prefill pieces fit the MTP scratch without a local patch.
- `TF_FLASHNEXT_SHARED_DRAFTS` is removed from `scripts/config.sh`: v1.3.7 (#5265) makes greedy drafts beside another open stream use
  `TF_FLASHNEXT_CONFIDENCE` directly and retired the switch upstream.
- `0002`, `0003` and `0005` apply as they were (`0003` refreshed to zero offset). `0004` rebases its `loadPromptMx` call beside v1.3.7's
  `currentSmCount(d)` (#5221) and renames `TF_PROMPT_MX`'s macro parameter so it does not collide with v1.3.7's PDL launch scanner (#5381).
  `0007` rebases onto `tf_qmmf_many*` (#3131), keeps `qmmf_group.Kind`'s existing indices intact (putting `.mxfp8`/`.mxfp8_half` at the end),
  and guards `hooks.prompt` for host-test mocks. `0008` guards `forms.expert_fast` for host-test mocks and updates `environment_flashnext_test.zig`'s
  switch count for `TF_FLASHNEXT_PDL` and `TF_FLASHNEXT_PROMPT_EXPERT_FAST`.
- 6-arm per-knob A/B on `v1.3.7` (`VISION=1`, `CONTEXT=262144`, `PARALLEL=5`, `fp8` KV, `WINDOW_CHECK=0` during A/B, fresh server per arm, `bench_streams.py --streams 1,2,4,5 --sizes 5000,20000,40000 --reps 3`, with cool `base_1` and warm `base_2` baselines flanking the runs to bound thermal drift to 0.6–0.8%):
  - `base_1` (`0/0/0`): prose 1/2/4/5 `58.4 / 112.6 / 202.0 / 233.7`, code `49.5 / 94.8 / 172.9 / 205.2`, prefill 4k/16k/31k `2,607 / 2,633 / 2,672` tok/s.
  - `PDL=1` only: prose `58.1 / 112.5 / 201.7 / 233.0`, code `49.2 / 94.6 / 172.3 / 204.5`, prefill `2,589 / 2,635 / 2,657`.
  - `FUSED_SPLIT=1` only: prose `58.1 / 112.4 / 202.1 / 235.0`, code `49.5 / 94.6 / 173.0 / 205.8`, prefill `2,583 / 2,633 / 2,653`.
  - `ATTN_LANES=1` only: prose `57.8 / 112.6 / 203.5 / 233.3`, code `47.9 / 92.9 / 172.5 / 208.8`, prefill `2,592 / 2,621 / 2,650`.
  - All three ON (`1/1/1`, recipe default): prose `58.2 / 113.2 / 206.1 / 240.1`, code `49.5 / 95.5 / 176.4 / 211.6`, prefill `2,584 / 2,619 / 2,653`.
  - `base_2` (`0/0/0`, warm repeat): prose `57.9 / 111.9 / 200.7 / 232.2`, code `49.1 / 94.0 / 171.9 / 203.9`, prefill `2,587 / 2,626 / 2,653`.
  - All three together are super-additive at high concurrency (+3.4% prose / +3.8% code at 5 streams vs warm `base_2`, +2.7% / +3.1% even vs cool `base_1`, prefill level within 0.3%), so all three stay on (`=1`) in `scripts/config.sh`.
- Full default-recipe check on v1.3.7 (2026-11-30, one Spark, `./start.sh restart` defaults: `VISION=1`, `CONTEXT=262144`, `PARALLEL=5`, `fp8` KV, `VIDEO=0`, `PREFILL_MTP_LEAN=1`, `WINDOW_CHECK=1`, `ATTN_LANES=1`, `FUSED_SPLIT=1`, `PDL=1`, `PROMPT_MX128=640`, `PROMPT_EXPERT_FAST=1`, `CHUNK_SOLO=4096`): `zig build test-cuda-host` (524/524 steps, 0 failed), `compile-cuda-tests`, full `scripts/prepare.sh` image build (`fatbins native video`), `scripts/harden.sh` boot gate, load in 59.4 s with window self-check (1,176/1,176 widths 1–48), `exact.py` (538 drafts accepted), `exact.py --pad 3000` (555 drafts accepted, proving `PREFILL_MTP_LEAN=1` past 3k tokens), `toolcheck.py` 3/3, `visioncheck.py` OK, `prompt_reuse.py 30000` (cold 31,557 tokens in 12.22 s, follow-ups worst 99.3% in 0.33–0.34 s), 200k `needle.py` (199,730 tokens, needle at 60%, prefill 85.22 s, found yes), `context_boundary.py --context 262144` (16 checks), and full `bench_streams.py` (prose 1..5: `58.1 / 113.0 / 162.0 / 205.5 / 239.5` tok/s; code 1..5: `49.4 / 95.5 / 137.8 / 176.4 / 210.9` tok/s; prefill 4k/8k/16k/31k/63k/126k: `2,645 / 2,650 / 2,678 / 2,666 / 2,615 / 2,522` tok/s), all passing.

**2026-11-27: TensorFold v1.3.5 to v1.3.6 (`f56b1420`, 511 commits): the same speed and the same replies; its two new Flash Next opt-ins stay off.**
- `TF_REF`, the release archive (`libtfgrammar.so`, SHA-256 `7f979048…`, the release's own `.sha256`) and the image tag (`tensorfold-qwen38:v1.3.6-f56b142`)
  move to v1.3.6. Zig 0.17.0 and FFmpeg 9.0.2 are unchanged. Flash Next on CUDA still has no YaRN.
- `0002`, `0004` and `0005` apply as they were. `0003` met upstream's cache-only prompt step (#4529): the attention rows' rope and cache writes moved
  out of `attnRows` into `cuda_batch_cache.zig`, so `0003`'s fp8 cache writes move there with them (`attnRows` keeps its fp8 reads), and the new
  lean-prefill host test's kernel stand-in gets the fp8 entry points and a bf16 sequence.
- New for Flash Next on CUDA in v1.3.6, and what the recipe does with it:
  - `TF_FLASHNEXT_GRAPH_TAIL=1` (opt-in upstream, #4544): a lone drafted window's rollback copies and greedy best-row pick run inside its captured
    graph, the same bits. Level here (1s greedy 54.5 against 54.2 tok/s, copy 392.1 against 393.1), so off.
  - `TF_FLASHNEXT_PREFILL_MTP_LEAN=1` (opt-in upstream, #4529, which still lists device checks as to do): the MTP head's prompt step keeps only its
    caches. Here it answers `CudaFailed` (`cuMemsetD8Async`: invalid argument) on prompts over about 1,400 tokens at 1 stream and about 900 at 5
    (where a later request can also hit an illegal address and end the server), with fp8 KV and with bf16 KV alike, so off. `exact.py`'s short
    prompts pass with it. An unpatched v1.3.6 build with no `TF_FLASHNEXT_*` settings fails the same way, so it is upstream's: reported as
    ashhart/TensorFold#5332 (its MTP head's `part` scratch looks sized for 256-row pieces while the lean path runs up to 3,072).
  - TFQ3 (#4986) needs a checkpoint re-quantized to TensorFold's `.tffpw` records; NVIDIA's FP4 export has none, so nothing changes here.
- A/B on one Spark, one fresh server per arm, interleaved twice (v1.3.6, v1.3.5, + graph tail, + lean prefill, + both), the 2026-11-26 entry's bench:
  - v1.3.6 against v1.3.5, second pass 1s greedy / 1s sampled / 5s greedy / 5s sampled: 54.2 / 57.5 / 156.6 / 154.6 tok/s against 54.2 / 57.4 /
    156.2 / 153.9. Copy 393.1 against 391.4. Prefill 4k / 8k / 16k / 31k / 63k / 126k: 2,386 / 2,496 / 2,528 / 2,532 / 2,490 / 2,385 tok/s against
    2,388 / 2,474 / 2,514 / 2,517 / 2,479 / 2,380.
  - `exact.py` on all ten servers: every output byte-identical to v1.3.5's (and to the 2026-11-26 run's), and every decode and copy reply the same
    on every server.
- Checked on v1.3.6: `zig build test-cuda-host` (510/510 steps, 9,818 tests passed, 52 skipped), `compile-cuda-tests`, `exact.py` on all ten
  servers, then with the final defaults `exact.py --pad 3000`, `toolcheck.py` 3/3, `visioncheck.py`, `prompt_reuse.py 30000`
  (worst 99.3%) and `scripts/harden.sh`'s boot gate, all passing. Not yet re-run: the needle and `context_boundary.py`.

**2026-11-26: TensorFold v1.3.4 to v1.3.5 (`02b324ae`, 955 commits), and its boot-checked copy window on: a lone stream copying text 25% faster, the same replies.**
- `TF_REF`, the release archive (`libtfgrammar.so`, SHA-256 `9223b9fd…`, the release's own `.sha256`) and the image tag (`tensorfold-qwen38:v1.3.5-02b324a`)
  move to v1.3.5. Zig 0.17.0 and FFmpeg 9.0.2 are unchanged.
- `0002` applies as it was. `0003` met upstream's draft buffers sized by the load's window rows (`Layout.rows`, #4801) in `cuda_mtp_draft.zig`: its
  `initKv` and `initPartsKv` keep the fp8 head cache and take upstream's `@max(rows, l.rows)`; in `cuda_prompt.zig` its `kv` field sits beside the new
  `widths`. `0004`'s `mx_min_n` form sits beside `readout_fused`, now `true` by default, and the new `TF_FLASHNEXT_GDN_CHAIN_TPR` in the disk-policy
  test. `0005`'s two video errors follow the new `NoVisionTower` message.
- New for Flash Next on CUDA in v1.3.5, and what the recipe does with it:
  - `TF_FLASHNEXT_WINDOW_CHECK=1` (opt-in upstream, #4075): a boot self-check proves which verify widths score byte-equal to one-token steps and
    grows a lone stream's copy window from 32 rows up to 48. With fp8 KV it proved all 1,176 rows of widths 1 to 48. **`config.sh` turns it on.**
    It costs about 15 s at load (60.3 s against 45.5 s) and 0.02 GiB a stream (the prompt cache 4.1 to 3.9 GiB).
  - `TF_FLASHNEXT_WINDOW_GRAPH_PARITY=1` (#4492) and `TF_FLASHNEXT_GDN_CHAIN_TPR=1` (#4484), opt-in upstream with the same bits: level here, so off.
  - The fused read-out is now TensorFold's default (#4799); `config.sh` already set it. On by default: a non-final prompt chunk skips the last
    layer's MLP (#4885), the MTP draft rows' best value and log-sum-exp run over 32 one-warp blocks (#4632), and the pass scratch has room for the MTP
    head's rows, so a 128 to 1,023-token prompt with drafts on no longer writes past it (#4801).
- A/B on one Spark, one fresh server per arm, interleaved twice (v1.3.5, v1.3.4, + window check, + graph parity, + chain TPR). Decode: five distinct
  prompts, 256 tokens, one stream in turn (median) and five at once (sum), greedy and seeded sampled, two passes a server. Copy: one stream repeats
  a ~1,900-token text, greedy, 768 tokens. This bench's decode figures are not comparable with the 2026-11-23 entry's.
  - v1.3.5 against v1.3.4, second pass 1s greedy / 1s sampled / 5s greedy / 5s sampled: 54.7 / 57.5 / 158.2 / 154.6 tok/s against 54.3 / 57.3 /
    157.4 / 154.6 (first pass within 0.5% too). Copy 314.1 against 314.3. Prefill 4k / 8k / 16k / 31k / 63k / 126k: 2,388 / 2,488 / 2,527 / 2,532 /
    2,485 / 2,379 tok/s against 2,385 / 2,482 / 2,506 / 2,518 / 2,480 / 2,381.
  - The window check: copy 392.5 tok/s (+25%); decode within 1% (5s 156.8 / 153.6 second pass, two servers each).
  - Graph parity: copy 314.9, decode level. Chain TPR: copy 313.6, decode level.
  - `exact.py` on all ten servers: every output byte-identical to v1.3.4's (and to the 2026-11-23 run's), and every decode and copy reply the same
    on every server.
- Checked on v1.3.5: `zig build test-cuda-host` (497/497 steps, 9,477 tests passed, 51 skipped), `compile-cuda-tests`, `exact.py` on all ten
  servers, then with the final defaults `exact.py --pad 3000`, `toolcheck.py` 3/3, `visioncheck.py`, `prompt_reuse.py 30000` (worst 99.3%) and
  `scripts/harden.sh`'s boot gate. Not yet re-run: the needle and `context_boundary.py`.

**2026-11-23: TensorFold v1.3.2 to v1.3.4 (`12ebd414`, 990 commits), patch `0001` retired, and the pooled n-gram gather on: 5-stream decode up to 4.7% faster, the same replies.**
- `TF_REF`, the release archive (`libtfgrammar.so`, SHA-256 `02566a52…`, the release's own `.sha256`) and the image tag (`tensorfold-qwen38:v1.3.4-12ebd41`)
  move to v1.3.4. Zig 0.17.0 and FFmpeg 9.0.2 are unchanged.
- `0001-vision-nvidia-fp4-tower` is gone: TensorFold v1.3.3 decodes ModelOpt's MXFP8 and NVFP4 vision linears to bf16 at load itself (#3727), the same
  arithmetic with the code rearranged, so the patch no longer applies and isn't needed.
- `0002` and `0004` apply as they were. `0003` met v1.3.3's image resume (`Vision.state` now takes the row a resumed prompt starts from) and v1.3.4's
  warm turns in `cuda_lanes.zig` (the kept-state restore moved into `snaps.resumeKept`); its MTP head cache calls (`initKv`, `initPartsKv`) and
  `prep8` field go on the new lines. `0005`'s `prepareVideo` sits beside the new `state`. The only changed +/- line is `0003`'s `state`, which passes
  the new `from` argument.
- New for Flash Next on CUDA in v1.3.3 and v1.3.4, and what the recipe does with it:
  - `TF_FLASHNEXT_GATHER_EARLY=1` (opt-in upstream, #4009): a shared decode round gathers every stream's n-gram rows in one pooled read.
    **`config.sh` turns it on.**
  - `TF_FLASHNEXT_FUSED_SPLIT=1` (opt-in upstream, #3475): split-K decode projections of 2,048 columns or more on the fused form, the same bits.
    Within noise here (+0.4% at most), so it stays off.
  - The 4-bit draft head is now TensorFold's default (#3477); `config.sh` already set `TF_FLASHNEXT_DRAFT_HEAD=affine4`.
  - On by default, not measured by this A/B: warm turns (#3219: after a chat reply a background pass prefills it, so the next turn resumes past it),
    and long prompts beside running replies (#3486: a prompt with more than 32,768 rows left gives replies 0.25 of the time).
- A/B on one Spark, one fresh server per arm, interleaved twice (v1.3.4, v1.3.2, + gather, + fused split, + both; five distinct prompts, 256 tokens,
  two passes a server, the first while the n-gram table is still on disk):
  - v1.3.4 against v1.3.2, first pass 1s greedy / 1s sampled / 5s greedy / 5s sampled: 46.9 / 41.4 / 111.9 / 96.3 tok/s against 46.6 / 41.3 / 111.4 /
    96.4; second pass 48.6 / 44.2 / 114.6 / 104.2 against 48.6 / 44.2 / 114.5 / 104.1. Prefill 4k / 8k / 16k / 31k / 63k / 126k: 2,385 / 2,485 /
    2,516 / 2,522 / 2,487 / 2,380 tok/s against 2,378 / 2,478 / 2,508 / 2,515 / 2,484 / 2,385.
  - The pooled gather, first pass: 5s sampled 100.8 tok/s (+4.7%), 5s greedy 113.3 (+1.3%); second pass +0.3% on both; one stream and prefill level.
  - The fused split: first pass 111.9 / 96.5, second pass 115.0 / 104.3 (0.0 to +0.4%). Both together: 113.6 / 100.8 and 115.3 / 104.8.
  - `exact.py` on all ten servers: every output byte-identical to v1.3.2's, accepted drafts included.
- Checked on v1.3.4: `zig build test-cuda-host` (470/470 steps, 8,576 tests passed, 49 skipped), `compile-cuda-tests`, `exact.py`. Not yet re-run:
  `exact.py --pad 3000`, `toolcheck.py`, `visioncheck.py`, `prompt_reuse.py`, the needle, `context_boundary.py`, `scripts/harden.sh`'s boot gate.

**2026-11-20: TensorFold v1.3.0 to v1.3.2 (`b472b9f8`, 452 commits), and its fused read-out on: prefill about 4% faster, the same replies.**
- `TF_REF`, the release archive (`libtfgrammar.so`, SHA-256 `364ab50d…`, the release's own `.sha256`) and the image tag (`tensorfold-qwen38:v1.3.2-b472b9f`)
  move to v1.3.2. Zig 0.17.0 and FFmpeg 9.0.2 are unchanged.
- `0001`, `0002` and `0005` apply as they were. `0003` and `0004` met upstream's new `TF_FLASHNEXT_READOUT_FUSED` on the same lines: `0003`'s
  `flashnext-kv8` command in `zig/tests/cuda/main.zig` goes after the new `flashnext-readout-fused` one, and `0004`'s `mx_min_n` form (and its disk-policy
  test lines) sits beside the new `readout_fused` form. The only changed +/- line is the env-name list in that test, which now names both.
- New for Flash Next on CUDA in v1.3.1 and v1.3.2, and what the recipe does with it:
  - `TF_FLASHNEXT_READOUT_FUSED=1` (opt-in upstream, #3413): a prompt pass of 768 rows or more runs the BF16 hyper-connection read-out on two fused
    tiles, three launches instead of five, every output byte the same. **`config.sh` turns it on.** This checkpoint's read-out is BF16, so it applies.
  - TensorFold's own default chunk is now 3,072 rows (#3726), what `config.sh` already set; the setting stays, and its comment says so.
  - The CUDA sampler's small-`top_k` fallback sorts only `top_k` candidates (#4099), with the same tokens; not measurable here (sampled decode level).
  - `TF_FLASHNEXT_KV_PAGES` maps its page pool lazily (v1.3.1, #3066). This recipe does not use page-table KV (it keeps fp8 KV and per-stream
    attention lanes), so nothing changes.
  - Also new, not performance: `tensorfold log` reads the request journal, `/metrics` gains `prompt_cache_miss_total{reason}` and
    `tensorfold:open_connections`, `GET /v1/models/{id}`, an SRPT use-after-free fix, and background prefill that keeps the reply's reasoning
    when the client sends it back.
- A/B on one Spark, one fresh server per arm, interleaved (v1.3.2, v1.3.0, v1.3.2 fused, v1.3.2, v1.3.2 fused; five distinct prompts, 256 tokens):
  - v1.3.2 against v1.3.0: decode 1s greedy / 1s sampled / 5s greedy / 5s sampled 47.1 / 41.7 / 111.8 / 96.9 tok/s against 46.8 / 41.5 / 111.4 / 96.5,
    acceptance 54-61% on both. Prefill 4k / 31k / 126k: 2,302 / 2,426 / 2,287 tok/s against 2,303 / 2,423 / 2,289. `exact.py`'s 12 replies byte-identical.
  - The fused read-out: prefill 4k / 8k / 16k / 31k / 63k / 126k 2,384 / 2,479 / 2,511 / 2,520 / 2,482 / 2,377 tok/s against 2,303 / 2,396 / 2,414 /
    2,422 / 2,359 / 2,288 unfused (the mean of both runs of each), +3.5% to +4.0% and +5.2% at 63k (one unfused 63k run was 1.7% low); a 126k
    prompt takes 52.9 s instead of 55.0 s. Decode is level (within 0.5%).
    Same greedy replies with it on and off: `exact.py`, `exact.py --pad 3000`, and cold prompts of 1,652 / 7,347 / 27,011 / 81,997 tokens, two
    questions each.
- Checked on v1.3.2 with the fused read-out on: `zig build test-cuda-host` (438/438 steps, 7,760 tests passed, 50 skipped) and `compile-cuda-tests`,
  `exact.py --pad 3000` and `exact.py`, `toolcheck.py` 3/3, `visioncheck.py`, `prompt_reuse.py 30000`, a 199,730-token needle, `context_boundary.py`,
  `scripts/harden.sh`'s boot gate.

**2026-11-20: TensorFold v1.2.10 to v1.3.0 (`d3d0bf11`, 375 commits). Same five patches, same speed, the same replies.**
- `TF_REF`, the release archive (`libtfgrammar.so`, SHA-256 `718467e0…`, the release's own `.sha256`) and the image tag (`tensorfold-qwen38:v1.3.0-d3d0bf1`)
  move to v1.3.0. Zig 0.17.0 and FFmpeg 9.0.2 are still what upstream pins.
- `0001`, `0002` and `0005` apply as they were. `0003` and `0004` each add a line to `tf-cuda-test`'s usage text, which v1.3.0 moved out of
  `zig/tests/cuda/main.zig` into `main_usage.zig`; the `flashnext-kv8` and `qmmf-prompt-mx` lines go there now. Every other +/- line is unchanged.
- Nothing in v1.3.0 takes over a patch, and every switch, flag and default the recipe relies on is unchanged. New upstream for Flash Next on CUDA: after load
  a mixed shard keeps only the n-gram table's pages in the page cache (about 3 GiB less on the NVFP4 export; not measured here).
- A/B on one Spark (defaults, five distinct prompts, 256 tokens; v1.3.0, v1.2.10, v1.3.0 again): decode 1s greedy / 1s sampled / 5s greedy / 5s sampled
  47.0 / 41.7 / 112.2 / 97.1 tok/s against 46.7 / 41.4 / 111.5 / 97.0 (second pass 48.8 / 44.2 / 114.5 / 103.9 against 48.7 / 44.2 / 114.6 / 104.2),
  acceptance 54-61% on both. Prefill 4k / 31k / 126k: 2,301 / 2,433 / 2,286 tok/s against 2,298 / 2,418 / 2,287.
- Checked on v1.3.0: `zig build test-cuda-host` (431/431 steps, 7,454 tests passed, 40 skipped) and `compile-cuda-tests`, `exact.py --pad 3000` and
  `exact.py` (the 12 replies byte-identical to v1.2.10's), `toolcheck.py` 3/3, `visioncheck.py`, `prompt_reuse.py 30000` (99.3%), a 199,730-token needle
  (95.6 s), `context_boundary.py`, `scripts/harden.sh`'s boot gate.

**2026-11-19: TensorFold v1.2.7 to v1.2.10 (`2a674b55`, 1,008 commits). Same five patches, same speed.**
- `TF_REF`, the release archive (`libtfgrammar.so`, SHA-256 `c335c44f…`) and the image tag (`tensorfold-qwen38:v1.2.10-2a674b5`) move to v1.2.10. Zig 0.17.0
  and FFmpeg 9.0.2 are what v1.2.10 pins too.
- `0001`, `0002` and `0005` apply as they were (`0005` is now a `git diff` with index lines, so later rebases can merge 3-way). `0003` needed a hand merge in
  `families/flashnext/cuda_disk.zig`, where upstream turned the disk tier's `Kept` callbacks into a typed `View` (`blank(c, at)`, `whole(c, st)`): the fp8 guard
  (`error.KvFormat`, `st.kv == .bf16`) moves into the new functions. `0004` had the v1.2.8 conflict again: `loadPromptMx` goes after upstream's
  `sys.environment.read` of `TF_FLASHNEXT_PROMPT_BF16`. Every other +/- line is unchanged.
- Nothing in v1.2.8 to v1.2.10 takes over a patch. Every `TF_FLASHNEXT_*` switch `config.sh` sets is still read, with the same defaults; v1.2.10 now refuses a
  malformed `TF_FLASHNEXT_CHUNK`/`_CHUNK_SOLO` by name. Upstream's batched sampled draws (`TF_FLASHNEXT_BATCH_DRAWS`, on by default) are new.
- A/B on one Spark against the v1.2.7 image (defaults, five distinct prompts, 256 tokens; v1.2.10, v1.2.7, v1.2.10 again): decode 1s greedy / 1s sampled /
  5s greedy / 5s sampled 47.0 / 41.7 / 111.8 / 97.3 tok/s against 47.0 / 41.5 / 111.4 / 95.0 (second pass 48.9 / 44.5 / 114.7 / 103.6 against
  48.8 / 44.1 / 114.3 / 102.2); acceptance 54-61% on both. Prefill 4k / 31k / 126k: 2,298 / 2,413 / 2,287 tok/s against 2,301 / 2,421 / 2,295.
- Checked on v1.2.10: `zig build test-cuda-host` and `compile-cuda-tests`, `exact.py --pad 3000` and `exact.py`, `toolcheck.py` 3/3, `visioncheck.py`,
  `prompt_reuse.py 30000` (99.3%), a 199,730-token needle (95.8 s), `context_boundary.py`, `scripts/harden.sh`'s boot gate.

**2026-11-30: patch 0013: opt-in bf16 MoE slots (`TF_FLASHNEXT_MOE_B16=1`, default off).**
The prompt passes' MoE down kernels write every expert's fp32 output row (315 MB a 3,072-row layer) and the hyper-connection
write-back reads them again. With the switch on, passes of 256 rows or more store those rows in bf16 (the NVFP4 down tile's plain bf16
epilogue, the shared expert's MXFP8 down through the strided bf16 launch, `fn_hc_writeback_*_b16`); smaller passes keep fp32 rows and the
write-back rounds each slot to bf16 as it reads it, so a row's bits do not depend on the pass it lands in and `exact.py`, `--pad 3000`
self-consistency (drafts, concurrency) hold. Prefill on fresh prompts, same binary, switch off then on: 16k 2,288 to 2,373 tok/s (+3.7%, five
seeds each), 4k 2,265 to 2,367 (+4.5%), 64k 2,214 to 2,310 (+4.3%), and on top of `PROMPT_FP4_TC=1` 2,465 to 2,551 (+3.5%); decode untouched.
Not bit-exact (slot rounding in every pass): 3 of 6 `exact.py` replies and 5 of 8 4k/16k greedy replies differ in wording from the exact
path (every needle right, the four 76k replies identical), `toolcheck.py` 3/3. Default off. Measured and not built (plan 2 section 6): the FP8
block-scaled mma prompt GEMM (item 7; peak 175 TFLOP/s measured, the current prompt tile already runs at 76 of the bf16 peak's 87).

**2026-11-30: patch 0012: n-gram read-ahead off the prefill driver thread (`TF_FLASHNEXT_WARM_ASYNC`, default on), `TF_FLASHNEXT_TABLE_WARM` default on, `CHUNK_SOLO` documented (wave 8).**
The page cache cannot hold the 26.8 GiB n-gram table (only 15% of it was resident), and the prompt path hinted the next chunk's rows
with one synchronous `posix_fadvise` per row before launching the current chunk (a 120-160 ms host gap a full chunk). Patch 0012 runs those
hints on a helper thread joined at the end of the step: prefill on fresh prompts, same binary, switch off then on, 16k tokens
2,071/2,118/2,101/2,135 to 2,192/2,218/2,257/2,262 tok/s (+6.0%), 4k tokens 2,169/2,163/2,113 to 2,184/2,191 (+2%). Bit-exact (it is file hints):
`exact.py`, `exact.py --pad 3000` hashes unchanged, `toolcheck.py` 3/3. `TF_FLASHNEXT_TABLE_WARM=1` (an upstream knob, now on) reads the table
into the page cache after load: with it the first-run penalty of a decode on unseen text drops from 6% to 2% at one stream, and prefill
on fresh text gains another 2% (16k: 2,232 to 2,284 tok/s mean); same hashes. `TF_FLASHNEXT_CHUNK_SOLO=8192` (config only, unset by default): +4.5% prefill
at 16k, replies identical to the 3,072-row passes, but 2.6 GiB less prompt cache. Measured and not shipped (plan 2, section 9): the decode-time
draft-token n-gram gather (what is left after the table warm-up is under 2%), re-tiling the decode GEMVs (`TF_QMMF_HALF_BELOW` sweep flat), the sampled
two-stage head (fallback 46% at top_k 20, not under 2%), MTP-layer 4-bit (acceptance moves 2.2%, not 1%).
Final production container (`start.sh` defaults, patches 0001 to 0013, same image with the two switches off as "before"): `bench_streams` prefill 4k/16k/63k 1,981/2,079/2,093 to 2,160/2,260/2,222 tok/s (+9.0%/+8.7%/+6.2%); fresh-seed 16k 2,188 to 2,297 (+5.0%); decode prose 55.1/223.6 to 56.6/223.2 tok/s (1/5 streams), code 48.2/196.1 to 49.0/196.7, sampled decode 44.2/109.6 to 45.3/109.0; `exact.py` and `--pad 3000` hashes identical, `toolcheck.py` 3/3. With `MOE_B16=1`: prefill 2,252/2,372/2,326.

**2026-11-29: patch 0011: opt-in chunkwise (WY) DeltaNet prefill (`TF_FLASHNEXT_GDN_WY=1`, default off).**
The 36 DeltaNet layers' recurrence of prompt passes (128 rows or more, no prompt-cache mark inside) can run chunkwise:
`fn_gdn_wy` takes 16-row chunks in the WY form (fp32 forward substitution and decays, the products on bf16 `mma` with fp32
accumulation and hi/lo operands, the state in registers, producer warps a chunk ahead of the consumer warps; a CTA holds 99 KB of
shared memory here, so 64-row chunks do not fit). It is 2.2-2.5x the sequential `fn_gdn_fused` (3,072 rows 3.60 to 1.53 ms, 16,384 rows
19.3 to 7.9 ms) and is +5.3% to +6.6% prefill at 16k tokens and +3.4% to +7.0% at 64k (`bench_streams` 4k/16k/63k 1,969/2,097/2,105 to
2,086/2,209/2,177 tok/s), decode untouched. Not bit-exact: against a double-precision recurrence the readout error is the existing
kernel's bf16 rounding noise (1.0e-3 of the row rms both), 0.5 to 1.6% of the layer's bf16 outputs flip by one ulp, the state differs
by about 1e-5 (5e-5 on near-identical keys with beta near 1). `exact.py`, `exact.py --pad 3000` and `toolcheck.py` pass with it on;
the 76k-token needles and listing replies are identical to the exact path and 5 of 8 4k/16k greedy replies differ in wording (every
needle right). Default off: the image keeps its hashes and replies.

**2026-11-29: patch 0010: opt-in tensor-core QSA indexer scores (`TF_FLASHNEXT_QSA_TC=1`, default off); four other ideas measured and dropped.**
`fn_qsa_scores_tc` computes the indexer's relu(q . k) head sums with bf16 `mma` and fp32 accumulation, about 3x the SIMT
kernel (3,072 rows at position 60k: 8.4 to 2.5 ms). End to end it is +2.8% prefill at 64k tokens (2,090/2,133 to
2,164/2,192 tok/s) and +0.8% at 16k, decode untouched. It is not bit-exact (another add order, so near-ties at the
top-512 cut can flip): `exact.py` (also `--pad 3000`) and `toolcheck.py` pass and the 64k needle and listing replies are
identical, but 3 of 8 4k/16k greedy replies diverge from the exact path. Default off, so the default image keeps its
hashes. Dropped with measurements (details in [`docs/expert-panel-plan.md`](docs/expert-panel-plan.md) section 7):
`fn_qsa_select` with three radix passes (identical selections, 4 to 25% slower), the MTP head's attention on the fused
path (no change within noise), the shared expert on the prompt MXFP8 tile (`TF_FLASHNEXT_PROMPT_SHARED_MX=1`, +0.1 to
+0.8%). Final production container (`start.sh` defaults, patches 0001 to 0010): decode prose 55.7 and 223.6 tok/s (1 and 5
streams), code 48.3 and 196.3, prefill about 4k/16k/63k 1,978/2,094/2,104 tok/s, i.e. the 0001-0009 numbers within run noise,
with `exact.py` (also `--pad 3000`) hashes identical and `toolcheck.py` 3/3.
+0.8%).
**2026-11-30: `start.sh` refuses `CHECKPOINT=int4`.**
[issue #98](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/issues/98) by
[simo2409](https://github.com/simo2409): TensorFold 1.2.7's Flash Next CUDA engine has no INT4 path (the README says so),
but `start.sh` still accepted `CHECKPOINT=int4` and started a ~122 GiB download, which failed on the pinned azampatti
revision (`14642741`, no longer on Hugging Face) and, on the re-uploaded `main` (`quant_method: gptq`), is refused by the
engine anyway. `start.sh` now stops at once with a message. `scripts/config.sh` and `scripts/prepare.sh` are unchanged,
so running `scripts/prepare.sh` directly with `CHECKPOINT=int4` still downloads. Test: `tools/test_int4_refused.py` (offline).

**2026-11-29: patches 0006 to 0009: faster decode and prefill, same bits by default.**
Four kernel patches on v1.2.7, each behind a switch exported in `scripts/config.sh`: `0006` fuses the hyper-connection
up-projection and mix and writes the shared expert's down in place (`TF_FLASHNEXT_HC_UPMIX`), `0007` a two-stage exact
verify `lm_head` (`TF_FLASHNEXT_HEAD_TWOSTAGE`), `0009` raw-fp8 prompt attention (`TF_FLASHNEXT_ATTN_RAW`); `0008` is an
opt-in W4A4 MoE `gate_up` on `mxf4nvf4` (`TF_FLASHNEXT_PROMPT_FP4_TC=1`, default off, changes numbers). Measured on the
production container against the 0001-0005 image (`start.sh` defaults, `--reps 1`): decode +3 to +7% (prose 52.4 to 55.8
tok/s on one stream, 212.9 to 223.0 on five), prefill +5 to +6% (about 16k tokens 1,984 to 2,106 tok/s); with
`FP4_TC=1` prefill +12 to +14% (2,268 tok/s). `tools/exact.py` (also `--pad 3000`) hashes are identical to the 0001-0005
image by default; `toolcheck.py` 3/3. Method, per-patch table and the full before/after:
[`docs/expert-panel-plan.md`](docs/expert-panel-plan.md).

**2026-11-18: `scripts/harden.sh` (new) cuts the NGC base's unused ballast into its own image tag, opt-in.**
[issue #77](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/issues/77) by
[MimiTechAi](https://github.com/MimiTechAi) reported 28 CRITICAL and 628 HIGH from a scan of the image and brought a
hardening layer. `scripts/harden.sh` takes their cuts that hold on the current image — `linux-libc-dev`, the Nsight
profilers (dpkg packages and the copies under `/usr/local/cuda-*`), Debian's `python3-pip` and `python3-setuptools` with
their vendored `urllib3`/`msgpack` — and their `python3-yaml` restoration, which `apt-get autoremove` otherwise takes and
the container-side checkpoint download needs. It is a separate tag
(`tensorfold-qwen38:<tag>-hardened-<hash>`) built over `$IMAGE`: `prepare.sh`, `start.sh`, `image_hash()` and the
published tag are untouched, and you opt in by pointing `IMAGE` at it. Two of their steps stay off by default because
both trade reproducibility for CVE counts: `APT_UPGRADE=1` runs the `apt-get upgrade`, and `PIP_UPGRADE="urllib3==2.8.0
..."` installs only versions you name — the script pins no versions of its own, and the `26.07-py3` base already carries
none of the jupyter/wandb/flash_attn ballast they purged. `pip` stays in the image (only Debian's copies go; the NGC
`/usr/local/bin/pip` remains). No scanner is installed here, so the counts are the reporter's and unverified against
`v1.2.7-93a2e93`; what the script guarantees instead is a gate — the tag survives only if `tensorfold-native --help` and
`serve --help` still run, the decoders are still where the engine looks, and `yaml, requests, filelock, fsspec, packaging,
huggingface_hub` and `hf` still import for the download path. Run here: the hardened tag built over
`tensorfold-qwen38:v1.2.7-93a2e93` and passed that gate; the image does not shrink (whiteouts, not smaller layers).
Test: `tools/test_harden_recipe.py` (offline).
**2026-11-18: `VIDEO=1` (new, off by default) serves video parts; the image builds `libtfvideo` over a pinned FFmpeg.**
The Flash Next CUDA engine had no video path: `cuda_images.zig` prepared no frames and `vision/qwen_cuda_media.zig`
refused a video token, while the server, the sampler (`zig/src/core/qwen_vl/video.zig`, 2 frames a second, two frames a
group) and the Triton host already had one. `patches/0005-flashnext-cuda-video.patch` is
[chai-md](https://github.com/chai-md)'s [#90](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/pull/90)
re-based onto v1.2.7 by MiaAI-Lab (v1.2.7 added `prep_paged`/`pool_paged` to the tower's fields, so the patch had to be
re-split); it offers the template's `<|video_pad|>` groups and lets the media plan read a group of video rows beside
image rows. `prepare.sh` builds the decoder the way TensorFold does: FFmpeg 9.0.2 — the release its
`tools/zig/build_ffmpeg.sh` pins, fetched and `sha256sum`-checked against that same hash — then `zig build video`, and
installs `libtfvideo.so` in `/opt/tensorfold/libexec/tfvideo`, off every path the server probes, so `VIDEO=0` (the
default) cannot reach FFmpeg at all; `VIDEO=1` puts that directory on the loader's path and passes
`--vision-video-tokens` (it refuses `VIDEO=1` with `VISION=0`). The FFmpeg version and hash join `image_hash()`, and the
image carries FFmpeg's LGPL-2.1 license and the static archives it was linked from. A clip's frame groups count against
the same 50-group, 16,384-row budget as images, so the defaults hold roughly 50 seconds of footage a request. Verified
here: the patch compiles (`zig build check-native-cuda-host`, zig 0.17.0, the real CUDA server without kernels), FFmpeg
9.0.2 and `libtfvideo.so` build on this Spark. Not run here: `scripts/prepare.sh`'s image rebuild and a live video
request (`tools/visioncheck.py` covers images only). Test: `tools/test_video_input.py` (offline).
**2026-11-18: `PDF=1` (new, off by default) serves PDF document parts; the image carries a checksummed PDFium.**
TensorFold v1.2.7 already reads PDF parts in the server (`zig/src/server/pdf.zig`, `pdf_worker.zig`): Anthropic's
`{"type": "document"}`, OpenAI's `file` / `input_file`, and an `image_url` carrying a `data:application/pdf;base64,` URL,
refused unless the server was started with `--vision --vision-pdf`. Two pieces were missing on the recipe side, so
`prepare.sh` now takes `libpdfium.so` out of the pinned pypdfium2 aarch64 wheel (5.14.0, SHA-256 `f1b696e6…`, checked
with `sha256sum -c` before anything reads the wheel, ~8 MB in the image), sets `TENSORFOLD_LIBPDFIUM` to it, and
`start.sh` passes `--vision-pdf` when `PDF=1` (it refuses `PDF=1` with `VISION=0`, which the engine would refuse too).
The pin is part of `image_hash()`, so changing the wheel builds a new image tag; nothing about `PDF=0` reads PDFium, and
the engine's own caps stay in force (32 MiB a document, 16 pages, `TENSORFOLD_MAX_PDF_PAGES` to lower the count, the
pages sharing the request's image budget). Asked for by [joernchen](https://github.com/joernchen) (#88), whose engine
patch v1.2.7 supersedes. Test: `tools/test_pdf_input.py` (offline; runs `start.sh`'s own PDF lines against a stub `die`).
Not run here: `scripts/prepare.sh` (no image rebuild on this box) and a live PDF request.
**2026-11-18: the README says what this build serves: the window and video (#89).** The Configuration table and the
`KV and memory` section still offered `CONTEXT=1048576` with "YaRN factor 4", which `start.sh:39` refuses: the Flash
Next CUDA family of v1.2.7 refuses a scaled rope (`families/flashnext/cuda_config.zig:189`), so 262,144 is the
maximum window here, not a default. The `start.sh` usage header's `CONTEXT=1048576` example is replaced by a shorter
window, and the 1,048,576-token figures stay as the memory arithmetic they are. Reported by [hwstealer](https://github.com/hwstealer) (#89).

The vision section also promised what the CUDA engine does not do. It listed MP4, WebM, MOV and MKV "anything FFmpeg
decodes", up to 4 videos a request and an hour of footage, and quoted a 30-second video timing; the Flash Next family
has no video path (`families/flashnext/cuda_images.zig` prepares no frames, `vision/qwen_cuda_media.zig` refuses a
video token), so a `video_url` part is refused with `content parts must be text or image_url; audio and video inputs
are unsupported`, and no `libtfvideo` is built into the image (`scripts/prepare.sh` builds `fatbins native`). The
section now says that, keeps `MAX_VIDEOS` and `TENSORFOLD_VIDEO_TOKENS` as settings that bind nothing here, and points
at #90 for the patch that would add video. The same paragraph described image decoding as a Python helper with Pillow
and PyAV; on this engine the decode is in the binary, over the pinned libjpeg-turbo and libwebp. Test:
`tools/test_readme_claims.py`, which reads the cap out of `start.sh` and fails when the docs offer a window above it,
promise a YaRN this engine lacks, or describe video input this build refuses.

**2026-11-13: patch `0004`, the MXFP8 prompt tile, ported to v1.2.7: prefill +7 to +9%, a 200k prompt in 95.7 s.**

- `0004-prompt-mxfp8-tile` brings back the v1.1.4 series' relaxed MXFP8 prompt tile (`0006`, with `0015`'s two stages and two blocks an SM): in prompt
  passes, the MXFP8 projections 1,024 columns or wider (DeltaNet and attention inputs, the attention and DeltaNet outputs) run on a 128 x 128 tile that
  folds each 32-input block scale into the weights in bf16 (exact: a power-of-two multiply), so one fp32 mma chain covers K. Calls of 128 rows or fewer
  take a 64 x 64 form of it (new here: the 128 x 128 tile cost 4 to 17 ms of first-token time on short prompts); each output's chain is the same in both,
  so the bytes are. Decode rounds, verify windows and the MTP head keep the exact kernels. `TF_FLASHNEXT_PROMPT_MX128=0` turns it off; the setting is
  part of the disk tier's key.
- Prompt rows are no longer the exact kernels' bits, but within their rounding bound, and a row's bytes do not depend on its chunk, its tile or the
  other rows of its call, so replies stay independent of drafting and of what else runs (`exact.py` passes).
- Not ported from `0006`, `0014`, `0015`: v1.2.7 already has the rest in its own form (the writeback and normalize in one launch, `fn_hc_normalize_cols`,
  `fn_hc_dense_mix8`, the shared expert's down projection straight into its slot, no `y` clear on one rank), and the fused HC2 read-out would save
  about 1%. The drain between prompt chunks and 768-row head pieces were ported and measured at +0.5%, then dropped (the head pieces needed a
  scratch cap they did not have: 1,536-row pieces overran `part` and failed the stream).
- Checked: `tf-cuda-test qmmf-prompt-mx` (new) on the GB10: at the DeltaNet input, attention input, mixer output and a partial-tile shape, the tile's
  fp32 rows are within the FP64 bound (2% of it used), each row's bytes are equal at 1 / 40 / 77 / 128 / 300 / 3,072 rows, five rows off the tile grid,
  and in both forms; bf16 out is the fp32 sum rounded once. At 3,072 rows: 80 to 81 TF against the exact lane's 49 to 59 (1.4x to 1.65x); at 16 to 128
  rows the 64 x 64 form runs as fast as the exact lane. `zig build test-cuda-host` passes (with the disk-key and form tests extended); the image builds;
  served with the defaults: `exact.py --pad 3000` (551 drafts accepted) and `exact.py` (557), `toolcheck.py` 3/3, `visioncheck.py`, `prompt_reuse.py
  30000` (worst 99.3%), `context_boundary.py --context 262144` (16 checks), a 199,730-token needle (prefill 95.7 s against 110.9 s without the patch and
  100.7 s on the v1.1.4 build).
- A/B with `tools/bench_streams.py` (same image, `TF_FLASHNEXT_PROMPT_MX128=0` against the default): prefill at 4k / 31k / 126k tokens 2,151 / 2,266 /
  2,151 against 2,303 / 2,443 / 2,293 tok/s (+7% / +8% / +7%; the three-patch build measured 2,143 / 2,252 / 2,140). Against the v1.1.4 build
  (2,329 / 2,566 / 2,397) prefill is now 1% / 5% / 4% behind. Decode and first-token time are unchanged (5 streams: prose 224.1 / 229.5 tok/s, code
  201.6 / 199.5, TTFT 183 / 184 ms).

**2026-11-12: TensorFold v1.1.4 to v1.2.7 (`93a2e93e`, 3,452 commits). Three patches instead of seventeen.**

- Triage of the v1.1.4 series against v1.2.7: on v1.2.7 only `0001` and `0002` applied; `0003` to `0017` did not. Most of what they did is now
  TensorFold's own code, so they are retired, and `scripts/config.sh` sets v1.2.7's switches for them instead:
  - in v1.2.7 and on by default: sampled streams in the batched head (`0007`, `TF_FLASHNEXT_SAMPLED_HEADS`), GPU top-k candidates of a sampled draw
    (`0008`, `TF_FLASHNEXT_GPU_TOPK`), the n-gram rows of a shared pass's lanes gathered on a thread (`0010`), pending DeltaNet rows (`0012`,
    `TF_FLASHNEXT_KEEP_LATE`), the `pread` n-gram reader (`0013`, `TF_FLASHNEXT_PLE_IO`), the shared expert on a side stream and lane-batched DeltaNet
    (`0016`, `TF_FLASHNEXT_SHARED_SIDE`, `TF_FLASHNEXT_GDN_LANES`) and the running-product stop rule (`0017`, `TF_FLASHNEXT_CONFIDENCE=-0.4`);
  - in v1.2.7 as opt-ins, turned on here: the K32 prompt expert staging TensorFold adapted from our `0014` (`TF_FLASHNEXT_PROMPT_EXPERT_TILE=2`), the
    next chunk's n-gram read-ahead (`TF_FLASHNEXT_WARM_AHEAD=1`), the product rule beside other streams (`TF_FLASHNEXT_SHARED_DRAFTS=0`, which `0017`
    did up to 5 streams), and the 4-bit draft head that `0005` made the default (`TF_FLASHNEXT_DRAFT_HEAD=affine4`);
  - not carried: the round-cost model (`0009`, it was off), the host draw threads (`0011`), the draft-token read-ahead and chunk tail rule (`0013`), and
    the MX128 MXFP8 prompt tile and fused HC2 prompt path (`0006`, `0014`, `0015`; v1.2.7 has its own prompt work). Whether any of these still matters is
    for the v1.2.7 measurement below to show.
- `0003` (`--kv-cache fp8`) rebased onto v1.2.7, with the old `0005` folded in (the fp8 reader's register prefetch and the bf16 MTP head cache). v1.2.7's
  attention gained page tables (`TF_FLASHNEXT_KV_PAGES`), per-rank heads and one-launch lane attention; fp8 rows stay contiguous and one-rank, so
  `--kv-cache fp8` is refused with `--tp`, `--slide`, a captured kernel set or `TF_FLASHNEXT_KV_PAGES`, shared rounds attend lane by lane under it, the
  reused lane buffers (`TF_FLASHNEXT_LANE_PARTS`) and in-pass prompt-cache marks size their rows by the format, and fp8 states stay off the disk tier
  (`--learn-conversations` keeps bf16 states only). `0001` and `0002` are unchanged.
- `libtfgrammar.so` comes from the v1.2.7 release archive (SHA-256 `250b7cd3…`, the release's own `.sha256`). No image of this patch set is published yet,
  so `scripts/prepare.sh` builds it; the v1.1.4 image stays in the registry.
- `TF_FLASHNEXT_CHUNK=3072` is now set in `config.sh` (v1.2.7's default is 1,536; the v1.1.4 build's patch 0006 used 3,072): about 4% faster prefill.
- **API change from v1.2.7:** a nonzero `presence_penalty` or `frequency_penalty` is refused with HTTP 400 for Flash Next (v1.1.4 accepted and ignored them).
- Checked: the three patches apply to v1.2.7 and give the tested tree; `zig build test-cuda-host` passes on it as on stock v1.2.7 (new host tests for the fp8
  state, draft and stream sizes, format refusals on restore and the head-cache rule); the image builds; on the GB10 `tf-cuda-test flashnext-kv8`,
  `flashnext-attn`, `flashnext-pages` and `flashnext-attn-lanes` pass (fp8 reads byte-equal to the bf16 kernels on the dequantized rows; the paged and
  one-launch bf16 paths unchanged). Served, with the defaults (5 x 262,144, fp8 KV, vision on; the engine admits 5 streams of 4.83 GiB): `exact.py --pad 3000`
  (552 drafts accepted), `toolcheck.py` 3/3, `visioncheck.py`, `prompt_reuse.py 30000` (worst 99.3%), a 199,730-token needle (prefill 110.9 s against 100.7 s
  on the v1.1.4 build), `context_boundary.py --context 262144` (16 checks), required / named / Anthropic `any` tool calls and a JSON schema. Not re-run: the
  sampled-exactness check, sparkDash.
- A/B with `tools/bench_streams.py` on the same Spark (greedy, 256 tokens, median of 3), v1.1.4 build against v1.2.7 build at 1,536-row passes: decode prose
  57.8 / 133.4 / 167.9 against 58.5 / 156.1 / 230.1 tok/s at 1 / 3 / 5 streams (+1% / +17% / +37%), code 48.2 / 104.0 / 141.3 against 51.9 / 138.8 / 206.8
  (+8% / +33% / +46%), TTFT at 5 streams 440 / 372 ms against 177 / 173 ms; prefill at 4k / 31k / 126k tokens 2,329 / 2,566 / 2,397 against 2,108 / 2,166 /
  2,047 tok/s (-9% / -16% / -15%). With 3,072-row passes v1.2.7 prefills 2,143 / 2,252 / 2,140 (8-12% behind). `TF_FLASHNEXT_PROMPT_EXPERT_TILE=2` against 0:
  +1% on prefill (noise level). The prefill gap is the v1.1.4 build's MXFP8 prompt kernels (0006, 0014, 0015), not ported.

**2026-10-30: `ABLIT` (new, off by default).** `ABLIT=1` serves NVIDIA's FP4 checkpoint with drowzeys's Keys house-qsa abliteration overlay
(`drowzeys/keys-Qwen3.8-Flash-Next-NVFP4-FP4-QAD-house-qsa-L3-47` @ `c44f5b92`): `self_attn.o_proj` of the 12 attention (QSA) layers (L3 to L47), from a
~190 MB sidecar. `scripts/prepare.sh` downloads the sidecar (the overlay is gated: `HF_TOKEN`) and `scripts/ablit_view.py` builds a folder of symlinks to the stock snapshot plus the
sidecar, with an index that maps the 24 names to it; the stock checkpoint is not modified. Folder builder checked against the real sidecar and the stock index and shard header
(`tools/test_ablit_view.py` offline); a server booted from the overlaid folder on a Spark and answered `/health` (v1.1.4, CUDA); no exactness, needle or refusal run on it yet. `ABLIT=0` changes nothing: the prepared-state marker only gains a field when `ABLIT=1`.

**Measured gains of the v1.1.4 build (patches 0001 to 0017) over the db281878 build (patches 0001 to 0015), sparkDash on the same Spark, 2026-10-27.**
The "before" numbers are the sparkDash tables the README carried (db281878 + patches, patch 0014 era); the "after" numbers are a new sparkDash run on the
v1.1.4 build. Prose was run at temperature 0.7 with thinking on, code at temperature 0 with thinking off; the README did not record the earlier run's
sampling settings, so the prose and code comparisons are indicative rather than a controlled A/B. Three concurrent requests were not run, so that row has no
comparison. Gain is (after / before - 1); for TTFT a negative number is better. One run each: single readings vary by about 3%, and single-stream prose by up to 15%.

Decode, prose (aggregate tok/s / per request tok/s / TTFT ms):

| Concurrent requests | Before | After | Aggregate | Per request | TTFT |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 46-55 (50.5 midpoint) / 195 ms | 55.6 / 136 ms | **+10.1%** (+1.1% to +20.9% over the 46-55 spread) | +10.1% | -30.3% |
| 2 | 73.5 / 38.1 / 204 | 95.4 / 49.4 / 234 | **+29.8%** | +29.7% | +14.7% |
| 4 | 106.4 / 27.9 / 243 | 145.1 / 38.1 / 300 | **+36.4%** | +36.6% | +23.5% |
| 5 | 132.7 / 27.7 / 266 | 156.1 / 35.0 / 370 | **+17.6%** | +26.4% | +39.1% |

Decode, code:

| Concurrent requests | Before | After | Aggregate | Per request | TTFT |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 67.9 / 67.9 / 181 | 110.5 / 110.5 / 164 | **+62.7%** | +62.7% | -9.4% |
| 2 | 100.1 / 51.3 / 330 | 147.2 / 78.7 / 212 | **+47.1%** | +53.4% | -35.8% |
| 4 | 131.2 / 34.8 / 323 | 192.9 / 52.7 / 374 | **+47.0%** | +51.4% | +15.8% |
| 5 | 149.7 / 31.9 / 324 | 217.6 / 48.0 / 403 | **+45.4%** | +50.5% | +24.4% |

Prefill, cold prompts (tok/s / TTFT s; the prompt lengths differ by a few tokens between the runs):

| Prompt | Before | After | Prefill | TTFT |
| ---: | ---: | ---: | ---: | ---: |
| 4k | 2,665 / 1.73 | 3,050 / 1.52 | **+14.5%** | -12.1% |
| 8k | 2,583 / 3.36 | 2,956 / 2.95 | **+14.4%** | -12.2% |
| 16k | 2,501 / 6.74 | 2,839 / 5.95 | **+13.5%** | -11.7% |
| 32k | 2,430 / 13.67 | 2,735 / 12.16 | **+12.6%** | -11.0% |
| 64k | 2,331 / 28.30 | 2,230 / 29.57 | **-4.3%** | +4.5% |
| 128k | 2,197 / 59.86 | 2,269 / 57.94 | **+3.3%** | -3.2% |

Mean of the rows: prose aggregate +23.5% (1, 2, 4, 5 requests), code aggregate +50.5%, prefill +9.0% (+13.8% from 4k to 32k).
Not a gain: time to first token under load. At four and five concurrent requests it is 16% to 39% higher than before (prose and code), and the 64k prefill point is
4.3% lower than the earlier run. The 64k reading is also below this run's own 32k and 128k points, so it looks like noise, but it has not been repeated.
Against the earlier Python-engine build (prose 54.4, 81.3, 101.6, 123.1 tok/s at 1, 2, 4, 5 requests; code 84.9, 128.3, 159.5, 181.9; prefill 2,315 tok/s at 4k, 1,889 at 128k) the new
numbers are prose +2%, +17%, +43%, +27%; code +30%, +15%, +21%, +20%; prefill +32% at 4k and +20% at 128k.

**TensorFold v1.1.4 (the latest release) with our changes re-implemented on its own Flash Next CUDA engine.**

v1.1.4 replaces the engine the earlier patches were written against, so patches 0001 to 0031 of the db281878 series are retired and the
recipe now carries seventeen patches on v1.1.4 (`patches/0001` to `0017`):
- `0001`, `0002`: v1.1.4 loads NVIDIA's quantized vision tower (MXFP8 attention, NVFP4 MLP and merger decoded to bf16 at load); the image-token budget goes to 16384.
- `0003`: `--kv-cache fp8` for Flash Next (5 full 262,144-token windows fit; stock v1.1.4 fits 3). `0005`: the fp8 attention reader keeps the next tile in registers, the MTP head's cache stays bf16 and its rows are 4-bit.
- `0004`, `0006`: the prompt expert tile and prefill work (no drain between prompt chunks, no zero fill of the fp32 `y` buffer, vectorised hyper-connection kernels, a 128x128 MXFP8 prompt tile for prompt passes only, 3072-row chunks).
- `0007` to `0011`: sampled requests (temperature above 0) join the batched draft pass, GPU top-k candidates with a 3x faster kernel, a round-cost model (off), the n-gram rows of all lanes gathered in one pass, and host draws on worker threads. Settings in `scripts/config.sh`, all bit-identical in output: `TF_FLASHNEXT_SAMPLED_HEADS`, `SAMPLE_CAND`, `GATHER_EARLY`, `HOST_DRAW_THREADS`.
- `0012`, `0013` (round 2, from profiling the previous build's rounds side by side with this one): a partly rejected draft window no longer replays the DeltaNet state (the kept rows wait in a log and the next verify pass applies them, `TF_FLASHNEXT_KEEP_LATE`, about 3 ms a 5-stream round); the n-gram table is read with `pread` by a thread pool with read-ahead (the draft tokens' rows during the head step, the next prompt chunk's rows during the current one) instead of an mmap that page-faults (`TF_FLASHNEXT_GATHER_READ=pread`, `DRAFT_AHEAD`, `WARM_AHEAD`; the join wait at 5 streams fell from 4-8 ms to about 1 ms, major faults from 44,600 to 2,900 over a 5-stream run), and the last two prompt chunks are evened out when the last would be under 512 rows (`TF_FLASHNEXT_PREFILL_TAIL`). Same bits (exact, sampled-exact compare, toolcheck, visioncheck, prompt_reuse, 200k needle).
  5 streams, 300 tokens, 3 reps, same prompts, tok/s, previous build / this build / the db281878 build: greedy prose 100.6 / 106.4 / 110.7, greedy code 126.0 / 137.6 / 149.3, sampled prose 91.7 / 101.3 / 100.8, sampled code 108.6 / 121.7 / 122.0, 1 stream sampled 38.6 / 41.4 / 37.3; prefill 3k / 13k / 26k tokens 1,713 / 1,964 / - vs 1,844 / 2,021 / 2,042 vs 2,223 / 2,312 / 2,341.
- `0014`, `0015` (round 3, prefill): the hyper-connection normalize, down GEMM, up GEMM and mix run as fused kernels in prompt passes (`TF_FLASHNEXT_PROMPT_HC2`), the shared expert's rows go straight into the y slot (`PROMPT_SHARED_DIRECT`), the routed experts use the shared-memory row tiles from 256 rows and the MTP head takes prompt pieces of 1536 rows (`PROMPT_EXPERT_TILE_ROWS`, `HEAD_PIECE`); the MX128 MXFP8 prompt tile runs with two pipeline stages and two blocks an SM (`PROMPT_GEMM2`, 15-25% faster per call). All bit-identical to the unfused path (tf-cuda-test hc-fuse, exact.py, pDS-sampled-exact). The memory reserve default is now 9 GiB: the fused path's scratch takes ~0.55 GiB of the pool and five full 262,144-token windows need 23.9 GiB; keep nothing large running on the Spark while the server starts.
  Live build, same harness, tok/s, db281878 build / v1.1.4 round 2 / now: cold prefill 3k 2,223 / 1,844 / 2,033, 13k 2,312 / 2,021 / 2,369, 26k 2,341 / 2,042 / 2,411, 52k 2,310 / 2,024 / 2,381; 200k needle prefill 107.6 s / 115.9 s / ~100 s; 5 streams greedy prose 110.7 / 106.4 / 104.6, greedy code 149.3 / 137.6 / 130.2, sampled prose 100.8 / 101.3 / 99.1, sampled code 122.0 / 121.7 / 118.8; 1 stream sampled prose 37.3 / 41.4 / 43.0. Single runs, +-4% noise. Remaining gap: greedy code decode (-13%: the old engine's copy-window drafts), greedy prose -6%, 3k prefill -9%.
- `0016` (round 4, decode): the shared expert runs on a second stream beside the routed experts in decode rounds, windows and head passes (`TF_FLASHNEXT_SHARED_SIDE`), and a shared round takes every lane's DeltaNet rows in three launches a layer instead of five a lane (`TF_FLASHNEXT_GDN_LANES`, needs `KEEP_LATE`; 432 fewer kernels and 360 fewer copies a 5-stream round). Both on by default, bit-identical (exact.py, pDS-sampled-exact, `tf-cuda-test flashnext-keep-late` byte-exact).
  Same harness, 5 streams, 300 tokens, 3 reps, tok/s, round 3 / now / the db281878 build: greedy prose 104.6 / 108.8 / 110.7, greedy code 130.2 / 139.1 / 149.3, sampled prose 99.1 / 103.7 / 100.8, sampled code 118.8 / 128.4 / 122.0; 1 stream sampled 43.0 / 40.8 / 37.3 (within noise of round 3); prefill unchanged (3k 2,042, 13k 2,381, 26k 2,410, 52k 2,378); 200k needle prefill 100.7 s. Checks: exact.py --pad 3000, pDS-sampled-exact, toolcheck 3/3, visioncheck, prompt_reuse 30000 (worst 99.3%), needle 200k.
- `0017` (round 4, decode): the draft chain's stop rule of the db281878 build comes back (v1.1.4 parses a negative `TF_FLASHNEXT_CONFIDENCE` but treats it as "never stop"): keep draft j while the running product p1*...*pj of the draft probabilities is at least 0.4, up to `TF_FLASHNEXT_PRODUCT_STREAMS`=5 streams drafting together (the per-draft floor 0.5 above). It only changes how many draft rows a window asks for, so replies are unchanged. Measured on the previous build, same harness: greedy code +4.3% at 5 streams, +10.2% at 3, +13.6% at 1; prose and sampled within noise. Copy-window proposals were measured and are not the difference (2% of windows). `TF_FLASHNEXT_CONFIDENCE=0.6` restores the stock rule; `TF_FLASHNEXT_COPY_LOG=1` prints copy-window statistics.
- `libtfgrammar.so`: structured output (`response_format`, `guided_*`) and `tool_choice: "required"` or a named function (also Anthropic's `{"type":"any"}`) returned HTTP 400 on the first v1.1.4 build, because
  the grammar library is not part of the source build. The image now copies it out of TensorFold's own v1.1.4 release archive (aarch64, SHA-256 pinned in `config.sh`, with xgrammar's and dlpack's Apache-2.0
  notices in `/opt/tensorfold/share/doc/tensorfold/LICENSES-grammar` and in `NOTICE`). Checked live: a forced call returns `get_weather {"city":"Paris"}`, a JSON schema returns a valid object, and the gates
  (exact, toolcheck 3/3, visioncheck, prompt_reuse 99.3%) and speeds are unchanged (5 streams: greedy prose 112.9, greedy code 137.8, sampled prose 102.1, sampled code 127.2; prefill 2,035 / 2,384 / 2,417 / 2,383 tok/s at 3k / 13k / 26k / 52k).
  This answers the structured-output ask of #66 and #69 without their patches.
- Known limits of the v1.1.4 build (2026-10-27): `CHECKPOINT=int4` is not supported on this branch. `PARALLEL` above 5 does not fit at 262,144 tokens with the default 9 GiB reserve
  (`PARALLEL=8` needs 38.27 GiB, the budget leaves about 27 to 29 GiB; `PARALLEL=6` starts with a 7 GiB reserve but leaves 0.2 GiB of prompt cache and `prompt_reuse.py` fails).
  `tools/context_boundary.py` now accepts the streamed over-limit refusal as an error inside the stream (v1.1.4 no longer answers HTTP 400 before the stream opens).
  The README was rewritten for v1.1.4: current sparkDash tables, the new settings, the 17 patches, KV and memory numbers of this build; the old `bench_streams.py` tables, the INT4 tables
  and the 1.0.0 system-memory-cache notes were removed.
- Image: libjpeg-turbo 3.1.4.1 and libwebp 1.6.0's decoder are built from checksummed sources (JPEG and WebP input); `fatbins native` only, since v1.1.4's `install` step does not compile (`contract_controls.cu`, `w4a8_tests.zig`; fixed inside patch 0004).
- Already in v1.1.4 and dropped from our series: image-prompt reuse (#5), random seeds without a `seed` (`--prompt-seed` restores prompt-keyed seeds), supersede-style cache eviction, the free-after-drain fix for #67. Checkpoint `CHECKPOINT=int4` is not supported by this engine.
- Measured on one Spark against the previous build (db281878 + the old patches), 5 streams, 300 tokens, same prompts: greedy prose 100.6 vs 110.7 tok/s (distinct prompts), sampled prose 91.7 vs 100.8, 1 stream sampled 38.6 vs 37.3 (faster); prefill 1,713 / 1,964 tok/s at 3k / 13k tokens vs 2,223 / 2,312. v1.1.4 is 10 to 15% behind the previous build at 5 streams and 10 to 15% behind on prefill, and ahead at 1 stream. `tools/exact.py`, `toolcheck.py`, `visioncheck.py`, `prompt_reuse.py` and a 200k needle all pass. The earlier "193 tok/s at 5 streams" came from 5 identical prompts.

**Published image and `scripts/publish-image.sh` (2026-10-30).**

- The image of this patch set (patches `0001` to `0017`, with the `0013` fix; `tf.patches=4baf16137ecd`) is published as
  `ghcr.io/miaai-lab/qwen3.8-flash-next-single-dgx-spark-tensorfold:v1.1.4-eab8582-4baf16137ecd` and `:latest` (digest `sha256:5c6c42b9747318c1cd8b6cb85cb69493fff2e82cb23b61e49b9cf54cd09ac28e`). It was built from `main` at
  `fd6fa8b` by `scripts/prepare.sh` and checked to run (`tensorfold-native 1.1.4`); it has not been started on a GPU with a model. `:latest` used to be the
  1.0.0 image (`zig-db28187-4144696f21e3`, INT4); that tag stays in the registry. `scripts/config.sh` now names the tag and digest, so `prepare.sh` pulls this image by digest instead of building it; `PULL=0` still builds locally.
- `scripts/publish-image.sh` works again: it required the label `tf.kernels=present`, but `prepare.sh` sets `embedded`, so it refused every image. Its description label said
  INT4-AutoRound; it now says NVIDIA FP4 QAD.

**Triage fixes (2026-10-30): a failed n-gram read, `stop.sh`, and the prefill benchmark's cache guard.**

- Patch `0013`: when a `pread` of the n-gram table failed, `Ngram.fill` returned from the whole gather, so the rows after the failed one kept whatever the output
  buffer held and the reply was computed from the wrong n-gram embeddings, with no error. It now takes that one row from the mapping and goes on. Only the error path
  changes; a read that succeeds takes the same code as before. Reported by [slogonomo](https://github.com/slogonomo) (#83). Test, in the patch (`cuda_ple_reader_test.zig`): it
  fails every read of one shard and compares the gathered rows with the mapped ones; before the fix the rows after the first failure came back unwritten. The image hash changes (the patch text did), so
  `scripts/prepare.sh` built the image locally until the prebuilt one below was published.
- `stop.sh` no longer evaluates what `/health` answers. It compared the `running` value in `(( ... ))`, where bash runs a command inside an array subscript (`HOME[$(cmd)]`) as the user
  who ran `stop.sh`, and a value that was not a number (a boolean, a name) stopped `stop.sh` before it stopped the container. The count is now read as a non-negative integer in Python and checked
  again in bash; anything else counts as 0. Reported by [slogonomo](https://github.com/slogonomo) (#82). Test: `tools/test_stop_health.py`.
- `tools/bench_streams.py` and `tools/bench.py` no longer stop on v1.1.4: every prompt starts with the same 44 tokens of the chat template, which the engine resumes from, so `cached == 0` never held. A prompt
  counts as fresh while it reuses at most 256 tokens; a real prompt-cache hit still stops the run. The prefill rate is the tokens actually prefilled (prompt minus cached) over the
  server's prefill seconds, and `bench_streams.py` prints `cached` on each row. Reported by [zankie](https://github.com/zankie) (#86). Test: `tools/test_bench_stats.py` runs `bench_streams.py` against a fake server.
- README: how sparkDash takes its decode figures (formula and prompts; the code prompt forbids comments and docstrings, so other prompts decode at another speed) for #85, and that
  `--prompt-cache-gib` is a cap, not a reservation, with `--prompt-cache-over-cap` refused on CUDA, for #81.
- Reviewed and not merged: PR #84 (patch `0018`, TensorFold's `3abeeff` backported by [devopsfortunato](https://github.com/devopsfortunato): applies on `0001` to `0017`, unit tests pass, waits for a byte-identical check on a GPU) and
  PR #20 (Dutch draft vocabulary by [Timminater](https://github.com/Timminater): adds CI and a dependency file and lab data; its 48-line loader patch could come alone). Still open and unfixed: #40 (v1.1.4 puts a call to an
  undeclared tool back into `content`; upstream's fix no longer applies, so it needs a recipe patch to `tool_parse.zig` and `tool_stream.zig`), #81 (the resume cost at 220k tokens needs a GPU profile) and #68, #76, #77, #21, #25, #16 as feature requests.

**Triage of the open pull requests and issues (2026-10-25): two ports, one new setting and README notes.**

- `patches/0021-flash-next-sliced-fill-one-at-a-time.patch`, from [BadAd84](https://github.com/BadAd84)'s PR #53 and hand-rebased onto the FP4 engine tree: with
  `TF_FLASHNEXT_FILL=1` (without `FILL_FAIR`), prompts that arrive together are filled one after another; before, a second fill returned
  `PromptBuffersBusy` and every filling prompt ended with that error, and a resume's MTP absorb could overwrite another prompt's open chunk. The resume's
  absorb now runs when its own chunk opens. It does not fix #71 (one filling prompt, `CudaFailed`), which has a different trigger.
- `patches/0031-server-random-seed.patch`, new, for #75 and #68: `TENSORFOLD_RANDOM_SEED=1` makes a sampled request without a `seed` draw a fresh one, as
  OpenAI's API does. Off by default (the engine keys an omitted seed to the prompt, which keeps the `exact.py` and `"draft": false` comparisons
  reproducible); an explicit `seed` always wins. Two server tests; they fail without the change.
- Patch 0030 (below) was merged with review fixes: its image key moved to `server/media_match.zig` with length-prefixed fields, a wider identity
  (up to 248 bits) and no key for runs under 4 rows, with four tests, and `zig build test` now also runs the core `engine_api` tests (lane host, prompt
  cache), which were not built before. Both 0029 and 0030 were credited to [tempeste](https://github.com/tempeste).
- README: the NV_ERR_NO_MEMORY section corrected and extended by [hecisaza](https://github.com/hecisaza) (PR #64); a "Thinking and sampling" list on
  `thinking_budget`, the prompt-keyed default seed, the ignored penalty fields, control tokens in the reasoning and `tool_choice: "required"` without
  thinking (#7, #68, #74, #75, #76).
- Not merged: structured output (#69, #66; a new xgrammar build dependency and compile limits, left for a decision) and the stacked engine patches
  0010 to 0028 of BadAd84 (#35 to #63, written against the INT4 build: they need a rebase onto patches 0011 to 0015, a new number and a re-measure on the
  NVIDIA FP4 checkpoint). `zig build test` on the pinned TensorFold `db281878` with patches 0001 to 0031 applied in order: 235 of 235 tests (clean cache; no GPU, so the kernels and
  the byte-identical claims of 0021, 0029 and 0030 rest on their authors' and reviewers' runs).

**Image prompts resume the prompt cache: the next turn after a screenshot prefills only its new rows (#5).**

- `patches/0030-flash-next-image-prompt-reuse.patch`: a prompt with an image was neither kept nor resumed, so every turn of a conversation with an
  image prefilled from its first token, the long system prompt included. Image placeholder rows were all the same token, so a token match could not
  tell two images apart. Each image's rows now carry match ids from a SHA-256 over its data URL bytes, its detail and its rotary grid (an https
  image's hash also takes its feature rows, as the URL's content may change), so the cache resumes up to the first row where two prompts differ, image
  or text. On resume the rotary table and the features of the kept rows are attached before the prompt continues; each prompt segment gets only the
  images before its cut. Videos are not kept.
  - A segment whose images are refused for memory at a kept mark ends that request alone; its fill is freed once.
  - A deferred fair-fill begin (`TF_FLASHNEXT_FILL_FAIR=1`) resumes only the kept state it saw (its generation); a state evicted meanwhile means a
    prefill from 0. Works with `TF_FLASHNEXT_FILL_FAIR` off and on.
  - `TF_FLASHNEXT_MEDIA_REUSE=0` restores the old rule. One rank only.
- Before and after, same server settings (defaults, NVIDIA FP4 checkpoint, 5 x 262,144 fp8), a 12.2k-token system prompt, temperature 0:

  | request | prompt | 0015: cached, prefill | 0030: cached, prefill |
  |---|---:|---:|---:|
  | text only, cold | 12,226 | 0, 6.56 s | 0, 6.58 s |
  | image A, first turn | 12,528 | 0, 6.24 s | 11,687, 0.93 s |
  | image A, next turn | 12,614 | 0, 6.29 s | 12,521, 0.35 s |
  | image B in place of A | 12,614 | 0, 6.28 s | 12,199, 0.72 s |
  | text only, next turn | 12,260 | 12,219, 0.25 s | 12,219, 0.28 s |
  | image A turn repeated | 12,614 | 0, 6.30 s | 12,607, 0.19 s |

  Every reply has the same token hash on both builds (image B is read as its own text, not image A's). With `TF_FLASHNEXT_FILL_FAIR=1` the hashes and
  cached counts are the same; with `TF_FLASHNEXT_MEDIA_REUSE=0` every image request is cached 0, as on 0015.
- Checks: `tools/exact.py` passes with the same token hashes as 0015, `tools/toolcheck.py` 3/3, `tools/visioncheck.py` (also with fair fill and with
  reuse off), `tools/prompt_reuse.py 30000` (worst follow-up resumed 99.3%). `zig build test`: 203 of 203 (202 on 0015). Prefill and decode are
  unchanged: 100k prompt 1,969 tok/s (1,974 on 0015), decode code 49.3 tok/s, chat 42.1 (the same).

**Free after drain and admission reclaim: no more `CUDA_ERROR_ILLEGAL_ADDRESS` after a refused prompt, and kept prompt states give way to new requests.**

- `patches/0029-flash-next-free-after-drain-admission-reclaim.patch`, three parts:
  - Free after drain (always on): `Region.deinit` unmapped a sequence's memory without waiting for the GPU, so a sequence
    freed while its prompt kernels were still queued (a prompt refused for room mid-fill, a kept state evicted during its fill
    copy) could kill the CUDA context with `CUDA_ERROR_ILLEGAL_ADDRESS`. Freeing a sequence or a kept state now drains the context
    first (`Engine.drain`, `freeSeqDrained`). The toy engine models queued work, and two new unit tests fail without the drains.
  - Admission reclaim (`TF_FLASHNEXT_ADMIT_RECLAIM`, on): kept prompt states share the sequence pool with live requests, and a
    prompt that did not fit was refused with `NoRoom` even when idle kept states held the room. Admission now frees kept states
    (superseded first, then least recently used, never the state the prompt resumes or one a lane holds), and only when that
    makes the prompt fit. `0` refuses as before.
  - Supersede (`TF_FLASHNEXT_SUPERSEDE`, on): a conversation's next turn frees the kept state it resumed once it keeps a longer
    one, so the cache holds about one state a conversation instead of one a turn. `0` turns it off.
  - The startup log says `prompt cache: supersede on|off, admission reclaim on|off`. One rank only.
  - Kept states are told apart by an entry id and fill copies by a generation, so a deferred fair fill (`TF_FLASHNEXT_FILL_FAIR=1`)
    never begins from a state that was freed and reused.
- NoRoom repro: three long conversations (30k, 100k and 100k tokens, two turns each) fill the prompt cache, then 5 concurrent ~2,000-token
  prompts with `max_tokens` up to the window. `./start.sh --prompt-cache-gib 12`, otherwise defaults: 0015 admitted 3 of 5 and refused 2 with
  HTTP 500 `NoRoom`, in each of two runs (8 states, 11,854 MiB kept). 0029 admitted 5 of 5 in both runs, freeing 1 and then 4 kept states, with 0 `NoRoom`
  and 0 CUDA errors. At the default cache budget (a quarter of the pool) five full windows plus the cache still fit, so neither build refused.
- Checks (defaults, NVIDIA FP4 checkpoint, 5 x 262,144 fp8): `tools/exact.py` passes with the same token hashes as 0015 (6 drafted replies, 495 drafts
  accepted, equal to `"draft": false`; concurrent equal to serial), before and after the other checks. `tools/toolcheck.py` 3/3, `tools/visioncheck.py`,
  and `tools/prompt_reuse.py 100000 4 --other` pass (worst follow-up resumed 99.8%). `zig build test`: 206 of 206 (202 on 0015).
  Prefill and decode are unchanged: 100k prompt 1,973 tok/s (1,974 on 0015), 50k 2,062 (2,057), decode code 49.2 tok/s (49.3), chat 42.1 (42.1).
- On a DGX Spark serving several long-context coding agents, 19 hours with an earlier form of the same change: 0 `NoRoom`, 0 CUDA errors, 66 kept
  states freed by admission and 6,166 superseded.
- Open pull requests already claim patch numbers 0016 to 0028, so this one is 0029.

**Faster prompt prefill on the NVIDIA FP4 checkpoint (+13 to 15%), and an opt-in fair prefill for mixed loads.**

- `patches/0014-engine-prompt-expert-tile.patch`: the routed experts of prompt chunks of 1,024 rows or more run through a new shared-memory kernel
  (`fn_experts_tile.cu`: 64 token-expert pairs a CTA, activations staged once in shared memory, weights by `cp.async`; same arithmetic and rounding as the
  older kernels, so the output bits are identical). On by default: `TF_FLASHNEXT_PROMPT_EXPERT_TILE=2` (gate/up and down; `1` gate/up only; `0` the older
  kernels); `scripts/config.sh` exports it. Two ranks keep the older kernels unless it is set. Decode and chunks under 1,024 rows are untouched.
  Paired alternating runs, tile off and on, 3 server starts each, median of 3 prompts: 4k 2,090 to 2,397 tok/s (+14.7%), 16k 2,174 to 2,474 (+13.8%),
  32k 2,161 to 2,450 (+13.4%). sparkDash: 4k 2,325 to 2,665 tok/s, 16k 2,191 to 2,501, 128k 1,947 to 2,197. Five 100k-token prompts in 250 s (265 s).
- `patches/0015-engine-fair-prefill.patch`, off by default (`TF_FLASHNEXT_FILL_FAIR=1`; `TF_FLASHNEXT_FILL_LAYERS`, `TF_FLASHNEXT_FILL_AGING`): prompts are
  filled in two-layer slices, one owner of the prompt buffers handed on at chunk boundaries, shortest prompt first with aging. Five 100k prompts, a running
  decoder and a short request every 20 s: shorts wait 1.8 s median and 3.9 s worst (187 s and 256 s before), the decoder's longest gap 0.27 s (12 to 15 s per
  long prompt, up to 218 s). Costs about 20% of the total time of such a mixed load; idle prefill is unchanged. One rank only. The unit tests compile again
  (the round-log commit had broken `zig build test`).
- Checks on the default build (tile on): the 7-prompt greedy test has the same token hashes as before (and as with the tile off), drafted equal to
  `"draft": false` and concurrent equal to serial (`tools/exact.py`), teacher-forced 2,270 of 2,295 (98.91%), `tools/toolcheck.py` 3/3, `tools/visioncheck.py`,
  a 194,723-token needle (prefill 99.4 s), five 100k prompts plus six shorts without a crash or hang, all answers right. With `TF_FLASHNEXT_FILL_FAIR=1`:
  the same 7-prompt hashes, exact.py, toolcheck, visioncheck and needle pass, no `PromptBuffersBusy`.
- README Performance tables re-measured with sparkDash on the final build; decode is unchanged (prose 1 stream 48.5 tok/s, 5 streams 132.7; code 67.9 and 149.7).

**The default checkpoint is now NVIDIA's QAD FP4 export; INT4-AutoRound is optional.**

- `./start.sh` serves `nvidia/Qwen3.8-Flash-Next-FP4-Local` (NVIDIA's quantization-aware-distilled FP4 checkpoint, close to bf16: 91.5% GPQA Diamond and
  88.7% ToolEvalBench against 92.2% and 89.4% for bf16, per its model card). `CHECKPOINT=int4` (or `CHECKPOINT=int4` in `.env`) serves azampatti's
  INT4-AutoRound as before. New README section "Choosing the checkpoint (FP4 or INT4)" explains the switch, the downloads, the memory each needs and how to
  check which one is running. `scripts/config.sh` has a per-checkpoint pin, download size, `WEIGHTS_GIB` (81 GiB measured for the NVIDIA one, 66 for INT4)
  and label; `prepare.sh` verifies either format; `start.sh`'s memory check and banner follow the checkpoint (about 108 GiB `MemAvailable` needed for FP4,
  93 for INT4). `PARALLEL` is 5 by default (was 8, for INT4): five full 262,144-token windows fit the 24.36 GiB pool the FP4 checkpoint leaves.
- `patches/0012-engine-nvidia-fp4.patch`: the Zig engine loads and runs the NVIDIA checkpoint: the config and `quantized_layers` it declares, the
  CSF-compressed NVFP4 routed-expert scales (new `cuda_csf.zig`), MXFP8 attention, DeltaNet, indexer and shared-expert linears (qmmf mode 2 for
  decode rows, the prompt GEMM for prompt rows, byte-equal to the Python implementation on real layers), fp32 hyper-connection and n-gram norms, NVFP4 MTP
  experts, and the 26.8 GiB NVFP4 n-gram table (new `cuda_ssd_table.zig`: a pread pool with dedupe, rows bit-equal to the Python table) with read-ahead of the
  next prompt chunk's rows (`TF_FLASHNEXT_WARM_AHEAD=0` off; +3.5% prefill). The safetensors index read limit is raised.
- `patches/0011-vision-nvidia-fp4.patch`: the vision helper reads this checkpoint's quantized tower (MXFP8 attention, NVFP4 MLP).
- `patches/0013-engine-tune.patch` (and `scripts/config.sh`): `TF_FLASHNEXT_DEPTH` 6 and `TF_FLASHNEXT_PRODUCT_STREAMS` 5 (the engine's 15 drafts a round cost
  20 to 28% at 3 to 5 streams); a prompt the server has served before keeps a state one token short of its end, so a repeat prefills one row
  (`TF_FLASHNEXT_REPEAT_CACHE=0` off); an idle server waits 3 ms for requests sent together (`TF_FLASHNEXT_ADMIT_WAIT_MS`), so a burst prefills in one pass and
  decodes in step instead of staggered; `TF_FLASHNEXT_ROUND_LOG=1` logs a round's time by part. Greedy output is unchanged by these.
- Checks on the NVIDIA checkpoint: the 7-prompt greedy test is identical across drafted, serial and repeated runs; teacher-forced against our Python build the Zig
  engine picks the same next token at 98.9% of 2,295 positions (the disagreements are near-ties); tool calls, image input and a 194,723-token needle pass; five
  100k-token prompts plus six short ones at once ran without a crash or hang (short requests wait for the long prefills, since prefill is serial).
- Measured on the Spark itself with [sparkDash](https://github.com/MiaAI-Lab/sparkDash): prose decode 46.2 / 72.8 / 88.1 / 106.5 / 132.1 tok/s and code decode
  66.7 / 101.9 / 117.8 / 133.7 / 150.1 tok/s at 1 to 5 requests; prefill 2,325 tok/s at 4k to 1,947 tok/s at 128k (TTFT 1.95 s to 67.5 s). The README's
  Performance section leads with these; the INT4 numbers follow below them, and `tools/bench_streams.py` (new: decode at 1 to 5 requests, prose and code, and
  prefill 4k to 128k, median of 3) gives a second set. The KV and memory section now states the FP4 pool: 24.36 GiB, about 1.46 million fp8 tokens.
- README, `CREDITS.md` and `NOTICE` describe the NVIDIA checkpoint (NVIDIA Open Model Agreement; the base model's Qwen Community License 1.0 applies too) and keep
  INT4-AutoRound as the optional checkpoint. Credits for the NVIDIA FP4 support in the Zig engine go to the TensorFold Contributors and MiaAI-Lab.
- `scripts/prepare.sh` takes `DOCKER_BUILD_ARGS` (empty by default; e.g. `--network host` on a machine where Docker builds cannot resolve DNS).


Script and tool fixes:

- `start.sh` reads `MemAvailable` from `/proc/meminfo`. It used `free -g | awk '/^Mem:/'`, which came back empty on
  non-English systems (`Speicher:`, `内存：`) and refused to start. Reported by
  [shuaixn](https://github.com/shuaixn) (#37) and [Siphi1239](https://github.com/Siphi1239) (#39). Test:
  `tools/test_start_meminfo.py`.
- `tools/bench.py` reads the 1.0.0 stream stats (`usage` arrives in its own chunk; `prefill_seconds`,
  `tokens_per_second`, `usage.prompt_tokens_details.cached_tokens`) and keeps the 0.6.x names as a fallback. Its
  prompt-cache guard defaulted to 0 and no longer passed for the right reason. Reported by
  [naeemakhtar110](https://github.com/naeemakhtar110) (#38). Test: `tools/test_bench_stats.py`.
- The ready summary of `start.sh` names the KV cache type in use (it always said `bf16 KV`). Authored by
  [mcclanahanaman](https://github.com/mcclanahanaman) (#51).

## [1.0.0] - 2026-10-08

TensorFold's Zig engine (`tensorfold-native`, TP=1). Engine `37763df`, merged into `zig-single` as `453439d`
(owner build `20e709a` plus the graph-failure fallback and the full-window admission fix). `patches/0001`–`0009`
are that tree against TensorFold `db281878`. `zig/src/cuda/graph.zig` ships in
`patches/0001-build-registry-server.patch`. The kernel set is unchanged (`KERNEL_SOURCE_MTIME=1791318675`; the
kernel-set check passed, 320 kernels).

Image `ghcr.io/miaai-lab/qwen3.8-flash-next-single-dgx-spark-tensorfold:zig-db28187-4144696f21e3` and `:latest`
(`sha256:cb98098439d95d2bff27bc771ba180e5857613ecc41f6b6e81e494782df9433a`). Label `tf.patches` is `4144696f21e3`.

### Upgrade from the Python recipe

- **Checkpoint.** Was [Vontra's MLX 4-bit conversion](https://huggingface.co/Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP).
  Now [azampatti's INT4-AutoRound](https://huggingface.co/azampatti/Qwen3.8-Flash-Next-125B-A5B-INT4-AutoRound) at
  `1464274120d36a4d8fcaa934552334a7d83ce0fd` (top-5 experts, 4.8B active).
- **KV.** Was int8. Now FP8 by default (`KV_DTYPE=fp8`): lossy, about 98.8% top-1 agreement with bf16, about 1.8x the
  pool. `KV_DTYPE=bf16` is the exact cache. One 262,144-token sequence is 4.37 GiB in fp8 and 7.52 GiB in bf16. The
  FP8 format is adapted from MiaAI-Lab's GLM recipe patch `0038-glm-kv-fp8`.
- **N-gram table.** The SSD reader is gone. The FP8 table in the checkpoint's `ple-table/` loads with the weights.
- **Draft-language image.** Gone. `DRAFT_LANGUAGE` and `patches/languages/0010` are not applied. Javier
  ([jvr0x](https://github.com/jvr0x)) authored those lists
  ([#84](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark/pull/84)).
- **Image and video.** `VISION=1` by default, `VISION_URLS=0`, 50 images, 4 videos, 16,384 image tokens a request
  (at most 4,096 an image), 16,384 video tokens. Adapted from MiaAI-Lab's patches 0008 and 0009 and from TensorFold's
  vision code by Ash Hart and the TensorFold contributors. The helper is TensorFold's Python tree with transformers
  5.17.0, PyAV 19.0.1 and Pillow. FP8 KV and `--vision` run together.
- **Memory floor.** `TENSORFOLD_MEMORY_RESERVE_GIB=10`. `prepare.sh` and `start.sh` refuse a Spark with less than
  10 GiB `MemAvailable`. With vision on, the engine also keeps 2 GiB for the helper
  (`TENSORFOLD_VISION_WORKSPACE_MIB=2048`; the tower peaks around 0.9–1.7 GiB). A request that does not fit the pool
  (prompt plus `max_tokens`) is refused, not queued. Structured outputs (`response_format`, `guided_*`) are refused.
- **Streams.** `PARALLEL` is 8 (a cap, 1 to 16). On spark4 with FP8 KV and vision on, sequence memory was 30.22 GiB,
  which holds six full 262,144-token windows. A request that would not fit is refused. `TF_FLASHNEXT_PRODUCT_STREAMS`
  is 2.

### Fixed
- **A server exit under long load.** A CUDA graph capture, instantiate or upload that fails now leaves the round's
  result from its eager run in place (same bits), pauses graph captures for a while (64 rounds, doubling on repeated
  failures, up to 4096), and logs a warning. The server keeps serving. `TF_FLASHNEXT_GRAPH_LOG=1` logs the graph
  counts and a context-wide check before each instantiate. It is off by default. The two-Spark stack hit
  `cuGraphInstantiateWithFlags: CUDA_ERROR_NOT_PERMITTED` after about 15 minutes of heavy load; this server runs the
  same engine.
- **Requests that fill the window exactly were refused**
  ([#1](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Dual-DGX-Sparks-TensorFold/issues/1),
  [#2](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Dual-DGX-Sparks-TensorFold/pull/2), reported, diagnosed and fixed by
  [321sssrt-bit](https://github.com/321sssrt-bit)): admission counted the draft window against `--context`, so a
  prompt plus `max_tokens` equal to the window got `PromptTooLong`. The engine already keeps those rows beyond the
  window; admission now checks prompt + reply against `--context`.

### Added
- `tools/context_boundary.py` (by [321sssrt-bit](https://github.com/321sssrt-bit), from
  [PR #2](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Dual-DGX-Sparks-TensorFold/pull/2)): full prompt/reply budgets
  succeed with drafts on and off, one token over the window returns HTTP 400.

### Earlier Zig boot

Engine `6eb39c1`, bf16 KV, text only, spark4: prose 63.3 / 95.4 / 118.5 / 148.6 tok/s at 1 / 2 / 3 / 4 requests.
Sequence memory on that boot was 33.28 GiB. The README's current tables are the later FP8 and vision boot.

## Python recipe, through 0.6.0

## [0.6.0] - 2026-10-02

Commit `22a3010` (#13). Images unchanged from 0.5.0.

### Changed

- A request without `max_tokens` now gets 32,768 tokens (`MAX_TOKENS`), not TensorFold's 4,096. A thinking reply
  could use all 4,096 before it answered and end with no content or tool call. The engine clamps the value to the
  room left in the stream's window, so the startup estimate is unchanged; a request's own `max_tokens` wins. Ported
  from #11 by [MovieMaker93](https://github.com/MovieMaker93).
- README: decode (prose and code) and prefill tables measured on TensorFold v0.6.1.

## [0.5.0] - 2026-10-02

Commit `78a14eb` (#12). TensorFold **v0.6.1** (`17c73e1`). Images `v0.6.1-797af1d9df4d` (`:latest`) and
`v0.6.1-f8a0b4cb702b` (`:languages`).

### Changed

- TensorFold v0.3.6.3 to v0.6.1. The nine patches become one, `0002-flash-next-v061`. Image input is now
  TensorFold's own Flash Next vision (upstream #146, adapted from this recipe's patch). The patch adds video, many
  images, copy drafts, SSD read-ahead, first token before the next draft, no MTP logits while prompts absorb,
  and 96 MiB request bodies.
- The image limit is set with `VISION_MAX_IMAGES` (`--vision-max-images`, default 50) instead of
  `TENSORFOLD_MAX_IMAGES`.
- `TENSORFOLD_PREFILL_ROWS` overrides TensorFold's own choice of prompt piece rows. The recipe sets 2,048 when the
  n-gram tables are on SSD, where TensorFold's 4,096-row pieces measured 10-30% slower from 5k to 16k tokens.
- Language image: the draft-vocabulary patch (`patches/languages/0010`) is rebased onto v0.6.1.

### Added

- From TensorFold v0.6.1:
  - A new conversation on a shared system prompt reuses it: a 31k-token one answered in 0.18 s instead of 14 s.
  - Forks resume from their shared prefix, and short prompts are admitted while a long one fills.
  - `/metrics` in Prometheus format, with vLLM's metric names.
  - `logprobs`, and tool-call arguments streamed as they are generated.
  - Tool-call values written in Python's spelling (`True`, `None`) decode to their schema type.
- `docs/v061.md`: the port and its measurements.

### Fixed

- README: the reserve section names `TENSORFOLD_MEMORY_RESERVE_GIB`, the setting TensorFold reads, instead of
  `TENSORFOLD_HOST_RESERVE_MIB`.

Measured against v0.6.0: identical tokens in 34 greedy replies, and prefill and decode within noise. Five concurrent
~236k-token prompts completed. The v0.5.0 and v0.6.0 ports that led here were never released.

## [0.4.1] - 2026-10-01

Commit `d88f37c`. Documentation only.

### Changed

- Credits link [MovieMaker93](https://github.com/MovieMaker93) to their GitHub profile.

## [0.4.0] - 2026-09-29

Commit `a3aa898` (#4). TensorFold v0.3.6.3. Images `v0.3.6.3-c1f5d72f8d16` and `v0.3.6.3-0e8d365c1178`
(`:languages`).

### Added

- Up to 50 images a request (`TENSORFOLD_MAX_IMAGES`; a chat's turns all count), sharing 16,384 tokens
  (`TENSORFOLD_IMAGE_TOKENS`), each at most 4,096. The tower encodes runs of whole images within one full-size
  image's scratch. Request bodies may be up to 96 MiB.
- Language draft vocabularies for MTP (de, fr, ja, pt, ru, zh), from
  [jvr0x](https://github.com/jvr0x)'s lists for the vLLM recipe. Opt-in as a second image,
  `tensorfold-qwen38:v0.3.6.3-languages`, which `start.sh` serves when `DRAFT_LANGUAGE` is set. Output is
  byte-identical. Measured: Chinese +29% / +32% (thinking off / on), Japanese +19% / +7%.
- `scripts/config.sh` reads `./.env` (`KEY=value` lines, parsed, never executed; the environment wins).

## [0.3.0] - 2026-09-29

Commit `856bb6b`. TensorFold **v0.3.6.3**. Image `v0.3.6.3-5f313914582d`.

### Added

- Image and video input (`--vision`, on by default): the checkpoint's own vision tower, interleaved 3-D rotary
  positions, and video as timestamped frame groups. Prompt chunks drop to 2,048 rows to make room for the tower,
  whose scratch is borrowed only while encoding, so the KV pool stays 5 x 262,144.
- `tools/visioncheck.py`.

### Changed

- TensorFold v0.3.6.2 to v0.3.6.3. Typed tool parameters are upstream (TensorFold #75), so that patch is gone and
  the speed patches are renumbered 0001-0007. Replies unchanged.

## [0.2.0] - 2026-09-29

Commit `4cd9956`. TensorFold v0.3.6.2. Image `v0.3.6.2-82e893ed2bcc`.

### Changed

- Default pool 5 streams x 262,144 tokens (1,310,720-token KV pool), up from 4. Measured: 119.3 tok/s aggregate
  prose decode with 5 concurrent requests, 27.0 per request.
- Qwen's thinking-mode sampling is pinned: temperature 1.0, top_p 0.95, top_k 20.
- `start.sh` does everything: it runs `scripts/prepare.sh` when needed (pulls the prebuilt image, else builds;
  downloads and checks the checkpoint), shows progress and the server's log, and runs a smoke test.
  `./start.sh restart` checks new arguments before it stops the running server.

### Added

- `CREDITS.md`, and `LICENSE` with TensorFold's notice for the patches.

### Fixed

- No Hugging Face token in the container or on command lines; no orphaned log follower.
- `HOST` is honoured by the readiness checks, and the disk check counts the image.
- Correct exit codes with `FOREGROUND=1`, and a start lock.
- The native SSD reader patch reads `errno` before locking.
- The tools run on Python 3.11 and take `API_URL`.

## [0.1.0] - 2026-09-29

Commit `7893602`. TensorFold **v0.3.6.2**. Image `v0.3.6.2-b3fd6cff9b72`.

### Added

- `start.sh` serves `Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP` on one DGX Spark: 4 x 262,144 context,
  OpenAI-compatible API on port 8888. `stop.sh` stops it.
- Eight patches over TensorFold: typed tool parameters, live token counters, SSD read-ahead and a native SSD reader
  for the n-gram tables, tiled sparse-attention select, stream draft stats, configurable prefill rows (a port of
  TensorFold #40 by [MovieMaker93](https://github.com/MovieMaker93)), and copy drafts. Prefill ~1.7x, decode +4%,
  byte-identical output.
- `scripts/prepare.sh` builds the image and downloads the checkpoint; `scripts/publish-image.sh` pushes the image
  to GitHub Container Registry; `scripts/config.sh` holds every setting.
- `tools/bench.py`, `tools/needle.py`, `tools/toolcheck.py`.
- `.github`: Sponsors, issue and PR templates.

[1.0.0]: https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/compare/v0.6.0...HEAD
[0.6.0]: https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/releases/tag/v0.1.0
