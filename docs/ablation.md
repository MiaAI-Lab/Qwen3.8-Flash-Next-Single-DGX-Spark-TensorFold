# Per-request abliteration

Patches 0014 to 0016 let the server apply an abliteration at run time, per request. The served checkpoint stays the
stock one, and a request that names an identity in `TENSORFOLD_IDENTITIES` gets that abliterated model's reply from the
same weights, in the same decode round as everyone else. Requests that name no identity are unchanged byte for byte.

## How it works

An abliterated build edits the residual-stream writers to `W' = W - R diag(lam) R^T W`, with `R` the refusal directions
(orthonormal rows) and `lam` the strengths, so each writer's output becomes `y - R diag(lam) (R^T y)`. The engine
subtracts that term at run time, on the rows of requests that named an identity. It does so for the token mixers' output
projections (`linear_attn.out_proj`, `self_attn.o_proj`) with `lam_attn` and for the shared expert's down projection
with `lam_shared`, from the identity's `first_layer` up. The MTP draft head is left alone, since the main forward pass
verifies its drafts.

A baked checkpoint requantises the edited weights, so it is close to the run-time correction but not bit-equal with it.

## Settings

| Setting | Meaning |
|---|---|
| `TENSORFOLD_IDENTITIES` | `id=path` entries separated by commas, at most 32. The id is the model name a request uses and the path is its directions file inside the container. `/v1/models` lists every id |
| `TENSORFOLD_ABLATE`, `TENSORFOLD_ABLATE_MODEL` | one identity the short way (the file and the model id), read only while `TENSORFOLD_IDENTITIES` is unset |
| `TENSORFOLD_ABLATE_SCALE` | multiplies every identity's strengths (default 1), for tuning runs |
| `ABLIT=2`, `ABLIT_DIRECTIONS_SHA256` | the house-qsa identity in one switch (below) |

`start.sh` passes every `TENSORFOLD_*` variable into the container and mounts the Hugging Face cache at
`/root/.cache/huggingface`, so a file under `~/.cache/huggingface/ablate/` needs no extra mount.

```bash
TENSORFOLD_IDENTITIES="Qwen3.8-Flash-Next-abliterated=/root/.cache/huggingface/ablate/abliterated.safetensors" ./start.sh
```

The engine logs one `identity i id: ...` line for each at load, and a file that fails its checks stops the load with the reason.

## ABLIT=2

`ABLIT=2` sets this up for drowzeys's house-qsa abliteration, the overlay `ABLIT=1` grafts. The stock model stays
`SERVED_NAME`, unchanged, and the abliterated one is `SERVED_NAME-abliterated`, both from the stock weights.

```bash
ABLIT=2 ./start.sh restart
```

It downloads nothing that `ABLIT=1` doesn't. `prepare.sh` fetches the overlay's sidecar
(`fp4-local/house-qsa-oproj-mxfp8-L3-47.safetensors`) and its `HOUSE_QSA_MXFP8.json` at the pinned `ABLIT_REVISION`
(`c44f5b92`), which needs the same `HF_TOKEN` as `ABLIT=1` because the repo is gated. It then recovers the per-layer
directions file from them with `tools/ablate_from_overlay.py`, inside the image and with no network. That takes about
4 minutes on the CPU, once, and writes 246,192 bytes under `HF_CACHE/tensorfold-qwen38/`. The result is the same bytes on
every run, so `prepare.sh` and `start.sh` check it against `ABLIT_DIRECTIONS_SHA256`
(`f5941a3b085e340c4e3bb94319b7a76367fe0130e24f30a2013d9767a75978dc`) and stop on a mismatch.

You can write a file of your own the same way (below) and list it in `TENSORFOLD_IDENTITIES`, which then takes
precedence. Like the overlay, `ABLIT=2` fits only `nvidia/Qwen3.8-Flash-Next-FP4-Local` at `b9ce18a6`. Don't list
identities with `ABLIT=1`, because every request, the stock id included, already runs on the overlay's abliterated weights.

## Directions files

A global file applies the same directions at every layer from `first_layer` up.

| Tensor | Meaning |
|---|---|
| `directions` [k, d] fp32 | orthonormal rows, k <= 4 |
| `lam_attn` [k], `lam_shared` [k] fp32 | the strengths for the token mixers and the shared expert |
| `first_layer` [1] int64 | the first layer edited |

A per-layer file (patch 0016) edits only the layers it lists, each with a direction of its own, the way
`W' = D (W - lam v v^T W)` does, with `D` a per-row rescale such as a row-norm restore. At a listed layer the token
mixer's output becomes `D (y - lam (v . y) v)`, and other layers and the shared expert are left alone.

| Tensor | Meaning |
|---|---|
| `layers` [n] int64 | the layers it edits, increasing |
| `directions` [n, d] fp32 | one unit direction for each listed layer |
| `lam` [n] fp32 | each layer's strength |
| `row_scale` [n, d] fp32 | each layer's `D`, optional (ones when absent) |

`tools/ablate_from_overlay.py` writes a per-layer file from a baked overlay of `self_attn.o_proj` weights (MXFP8, like
the stock checkpoint) and each layer's `lam`, for example drowzeys's house-qsa sidecar and its `HOUSE_QSA_MXFP8.json`.
It prints each layer's reconstruction error, which should match the overlay's own requantisation error. It needs torch,
which the image's base has.

```bash
docker run --rm -v ~/.cache/huggingface:/root/.cache/huggingface -v "$PWD":/w nvcr.io/nvidia/pytorch:26.07-py3 \
  python3 /w/tools/ablate_from_overlay.py /root/.cache/huggingface/hub/models--nvidia--Qwen3.8-Flash-Next-FP4-Local/snapshots/<rev> \
  /w/house-qsa-oproj-mxfp8-L3-47.safetensors /w/HOUSE_QSA_MXFP8.json /root/.cache/huggingface/ablate/house-qsa.safetensors
```

## Behaviour

- Each identity keeps prompt states of its own, so a conversation's next turn resumes its own identity's state and never
  the stock model's or another identity's.
- A pass whose rows name no identity launches nothing extra, and an identity's kernels run only at the layers it edits.
  With `TF_FLASHNEXT_MOE_B16=1`, a pass that holds an identity row keeps its MoE slots in fp32.
- Two ranks (TP=2) are refused at load.
- The server refuses to start when the list is malformed, names an id twice, has more than 32 entries, or uses the served
  name or an alias as an identity id, and the load stops on a `first_layer` past the last layer (47).

## Checks

`tools/verify_ablate.py` sends one long prompt twice to each model id it is given, by default the stock `SERVED_NAME` and
`SERVED_NAME-abliterated`. The second pass has to resume that id's own kept state and give the same greedy reply as the
first. `start.sh` runs it after its smoke test whenever identities are listed and the window holds its ~12k-token prompt,
and the start fails if it does. `tools/exact.py` and `tools/toolcheck.py` take `MODEL=SERVED_NAME-abliterated` to run on
the identity, and `tools/test_ablit2_config.py` checks offline what `ABLIT=2` sets in `scripts/config.sh`.
