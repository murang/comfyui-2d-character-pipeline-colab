# Workflow 2 — Video Generation

Parent: [comfyui-animation-generation](./pipeline-overview.md). Related: [Workflow 3 — Spritesheet](./workflow-3-spritesheet.md) (consumes the mp4). Helper: [Workflow 1 — Pose Edit](./workflow-1-pose-edit.md) (can produce a specifically-posed keyframe if the default base character image is not suitable).

Takes the base character image and generates a short mp4 of the character performing the target animation (idle breathing, walking, running, jumping, …). Uses WAN 2.2 14B i2v with two-stage MoE eviction so the high-noise and low-noise experts never coexist in VRAM on a 24 GB card.

## Goal

Extrapolate a short motion clip from a single character image. The image anchors the character identity and starting frame; the positive prompt describes the motion; WAN 2.2 i2v hallucinates the rest of the frames from there.

This workflow takes a **single** keyframe and lets WAN invent the full motion, rather than requiring a start + end keyframe pair and interpolating between them. That is both simpler (no end-keyframe authoring) and more forgiving (no "end pose must match start in facing direction and envelope" failure mode) — in exchange for slightly less control over where the motion ends up.

## Input / output

**Input:**

- `F:/ComfyUI/input/keyframe_<animation>.png` — the starting keyframe (512×512). Normally this is the shared base character image. If a specific starting pose is required, use [Workflow 1 — Pose Edit](./workflow-1-pose-edit.md) to produce a posed variant first, then copy its output here:

  ```bash
  cp F:/ComfyUI/output/character_pipeline/base_animations/<animation>/poses/posed_<animation>_NNNNN_.png \
     F:/ComfyUI/input/keyframe_<animation>.png
  ```

**Output:**

- `F:/ComfyUI/output/character_pipeline/base_animations/<animation>/<animation>_NNNNN_.mp4` — the rendered video clip at 512×512, 16 fps.

## Implementation

**Workflow file:** `F:/ComfyUI/user/default/workflows/w2-video-gen/workflow_api.json`.

Run the [W2 driver](../drivers/run_w2_video_gen.py) from this repository. Pass `--source-image <path>` to animate a reference directly, or omit it to use a W1 keyframe. Use `--help` for the server, directory and tiled VAE options.

### Selecting a motion

`--motion` selects the action prompt. Available presets are `idle_breathing`, `sprint_stop`, `jump_land`, `dodge_roll`, `spin_jump` and `wave_bow`. Each describes the action in sequence and asks Wan to preserve the reference character’s appearance in a fixed, full-body shot.

Run the following example from the repository root with ComfyUI listening on port 8188 in Colab.

```bash
python drivers/run_w2_video_gen.py --comfyui-root /content/ComfyUI --comfy-url http://127.0.0.1:8188 \
  --source-image samples/inputs/forest_scout.png --motion dodge_roll --animation-name hero_roll --frames 49
```

This requests a 49-frame roll and writes the MP4 under `output/character_pipeline/base_animations/hero_roll/`. Use `--animation-name` to choose a directory for the take. With an explicit source image the directory defaults to the motion key, or `idle_breathing` if no preset is selected.

### Writing a custom prompt

In [Colab](../colab/character_animation.ipynb), upload a reference image together with a [plain text prompt](../samples/inputs/wave.txt) or a [JSON file with multiple actions](../samples/inputs/actions.json). Each action starts from the same image. Include any framing and appearance instructions in the prompt itself.

On the command line, pass the prompt text directly. For example, in Bash you can read the text from the sample file.

```bash
python drivers/run_w2_video_gen.py --comfyui-root /content/ComfyUI --comfy-url http://127.0.0.1:8188 \
  --source-image samples/inputs/forest_scout.png --animation-name wave \
  --positive-prompt "$(cat samples/inputs/wave.txt)" --negative-prompt "extra arms, camera shake, flicker"
```

Use `--positive-prompt` on its own to keep the default exclusions for identity changes, visual artifacts and camera movement. Set `--negative-prompt ""` to clear them. Custom prompts and `--motion` are mutually exclusive. If you omit both the preset and the custom prompts, W2 uses the original faceless-character idle prompts, regardless of the animation name.

Put essential instructions in the positive prompt. The driver supplies both text inputs, but both W2 samplers use CFG 1 by default. At that scale [ComfyUI normally skips negative conditioning](https://github.com/Comfy-Org/ComfyUI/blob/dc3f8f314a987d23115ed278693e76cf6e72a5a0/comfy/samplers.py#L551-L567).

### Node graph

1. `UnetLoaderGGUF` (high-noise expert) → `ModelSamplingSD3` (shift 8) → `KSamplerAdvanced` **stage 1** (`add_noise=enable`, steps 4, `start_at_step=0`, `end_at_step=2`, `return_with_leftover_noise=enable`).
2. Stage 1 latent → `VRAMUnloadModel` (evicts the high-noise patcher from VRAM) → latent passthrough.
3. `UnetLoaderGGUF` (low-noise expert) → `ModelSamplingSD3` (shift 8) → `KSamplerAdvanced` **stage 2** (`add_noise=disable`, steps 4, `start_at_step=2`, `end_at_step=10000`, `return_with_leftover_noise=disable`).
4. Stage 2 latent → `VRAMUnloadModel` (evicts the low-noise patcher) → `VAEDecode`.
5. `VAEDecode` → optional `ImageFromBatch` → `CreateVideo` (fps 16) → `SaveVideo` into `character_pipeline/base_animations/<animation>/<animation>` (`_NNNNN_.mp4` counter + extension added automatically).

The single-image conditioning node is `WanImageToVideo` (not `WanFirstLastFrameToVideo`) — it takes just `start_image`, which is how single-keyframe i2v works in ComfyUI master.

### Output frame count

`--frames` (Colab `FRAMES`) sets the exact MP4 frame count. The driver rounds `WanImageToVideo.length` up to the next valid `4n + 1` value when needed. In that case, `ImageFromBatch` keeps the first requested frames after VAE decoding, before encoding the MP4. For example, `--frames 80` generates 81 frames and saves the first 80. Use `--frames 80` in W3 for the matching sheet.

The driver accepts integers from 1 to 4096, the limit for `ImageFromBatch.length`. Available GPU memory can limit practical clip lengths well below that. If you also plan to run the separate W4 cosmetic workflow, choose a `4n + 1` output count because W4 still requires it.

| Frames | Seconds |
|---|---|
| 13 | ~0.8 s |
| 17 | ~1.0 s |
| 25 | ~1.6 s |
| 33 | ~2.0 s |
| 49 | ~3.0 s |
| 80 | 5 s |

Default: **33** (2 s). Idle / breathing / subtle motion plays well at 25-33; walking / running cycles typically want 33-49.

### Two-stage VRAM eviction (the critical part)

The WAN 2.2 i2v MoE architecture splits sampling across two expert UNETs (high-noise → low-noise), each ~10.1 GB on disk at Q5_K_M. Without eviction, both would coexist in VRAM plus UMT5 (~3.5 GB) + VAE + activations, which overruns a 24 GB card.

The workflow wires **two** `VRAMUnloadModel` instances:

- **After stage 1**, before stage 2 loads: evicts the high-noise patcher so the low-noise `UnetLoaderGGUF` has room to allocate.
- **After stage 2**, before `VAEDecode` and before the workflow ends: evicts the low-noise patcher so the next run's high-noise load doesn't stack on top.

`VRAMUnloadModel` is a custom node at `F:/ComfyUI/custom_nodes/comfyui_vram_helpers/__init__.py`. It meta-tensors the target `nn.Module` in place (`inner.to('meta')`) — freeing all CUDA allocations — and surgically pops the upstream loader chain from ComfyUI's `PromptExecutor.caches.outputs` so the **next** enqueue re-loads the expert from disk instead of reusing the now-meta-tensored ModelPatcher (which would crash with `Tensor.item() cannot be called on meta tensors`).

**Validation:** the ComfyUI log should show two `[VRAMUnloadModel] dropping … dropped …` pairs per run, each freeing ~10.8 GB:

```
[VRAMUnloadModel] dropping: GGUFModelPatcher<WAN21> […, weights=10.80 GB]
[VRAMUnloadModel] dropped:  GGUFModelPatcher<WAN21> […, weights=10.80 GB] | VRAM freed: +10.80 GB (free 7.91 -> 18.71 GB)
[VRAMUnloadModel] invalidated output cache for nodes: 1, 3
… then stage 2 …
[VRAMUnloadModel] dropping: GGUFModelPatcher<WAN21> […, weights=10.80 GB]
[VRAMUnloadModel] dropped:  GGUFModelPatcher<WAN21> […, weights=10.80 GB] | VRAM freed: +10.80 GB (free 7.92 -> 18.72 GB)
[VRAMUnloadModel] invalidated output cache for nodes: 4, 6
```

If either pair is missing, the next run will either OOM on dual-resident experts or crash with the meta-tensor error. Fetch logs from `F:/ComfyUI/user/comfyui_8000.log` or via `GET /internal/logs/raw`.

## Models used

All present at `F:/ComfyUI/models/`.

| File | Location | Size (disk) | Purpose |
|---|---|---|---|
| `wan2.2_i2v_high_noise_lightx2v_Q5_K_M.gguf` | `models/unet/` | ~10.8 GB | WAN 2.2 high-noise expert (stage 1), distilled lightx2v 4-step baked in. |
| `wan2.2_i2v_low_noise_lightx2v_Q5_K_M.gguf` | `models/unet/` | ~10.8 GB | WAN 2.2 low-noise expert (stage 2), distilled lightx2v 4-step baked in. |
| `umt5-xxl-encoder-Q5_K_M.gguf` | `models/text_encoders/` | — | UMT5-XXL text encoder, GGUF Q5_K_M variant. Loaded via `CLIPLoaderGGUF` with `type=wan`. |
| `wan_2.1_vae.safetensors` | `models/vae/` | — | WAN 2.1 VAE (**not** 2.2 — WAN 2.2 14B i2v inherited the 2.1 VAE; using `wan2.2_vae.safetensors` gives a `36 vs 64 channels` error). |

Pulled from [jayn7/WAN2.2-I2V_A14B-DISTILL-LIGHTX2V-4STEP-GGUF](https://huggingface.co/jayn7/WAN2.2-I2V_A14B-DISTILL-LIGHTX2V-4STEP-GGUF). The 4-step lightx2v distillation is baked into the GGUF — no separate LoRA needed (unlike the fp8 variant).

### Required custom nodes

- [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) — `UnetLoaderGGUF`, `CLIPLoaderGGUF`.
- `comfyui_vram_helpers` — in-tree at `F:/ComfyUI/custom_nodes/comfyui_vram_helpers/`. Provides `VRAMUnloadModel` (MODEL passthrough via LATENT) and `VRAMUnloadClip` (CLIP eviction via CONDITIONING passthroughs, used by Workflow 1).

## VRAM usage

Measured on a 24 GB RTX 3090 at 512×512:

| Moment in the run | VRAM used (GPU) |
|---|---|
| Idle baseline (no models loaded) | ~0 GB |
| After stage-1 high-noise load + UMT5 + VAE | ~16 GB |
| Peak during stage 1 sampling | ~18 GB |
| After stage-1 eviction (before stage 2 loads) | ~6 GB |
| Peak during stage 2 sampling | ~18 GB |
| After stage-2 eviction (before VAE decode) | ~6 GB |
| VAE decode at 33 frames × 512² | ~8 GB |

Peak ~18 GB on a 24 GB card, with enough headroom for the OS. The two-stage eviction is what keeps the peak below 20 GB — without it, stage 2 tries to load a fresh 10.8 GB expert on top of the resident stage 1 and overruns.

## Configuration knobs

The CLI accepts the input, animation name and frame count. The driver defines the sampling defaults.

| Knob | Default | Effect |
|---|---|---|
| `--motion` | Unset | Selects a motion preset with appearance-preserving prompts. |
| `--positive-prompt` | Unset | Supplies a complete, nonempty description of the motion and shot. |
| `--negative-prompt` | `DEFAULT_NEGATIVE` for custom prompts | Overrides the exclusions for `--positive-prompt`. Requires a custom positive prompt. |
| `--animation-name` | Motion key, or `idle_breathing` when no preset is selected | Names the output directory. With a W1 keyframe and no explicit directory name, the driver follows the latest version for that base name. |
| `--source-image` | Latest W1 keyframe | Path to a character image to stage as the first frame. |
| `SEED` | `92003` | Applied to both sampler stages. Re-roll if the motion has ghost limbs or jitter. |
| `--frames` / `NUM_FRAMES` | `33` | Output frame count. Pass the same value to Workflow 3. |
| `FPS` | `16` | `CreateVideo` frame rate. |
| `POS_PROMPT` | Original idle prompt | Used when neither a preset nor custom prompts are supplied. |
| `NEG_PROMPT` | Original faceless-character prompt | Used alongside `POS_PROMPT`. |

## Wall-time expectations

On a 3090, 33 frames at 512²:

- **Cold first run** (models load from disk): ~4-5 min.
- **Warm subsequent runs** (UMT5 + VAE stay hot, only the two experts re-load): ~2.5-3 min.

Per-stage breakdown (warm):

| Stage | Wall time |
|---|---|
| Stage 1 high-noise sampling (4 steps) | ~40 s |
| `VRAMUnloadModel` drop #1 | <1 s |
| Stage 2 low-noise load + sampling | ~60 s |
| `VRAMUnloadModel` drop #2 | <1 s |
| VAE decode (33 frames, non-tiled) | ~15 s |
| Video encode + save | ~5 s |

## Troubleshooting

### `36 vs 64 channels` error at VAE decode

Wrong VAE. Must be `wan_2.1_vae.safetensors`, **not** `wan2.2_vae.safetensors`. The WAN 2.2 VAE is for the 5B ti2v model.

### OOM during stage 2 / long hang at 99 % VRAM

`VRAMUnloadModel` between stages didn't fire (or its cache-invalidation hook broke after a ComfyUI upgrade). Check the log for the `[VRAMUnloadModel] dropping / dropped` lines after stage 1.

- If the lines are missing: the node isn't wired correctly. Verify node IDs 19 and 20 in the workflow are present and that 19's `latent` input comes from stage 1's latent output, and 20's `latent` input comes from stage 2.
- If the lines are present but OOM still happens: a ComfyUI upgrade may have broken the stack-walking cache hook. Fallback: `POST http://127.0.0.1:8000/free` with `{"unload_models": true, "free_memory": true}` before every enqueue. Every run then starts cold (~+40 s of text-encode + VAE load) but is correct.

### `RuntimeError: Tensor.item() cannot be called on meta tensors` on a re-run

`VRAMUnloadModel`'s cache invalidation didn't fire. ComfyUI cached the `UnetLoaderGGUF` output by reference, and on the second enqueue it tried to reuse the now-meta-tensored patcher.

- Check for the `[VRAMUnloadModel] invalidated output cache for nodes: …` line in the log. It should name nodes `1, 3` (ancestors of stage 1's VRAMUnloadModel) and `4, 6` (ancestors of stage 2's VRAMUnloadModel).
- If the line is missing, ComfyUI's `execution.execute()` may have been reshaped by an upgrade and the stack-walking hook can no longer locate `caches`. Restart ComfyUI or fall back to `POST /free` between runs.

## Current status

**Verified 2026-04-18 on `idle_breathing`.** Two-stage MoE eviction validated via log output (`[VRAMUnloadModel] dropped … +10.80 GB` for both stage 1 and stage 2). Cache invalidation also validated (`invalidated output cache for nodes: 1, 3` / `4, 6`). Peak VRAM stayed under 20 GB. Output: `F:/ComfyUI/output/character_pipeline/base_animations/idle_breathing/idle_breathing_00001_.mp4` (33 frames, 2 s at 16 fps).
