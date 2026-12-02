# ComfyUI 2D Character Animation Pipeline

A set of ComfyUI workflows that turn a **single character image** into a full library of layered 2D animation sprite sheets — base motion plus separately-tintable cosmetic layers (hair, eyes, clothing, …) — pixel-aligned for runtime composition.

Designed for **24 GB VRAM** (e.g. RTX 3090). All workflows are tuned to peak at ~22.5 GB so the OS / browser / display compositor have headroom.

> **This repo is harness-driven** It's design to be run fully automatically by an AI agent such as Claude code or Cursor. The workflows are shipped in **API format** (the JSON ComfyUI's `/prompt` endpoint accepts) — they are **not** visual / UI workflows and will not appear as a laid-out node graph if you drag them into ComfyUI's editor.
>
> If you want to inspect or edit the graph visually, modern ComfyUI versions can auto-arrange nodes from API JSON, but layouts will be ad-hoc — these workflows were authored and maintained as API JSON, not in the UI.
>
> See [`docs/harness-integration.md`](docs/harness-integration.md) for the drive protocol and minimal Python / Node examples.

![pipeline overview](samples/base_animations/idle/idle.png)

 Idle base animation produced by W2 → W3 from the seed input at [`samples/inputs/source_idle_breathing.png`](samples/inputs/source_idle_breathing.png). Greyscale RGBA so the runtime can tint pixels at draw time. See [`samples/`](samples/) for the full sprite-sheet set this pipeline produced.

## What this pipeline produces

- **Base animations** — greyscale RGBA sprite sheets for idle, walking, jumping, …. Each sheet is a horizontal strip of equal-sized cells. Frame count and cell size are configurable per animation.
- **Cosmetic layers** — RGBA sprite sheets for hair, eyes, clothing, etc. Each cosmetic layer is pixel-identical in layout to the base animation it pairs with, so a runtime stacks `cosmetic.png` over `base.png` without re-alignment.
- **Eye / iris pairs** — the iris ships as a separate near-white greyscale sheet so the runtime can tint it to the player's chosen eye colour without affecting sclera, lashes, or specular highlights.

## Two pipelines, five workflows

```
                                 ┌──────────────────────────────┐
                                 │ Pipeline 1: BASE ANIMATIONS  │
                                 └──────────────────────────────┘
   character image  ─►  [W1 helper: pose edit]  ─►  posed keyframe
        │
        └──────────────────────────────────────────►  [W2: video gen]  ─►  base.mp4
                                                            │
                                                            └─►  [W3: spritesheet]  ─►  base sprite sheet  ✓


                                 ┌──────────────────────────────┐
                                 │ Pipeline 2: COSMETIC LAYERS  │
                                 └──────────────────────────────┘
   base.mp4
   cosmetic reference image  ─►  [W4: cosmetic inpaint, two-pass]  ─►  cosmetic.mp4
                                                                              │
                                                                              └─►  [W5: cosmetic spritesheet]  ─►  cosmetic sprite sheet  ✓
                                                                                                                  (+ iris green-key script for eye cosmetics)
```

| Workflow | Model | Purpose |
|---|---|---|
| [W1 — Pose Edit](docs/workflow-1-pose-edit.md) (helper) | Qwen-Image-Edit 2509 + InstantX ControlNet-Union | Pose a character from an OpenPose skeleton. Used to produce the seed image for W2 or a one-off posed keyframe. |
| [W2 — Video Generation](docs/workflow-2-video-gen.md) | WAN 2.2 i2v 14B (Q5_K_M GGUF) + Lightx2v 4-step distill | Image-to-video: extrapolate motion from a single frame. |
| [W3 — Sprite Sheet](docs/workflow-3-spritesheet.md) | BiRefNet (background removal) | Horizontal greyscale RGBA sprite sheet from the W2 mp4. |
| [W4 — Cosmetic Inpaint](docs/workflow-4-cosmetic-inpaint.md) | Wan 2.1 VACE 14B + CausVid V2 LoRA + SAM3 (mask) | Two-pass inpainting: paint the cosmetic onto the base motion while preserving non-cosmetic pixels bit-exact. |
| [W5 — Cosmetic Sprite Sheet](docs/workflow-5-cosmetic-spritesheet.md) | SAM3 (segmentation) | Per-frame text-prompted segmentation → cosmetic-only RGBA sprite sheet, pixel-aligned with the base sheet. |
| [Iris Green-Key](docs/iris-greenkey.md) (script) | — | Post-processing script for eye cosmetics: extracts a tintable iris-only sheet from the W4 pass-1 mp4 via colour-keying. |

For the full pipeline overview and design rationale, see **[`docs/pipeline-overview.md`](docs/pipeline-overview.md)**.

## Prerequisites

### Hardware

- **NVIDIA GPU with ≥ 24 GB VRAM** (tuned on RTX 3090). All workflows aim for ~22.5 GB peak.
- **≥ 32 GB system RAM**.
- **~120 GB free disk** for model weights (most are GGUF Q5_K_M variants).

### Software

1. **ComfyUI** — install per the [official ComfyUI README](https://github.com/comfyanonymous/ComfyUI). Launch with `--reserve-vram 1` so ~1 GB stays unallocated for ComfyUI overhead.

2. **Custom node packs** — install per [`docs/custom-nodes.md`](docs/custom-nodes.md):
   - `comfyui_vram_helpers` (this repo, [`custom_nodes/`](custom_nodes/comfyui_vram_helpers/)) — two-stage VRAM eviction nodes
   - `ComfyUI-GGUF` — GGUF model loaders
   - `comfyui_controlnet_aux` — ControlNet utilities
   - `ComfyUI-RMBG` — BiRefNet + SAM3 segmentation
   - `ComfyUI-Manager` (optional but recommended) — auto-installs missing nodes

3. **Models** — download per [`docs/models.md`](docs/models.md). Total ≈ 80 GB for the full pipeline (Q5_K_M variants of WAN 2.2, WAN 2.1 VACE, Qwen-Image-Edit; SAM3, BiRefNet, several VAEs and ControlNets).

4. **ComfyUI MCP** — required if you're driving the pipeline from an LLM coding agent (Claude Code, Cursor, etc.). This repo was developed and validated against **[`comfyui-mcp` by artokun](https://github.com/artokun/comfyui-mcp)** — install with:

   ```bash
   # Add to your MCP config (Claude Code: ~/.claude.json under "mcpServers")
   {
     "comfyui": {
       "type": "stdio",
       "command": "npx",
       "args": ["-y", "comfyui-mcp"],
       "env": {}
     }
   }
   ```

   That MCP exposes `enqueue_workflow`, `get_job_status`, `get_history`, `modify_workflow`, `start_comfyui` / `stop_comfyui`, `clear_vram`, `download_model`, and ~30 other tools that map directly to the operations these drivers perform. **Use the same MCP we use** — different ComfyUI MCPs expose different tool surfaces, and the prompt examples in [`docs/harness-integration.md`](docs/harness-integration.md) assume artokun's tool names.

## Google Colab · A100 / G4 / L4

在本机终端等待可用 GPU 并接收桌面通知，见 [macOS 和 Windows/WSL 使用说明](docs/colab-gpu-watch.md)。

在 Colab 中上传 [角色动作 Notebook](colab/character_animation.ipynb)，在运行时设置中优先选择 A100，然后按顺序执行。第 1 格选「本地 ZIP」，上传配套的 `character-pipeline-colab-actions.zip`。将改动推送到 fork 后，也可以选择「GitHub」并填写对应分支。

第 2 格默认用[原创绿衣精灵参考图](samples/inputs/forest_scout.png)生成「疾跑急停」和「起跳落地」。也可以勾选「待机呼吸」「闪避翻滚」「转身旋跳」「挥手鞠躬」。每段独立使用同一张参考图。换角色时，勾选 `UPLOAD_REFERENCE` 从电脑选图，或在 `IMAGE_PATH` 输入已挂载的 Drive 路径。

Notebook 会检测实际 GPU 和可用显存。A100 和 G4（NVIDIA RTX PRO 6000 Blackwell Server Edition）在可用显存达到 32 GiB 时使用标准解码，低于该值时采用低显存模式和分块解码。L4 始终采用分块解码。三种 GPU 共用约 24.22 GiB 的 W2 权重。每项动作默认输出 33 帧 MP4 和 4224×128 的彩色透明 PNG。也可用 17 帧试跑，或用 49 帧容纳较长的动作。

默认开启 `CACHE_MODELS_ON_DRIVE`，首次按需把 WAN 和 BiRefNet 下载到 `我的云端硬盘/CharacterPipeline/models/`，完整一套约占 27 GB。新会话会从 Drive 复制模型到本地磁盘进行推理；若旧版已建 `CharacterPipeline/wan-models/`，WAN 会继续使用该目录。

视频和图集默认保存到 `CharacterPipeline/runs/`。W2 先保存视频，再执行 W3。换卡或中断后，将已保存的 MP4 路径填入 `RESUME_MP4`，即可跳过 WAN，只用 BiRefNet 导出图集。

## Quick start

1. **Install** ComfyUI, ComfyUI MCP, the custom nodes, and the models per the prerequisites above.

2. **Choose a character image.** The example below uses the included [idle reference](samples/inputs/source_idle_breathing.png). W2 stages the file in ComfyUI's input folder.

3. **Launch ComfyUI** (`python main.py --port 8000 --reserve-vram 1`). The local drivers default to `F:/ComfyUI` and port 8000. W2 and W3 accept `--comfyui-root` and `--comfy-url` for other installations.

4. **Run W2 → W3** for a base animation, then **W4 → W5** for each cosmetic layer:

   ```bash
   python drivers/run_w2_video_gen.py --source-image samples/inputs/source_idle_breathing.png --animation-name idle_breathing
   python drivers/run_w3_spritesheet.py --animation-name idle_breathing

   python drivers/run_w4_cosmetic_inpaint.py # produces cosmetic.mp4
   python drivers/run_w5_cosmetic_spritesheet.py  # produces cosmetic sprite sheet
   ```

   Each driver has a small block of per-run knobs at the top (animation name, seed, etc.) — edit and re-run.

5. **Compare against the samples** at [`samples/base_animations/`](samples/base_animations/) and [`samples/layers/`](samples/layers/). If your output looks close, your install is healthy.

## Repo layout

| Directory | Contents |
|---|---|
| [`workflows/`](workflows/) | One folder per workflow. Each contains the API-format JSON (what ComfyUI's `/prompt` endpoint accepts) plus a short README pointing at the full doc. |
| [`drivers/`](drivers/) | Python workflow drivers. W2 and W3 share a standard-library client and accept source paths, frame counts and server settings on the command line. |
| [`custom_nodes/comfyui_vram_helpers/`](custom_nodes/comfyui_vram_helpers/) | Two ComfyUI nodes (`VRAMUnloadModel`, `VRAMUnloadClip`) for targeted VRAM eviction in multi-stage workflows. Drop into `ComfyUI/custom_nodes/`. |
| [`docs/`](docs/) | Pipeline overview, per-workflow design docs, model and custom-node install guides, harness-integration guide. |
| [`samples/`](samples/) | Working seed input + the full sprite-sheet output the pipeline produced — useful for sanity-checking your install. |
| [`tools/`](tools/) | Standalone helpers (OpenPose skeleton renderer, depth renderer, frame inspector). |

## Workflow format — API only, harness-driven

Every JSON in [`workflows/`](workflows/) is **API format** — a flat `{node_id: {class_type, inputs, _meta}}` dict. This is the format ComfyUI's `/prompt` endpoint accepts and the format any automated harness (Python script, MCP-enabled coding agent, Node script, curl one-liner) consumes.

These workflows are **not** UI workflows. They were authored and maintained as API JSON — there is no saved node layout, no manually-arranged graph, no widget-position metadata. If you drag one into ComfyUI's editor, modern versions will auto-arrange the nodes so you can inspect the structure, but the result is ad-hoc and not optimised for human editing. **The intended way to use this repo is to POST workflows to ComfyUI from a harness, not to click "Queue" in the UI.**

The Python drivers in [`drivers/`](drivers/) are reference harnesses — they read the workflow JSON, patch a few inputs (animation name, seed, …), POST to `/prompt`, poll `/history`, and return the output paths. Each driver also handles cross-workflow gluing the workflows themselves can't express: passing W2's output mp4 path into W3's `LoadVideo` node, version-bumping output directories, sweeping seeds across re-runs, picking the latest mp4 from a versioned folder. **If you re-implement in another language, you re-implement that orchestration too.** See [`docs/harness-integration.md`](docs/harness-integration.md) for a minimal language-agnostic drive loop and Python / Node examples.

## Documentation

- **[`docs/pipeline-overview.md`](docs/pipeline-overview.md)** — full pipeline design, rationale, hardware tuning rules.
- **[`docs/workflow-1-pose-edit.md`](docs/workflow-1-pose-edit.md)** — W1 helper (Qwen-Image-Edit + ControlNet).
- **[`docs/workflow-2-video-gen.md`](docs/workflow-2-video-gen.md)** — W2 (WAN 2.2 i2v).
- **[`docs/workflow-3-spritesheet.md`](docs/workflow-3-spritesheet.md)** — W3 (BiRefNet → greyscale strip).
- **[`docs/workflow-4-cosmetic-inpaint.md`](docs/workflow-4-cosmetic-inpaint.md)** — W4 (VACE inpaint, two-pass bootstrap).
- **[`docs/workflow-5-cosmetic-spritesheet.md`](docs/workflow-5-cosmetic-spritesheet.md)** — W5 (SAM3 → cosmetic-only strip).
- **[`docs/iris-greenkey.md`](docs/iris-greenkey.md)** — eye cosmetic post-processing.
- **[`docs/models.md`](docs/models.md)** — full model list with download links and disk-path conventions.
- **[`docs/custom-nodes.md`](docs/custom-nodes.md)** — custom-node install instructions.
- **[`docs/harness-integration.md`](docs/harness-integration.md)** — driving these workflows from MCP / Python / Node / any harness.

## Contributing

Issues and PRs welcome. The pipeline has been validated on idle, walking, and in-air animations on a single base character — extending to new animations or new cosmetic categories should "just work" via the configuration knobs at the top of each driver, but feedback on edge cases is appreciated.

## License

[MIT](LICENSE) — use, modify, and redistribute freely. If this saves you time, a credit link back is appreciated but not required.
