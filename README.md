# ComfyUI 2D Character Animation Pipeline

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/murang/comfyui-2d-character-pipeline-colab/blob/main/colab/character_animation.ipynb)　[从本地参考图和提示词开始](#google-colab--a100--g4--l4)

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

[在 Colab 打开角色动作工作台](https://colab.research.google.com/github/murang/comfyui-2d-character-pipeline-colab/blob/main/colab/character_animation.ipynb)，在「运行时 → 更改运行时类型」选择 A100、G4 或 L4。无需在本机安装 ComfyUI 或上传源码包。第 2 格默认挂载 Google Drive 保存结果并缓存模型。如需仅使用 Colab 临时磁盘，可同时取消勾选 `SAVE_TO_DRIVE` 和 `CACHE_MODELS_ON_DRIVE`。

生成新视频需要一张角色全身图（PNG、JPG、JPEG 或 WebP）和提示词文件（一个或多个 TXT，或一个 JSON）。首次试跑可下载[精灵参考图](samples/inputs/forest_scout.png)和[挥手提示词](samples/inputs/wave.txt)。示例图也需要手动上传。

1. **上传素材**。第 1 格可以一次选齐，也可以先选提示词或参考图，文件可放在不同文件夹。
2. **补齐素材，检查首帧和动作**。第 2 格从 GitHub 拉取 `main` 分支，显示提交号并检查 GPU。如果先传了 `jump.txt`，本格会自动打开选择窗口，只需补传参考图。如果先传了图片，就只补传提示词。取消补传后可直接重跑第 2 格，第 1 格的文件会保留。核对居中补白的首帧和每个动作的提示词。默认 33 帧，可选 17 帧试跑或 49 帧长动作。
3. **准备模型**。第 3 格安装 ComfyUI 和节点，并下载、校验四份 W2 模型。L4 或可用显存低于 32 GiB 时自动分块解码。
4. **生成视频**。第 4 格用同一张首帧和各自的提示词分别生成 512×512、16 fps 的 MP4。重跑时会解码检查已有视频，只补做缺失、损坏或帧数不符的动作。
5. **导出图集**。第 5 格先核对整批视频，再按需用 BiRefNet 去背景，生成每帧 128×128 的横排透明 PNG。取消勾选 `COLOR` 可导出灰度版。默认显示 Drive 保存目录，关闭 `SAVE_TO_DRIVE` 后会自动下载 ZIP。

### 如何写提示词

**TXT** 使用 UTF-8 编码。一个文件对应一个动作，可以多行，也可以同时上传多个 TXT。文件名去掉扩展名后用作动作名，空格等特殊字符会替换为下划线。模型直接使用文件中的正向提示词，建议写明动作顺序、镜头和要保留的角色特征。

**JSON** 适合批量动作和自定义反向提示词。上传[一个 JSON](samples/inputs/actions.json)和一张参考图即可。每个动作使用唯一的 `name`，可含中文、字母、数字、下划线和短横线，最长 64 个字符。

```json
{
  "actions": [
    {"name": "挥手", "prompt": "角色向镜头挥手两次，放下手臂。固定全身镜头，服饰与配色保持不变。", "negative_prompt": "镜头移动，手指变形，闪烁"},
    {"name": "跳跃", "prompt": "角色屈膝，双脚同时跳起，落地后站稳。镜头固定，头脚始终在画面内。"}
  ]
}
```

请把关键要求写在 `prompt` 中。省略 `negative_prompt` 会沿用通用反向提示词，填 `""` 可清空。反向提示词会保存并传给工作流，但 W2 默认使用 CFG 1，[ComfyUI 采样器](https://github.com/Comfy-Org/ComfyUI/blob/dc3f8f314a987d23115ed278693e76cf6e72a5a0/comfy/samplers.py#L551-L567)通常会跳过反向分支。

在 `actions` 中写 `{"motion": "jump_land"}` 可以使用[内置动作预设](drivers/motion_presets.py)。自定义动作和预设可以放在同一份清单里。

### 保存与恢复

生成或导出中断时，**保留当前 Colab 会话，重跑出错的第 4 或第 5 格**。重跑第 2 格会创建新批次。

- 第 5 格列出未完成或已变动的视频时，先重跑第 4 格，再运行第 5 格。重跑第 5 格会校验并复用当前视频对应的图集。图集齐全时无需启动 ComfyUI 或准备模型即可重新下载。
- 已收到任务 ID 时，重跑相同任务会先核对 ComfyUI 队列和历史记录。若提交时连接中断、未收到 ID，请先确认任务状态，避免重复生成。服务已退出时，下次需要推理会自动重启。
- 报错时请保留动作名、任务 ID、出错节点和异常信息。服务日志在 `/content/ComfyUI/.colab-runtime/server.log`，服务重启会保留之前的日志。释放运行时后，临时文件和任务记录会丢失。

如果模型下载中断，请保留当前运行时，直接重跑出错的第 3 格或第 5 格。下载器默认使用 HTTP 续传，遇到临时网络故障会自动重试。看到 `[skip]` 表示该文件已经通过校验，`[ready]` 表示新文件已就绪。若仍失败，请查看 `[error]` 后的文件名及 HTTP 状态或异常类型。

上传和生成的文件都在 Git 仓库之外。将批次目录中的 `reference.png` 和 `prompts.json` 一起重新上传，即可复用本批次的首帧和完整提示词。

- `SAVE_TO_DRIVE` 默认开启，将首帧、提示词、视频和图集保存到 `我的云端硬盘/CharacterPipeline/runs/<批次>/`。关闭后改存到 `/content/CharacterPipeline/runs/<批次>/`，释放运行时后临时文件会丢失。
- `CACHE_MODELS_ON_DRIVE` 默认开启，将 WAN 和 BiRefNet 缓存到 `我的云端硬盘/CharacterPipeline/models/`，约需 27 GB。已有的 `wan-models/` 缓存仍可复用。
- 第 1 格填写 `RESUME_MP4` 指向 Colab 或 Drive 上的已有 MP4，可跳过素材上传、WAN 下载和视频生成，直接导出图集。

在本机终端等待可用 GPU 并接收桌面通知，见 [macOS 和 Windows/WSL 使用说明](docs/colab-gpu-watch.md)。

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
