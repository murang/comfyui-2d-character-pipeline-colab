# Samples

End-to-end output from the pipeline as it has shipped, plus the base character image used as the seed input. Useful as:

- **Sanity check** — drop `inputs/source_idle_breathing.png` into ComfyUI's `input/` folder, run the pipeline, compare your output to `base_animations/idle/idle.png`. If they look close, your install is good.
- **Reference layout** — confirm cell size, frame count, and channel handling match what the runtime expects before you wire your own asset loader.

## `inputs/`

生成新视频需要一张角色全身图（PNG、JPG、JPEG 或 WebP）和提示词。可以直接填写 `PROMPT`，也可以上传 UTF-8 文件（一个或多个 TXT，或一个 JSON）。试跑时可下载下表中的精灵图和 `wave.txt`，在[角色动作 Colab](https://colab.research.google.com/github/murang/comfyui-2d-character-pipeline-colab/blob/main/colab/character_animation.ipynb) 第 2 格一起上传，`PROMPT` 留空。

文件在不同文件夹时，可以先上传 `wave.txt`，第 2 格会提示补传参考图。也可以先传图，再补传提示词。取消补传后，直接重跑第 2 格即可。示例图不会自动加载。后续在第 2 格选择「只换提示词」或「只换参考图」，即可复用另一项素材。

| File | Purpose |
|---|---|
| `source_idle_breathing.png` | The base character image used to seed every base animation in this sample set. Faceless on purpose — the runtime layers facial features and cosmetics on top. |
| [`forest_scout.png`](inputs/forest_scout.png) | 可选的全身参考图，展示原创绿衣精灵探路员。 |
| [`wave.txt`](inputs/wave.txt) | 单个动作。整份文件是挥手动作的正向提示词。 |
| [`actions.json`](inputs/actions.json) | 同一角色分别完成疾跑急停和起跳落地。每个动作有独立的 `name` 和 `prompt`。第一项自定义 `negative_prompt`，第二项沿用默认反向提示词。 |

<details>
<summary>绿衣精灵参考图的生成提示词</summary>

原创二维游戏角色，单张正方形白底全身动画首帧。主角是一位成年女性森林精灵探路员，深棕肤色、向两侧翘的精灵尖耳、银白色短卷发、琥珀色眼睛，苔绿色不对称叶片短斗篷，墨绿色灯笼短裤，暖橙色小挎包，软皮系带短靴。双手空着，手臂自然离开腰身，双脚稍分开，三分之四朝右站立，神态灵动。干净有粗细变化的深墨描边、大块平涂赛璐璐色彩，适合缩小到128像素的小型游戏人物。三头身比例，头发到靴底完整可见，角色约占画面高度七成，四周留足跳跃空间。背景纯白无阴影，单人，无文字、无边框。

</details>

The [jump timing preview](previews/forest_scout_jump.gif) uses five poses drawn by imagegen from the forest scout reference. The GIF places and times the poses along a jump arc. The notebook runs Wan to generate a new video for each action using your uploaded reference and prompts.

<details>
<summary>起跳落地分镜的生成提示词</summary>

Use case: identity-preserve. Create ONE wide horizontal sprite-animation keyframe lineup on a genuinely transparent background. Use the supplied image as the sole character and drawing-style reference. Exactly five isolated full-body drawings, equal scale, in one horizontal row, centered at 10%, 30%, 50%, 70%, 90% across the sheet; airy empty transparent gutters around all five figures, including accessories and hands. The five views are consecutive keys for one small vertical hop in place: (1) upright ready stance at rest, matching the reference; (2) anticipation, deep bent-knee crouch, hips lowered and arms swung slightly back, both boots still flat; (3) takeoff, hips rising, legs extended below with toes pointed and arms swinging up; (4) apex, both knees folded toward belly and elbows lifted for balance, hair and leaf cloak lightly floating; (5) soft landing, soles flat in a stable weight-bearing crouch, knees flexed, arms forward. Keep identical head size and proportions, locked camera and 3/4 facing screen-right throughout. Same original forest scout elf: warm deep brown skin, short white tousled wavy bob with the prominent cowlick, long pointed ears with gold hoops and dangling green leaves, amber eyes, olive leaf cape with round gold brooch, cream lace-up tunic, olive puffy breeches with leaf accents, dark wrist wraps and brown lace-up boots, orange crossbody satchel at her same near hip. Match the clean dark ink shapes and warm cel shading. Keep shoulders and pelvis coordinated and face recognizable across all five poses. All five boots and heads fully in frame. Transparent empty stage; exclude floor, cast shadows, props, text, labels, motion lines, grid lines, extra figures and repeated limbs. One even uncluttered contact sheet to cut into five separate sprites for a game.

</details>

## `base_animations/`

Greyscale RGBA sprite sheets produced by [W3](../workflows/w3-spritesheet/). Each is a horizontal strip of 128×128 cells.

| Animation | Frames | Loop mode |
|---|---|---|
| `idle/idle.png` | 33 | loop |
| `walking/walking.png` | 33 | loop |
| `in-air/in-air.png` | 9 | once (jump apex) |

The greyscale format lets a runtime tint each pixel at draw time (skin tone, etc.). If your runtime needs full-colour sprites instead, set `GREYSCALE = False` in the W3 driver.

## `layers/`

RGBA cosmetic sheets produced by [W5](../workflows/w5-cosmetic-spritesheet/). Each cosmetic has its own folder with one sub-folder per base animation and a sprite sheet inside that aligns pixel-for-pixel with the corresponding base animation.

| Cosmetic | Type |
|---|---|
| `hair_style_1/` | Hair |
| `hair_style_2/` | Hair |
| `eye_style_1/` | Eyes (no paired iris — bakes default iris) |
| `eye_style_2/` + `iris_style_2/` | Eyes paired with tintable iris |
| `eye_style_3/` + `iris_style_3/` | Eyes paired with tintable iris |
| `face_1/` | Face details (mouth, nose, blush, …) |
| `shirt/` | Body — top |
| `pants/` | Body — bottom |

The eye + iris pairs were produced by W5 (eye sheet) plus the [iris green-key](../docs/iris-greenkey.md) post-processing script (iris sheet). The iris is authored bright green in the cosmetic reference image so a global colour-key isolates it; the runtime then tints the iris layer to the player's chosen eye colour.
