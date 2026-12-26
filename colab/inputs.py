"""Turn Colab upload bytes into a reusable W2 reference and prompt list."""

import json
import re
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path
from typing import Mapping

from drivers.motion_presets import DEFAULT_NEGATIVE, MOTIONS, motion_prompts


@dataclass(frozen=True)
class Action:
    name: str
    prompt: str
    negative_prompt: str = DEFAULT_NEGATIVE


def _action(item: dict, location: str) -> Action:
    if not isinstance(item, dict):
        raise ValueError(f"{location} 应为一个动作对象。")
    if "motion" in item:
        key = item["motion"]
        if not isinstance(key, str) or key not in MOTIONS:
            raise ValueError(f"{location} 的 motion 请选择 {', '.join(MOTIONS)}。")
        if item.keys() - {"motion", "name"}:
            raise ValueError(f"{location} 的预设 motion 只能搭配可选的 name。")
        name = item.get("name", key)
        prompt, negative = motion_prompts(key)
    else:
        unknown = item.keys() - {"name", "prompt", "negative_prompt"}
        if unknown:
            raise ValueError(f"{location} 有未知字段 {', '.join(sorted(unknown))}。")
        name = item.get("name")
        prompt = item.get("prompt")
        negative = item.get("negative_prompt", DEFAULT_NEGATIVE)
    if not isinstance(name, str) or not re.fullmatch(r"[\w-]{1,64}", name):
        raise ValueError(f"{location} 的 name 请用 1 至 64 个汉字、字母、数字、下划线或短横线。")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"{location} 的 prompt 不能为空，请描述角色动作。")
    if not isinstance(negative, str):
        raise ValueError(f"{location} 的 negative_prompt 必须是字符串。")
    return Action(name, prompt, negative)


def _read_prompts(path: Path, data: bytes) -> list[Action]:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"请将 {path.name} 以 UTF-8 编码保存后重新上传。") from exc
    if path.suffix.lower() == ".txt":
        name = re.sub(r"[^\w-]+", "_", path.stem).strip("_") or "action"
        return [_action({"name": name, "prompt": text.strip()}, path.name)]
    try:
        config = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path.name} 第 {exc.lineno} 行、第 {exc.colno} 列 JSON 格式有误。") from exc
    if not isinstance(config, dict) or config.keys() != {"actions"}:
        raise ValueError(f"{path.name} 顶层应只包含 actions 字段。")
    items = config["actions"]
    if not isinstance(items, list) or not items:
        raise ValueError(f"{path.name} 需要一个非空的 actions 数组。")
    return [_action(item, f"{path.name} 第 {i} 项") for i, item in enumerate(items, 1)]


def _first_frame(data: bytes):
    from PIL import Image, ImageOps

    try:
        with Image.open(BytesIO(data), formats=("PNG", "JPEG", "WEBP")) as image:
            rgba = ImageOps.exif_transpose(image).convert("RGBA")
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError("无法读取参考图，请重新上传有效的 PNG、JPEG 或 WebP 图片。") from exc
    rgba = ImageOps.contain(rgba, (512, 512), method=Image.Resampling.LANCZOS)
    frame = Image.new("RGB", (512, 512), "white")
    frame.paste(rgba, ((512 - rgba.width) // 2, (512 - rgba.height) // 2), rgba)
    return frame


def prepare_inputs(uploads: Mapping[str, bytes], run_dir: Path) -> list[Action]:
    """Validate all inputs before creating the run. Never use upload paths for writes."""
    images, prompts = [], []
    for filename, data in uploads.items():
        path = Path(filename)
        suffix = path.suffix.lower()
        if suffix in {".png", ".jpg", ".jpeg", ".webp"}:
            images.append(data)
        elif suffix in {".txt", ".json"}:
            prompts.append((path, data))
        else:
            raise ValueError(f"不支持 {path.name}，请只选择参考图和 TXT 或 JSON 提示词。")
    if len(images) != 1 or not prompts:
        raise ValueError("请同时选择一张参考图和至少一个提示词文件。")
    if len(prompts) > 1 and any(path.suffix.lower() == ".json" for path, _ in prompts):
        raise ValueError("请选择一个 JSON 或一至多个 TXT，不能混用。")

    actions = [action for path, data in prompts for action in _read_prompts(path, data)]
    seen = set()
    for action in actions:
        if action.name.casefold() in seen:
            raise ValueError(f"动作名重复，请修改 {action.name}。")
        seen.add(action.name.casefold())

    frame = _first_frame(images[0])
    run_dir.mkdir(parents=True)
    frame.save(run_dir / "reference.png")
    manifest = {"actions": [asdict(action) for action in actions]}
    (run_dir / "prompts.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return actions
