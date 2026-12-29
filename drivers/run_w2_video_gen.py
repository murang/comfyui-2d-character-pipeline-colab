"""Generate a Wan 2.2 animation from a W1 keyframe or an explicit source image.

Set --frames to the exact MP4 frame count. At 16 fps, --frames 80 gives 5 seconds.
With no arguments, follow the latest version of idle_breathing under the
original local ComfyUI installation.
"""
import argparse
import json
from pathlib import Path

if __package__:
    from . import workflow_client as client
    from .motion_presets import DEFAULT_NEGATIVE, MOTIONS, motion_prompts
else:
    import workflow_client as client
    from motion_presets import DEFAULT_NEGATIVE, MOTIONS, motion_prompts

WORKFLOW_PATH = Path(__file__).parent.parent / "workflows" / "w2-video-gen" / "workflow_api.json"
ANIMATION_NAME_BASE = "idle_breathing"
SEED = 92003
NUM_FRAMES = 33
MAX_FRAMES = 4096  # ImageFromBatch.length limit for trimming and sprite sheet export.
FPS = 16

POS_PROMPT = (
    "A small chibi cartoon character stands perfectly still in place on a "
    "pure white background in a relaxed idle standing pose. The character "
    "is almost completely static — a near-frozen held pose with only the "
    "tiniest barely perceptible micro-motion, on the threshold of no "
    "motion at all. The arms hang relaxed at the sides and do not move, "
    "the head holds its position exactly, the torso stays still. The feet "
    "stay planted exactly in place and never move; the character does not "
    "bend, does not crouch, does not lean, does not turn, does not sway, "
    "does not walk, does not jump. Facing stays constant throughout — the "
    "character keeps the same side-profile direction in every frame. "
    "Extremely minimal motion, nearly static held pose, smooth and "
    "continuous, no jitter, no flicker, clean black line art outlines, "
    "flat colors, consistent lighting, pure white empty background."
)

NEG_PROMPT = (
    "heavy breathing, exaggerated breathing, deep breathing, panting, "
    "pronounced chest expansion, pronounced chest rise, large chest "
    "movement, inflating chest, deflating chest, heaving chest, "
    "swaying, bobbing, rocking, weight shifting, shifting weight, "
    "arm swing, arm swaying, head bobbing, head turning, head tilting, "
    "bending, crouching, leaning, squatting, kneeling, sitting, walking, "
    "jumping, turning, rotating, flipping, spinning, lunging, stretching, "
    "jerky motion, abrupt movement, sudden motion, twitching, shaking, "
    "flicker, jitter, warping, distorted, extra limbs, mangled anatomy, "
    "color shift, artifacts, blurry, face, eyes, mouth, nose, ears, blush, "
    "blush marks, pink cheeks, peach cheeks, cheek dots, freckles, facial "
    "features, hair, hat, clothing, clothes, shirt, pants, shoes, "
    "accessories, jewelry, shadow, drop shadow, cast shadow, ground "
    "shadow, floor shadow, shading below feet, dark shape under character, "
    "ellipse on ground, ground, floor, horizon, surface"
)


def _resolve_prompts(motion: str | None, positive_prompt: str | None,
                     negative_prompt: str | None) -> tuple[str, str]:
    if motion is not None:
        if positive_prompt is not None or negative_prompt is not None:
            raise ValueError("Choose either a motion preset or custom prompts.")
        return motion_prompts(motion)
    if positive_prompt is None:
        if negative_prompt is not None:
            raise ValueError("A negative prompt requires a custom positive prompt.")
        return POS_PROMPT, NEG_PROMPT
    if not isinstance(positive_prompt, str) or not positive_prompt.strip():
        raise ValueError("The positive prompt must be non-empty text.")
    if negative_prompt is not None and not isinstance(negative_prompt, str):
        raise ValueError("The negative prompt must be text.")
    return positive_prompt, DEFAULT_NEGATIVE if negative_prompt is None else negative_prompt


def wan_frame_count(frames: int) -> int:
    """Return the smallest WAN length (4n+1) covering the requested output."""
    if type(frames) is not int or not 1 <= frames <= MAX_FRAMES:
        raise ValueError(f"Output frame count must be an integer from 1 to {MAX_FRAMES}, got {frames!r}")
    return frames + (1 - frames) % 4


def build_workflow(animation_name: str, keyframe_image: str, frames: int = NUM_FRAMES,
                   tiled_decode: bool = False, *, motion: str | None = None,
                   positive_prompt: str | None = None, negative_prompt: str | None = None) -> dict:
    wan_frames = wan_frame_count(frames)
    wf = json.loads(WORKFLOW_PATH.read_text(encoding="utf-8"))

    # Match by _meta.title rather than node id / prompt text — text content
    # can be edited by the user in a way that fools a content heuristic.
    # Titles are stable in the JSON we author.
    load_image = create_video = save_video = cond_node = pos_text = neg_text = None
    sampler_nodes_list: list[str] = []
    for nid, node in wf.items():
        ct = node.get("class_type")
        title = node.get("_meta", {}).get("title", "").lower()
        if ct == "LoadImage":
            load_image = nid
        elif ct == "CLIPTextEncode":
            if "positive" in title:
                pos_text = nid
            elif "negative" in title:
                neg_text = nid
        elif ct == "KSamplerAdvanced":
            sampler_nodes_list.append(nid)
        elif ct == "VAEDecode" and tiled_decode:
            node["class_type"] = "VAEDecodeTiled"
            node["inputs"].update(tile_size=256, overlap=64, temporal_size=16, temporal_overlap=4)
        elif ct == "CreateVideo":
            create_video = nid
        elif ct == "SaveVideo":
            save_video = nid
        elif ct == "WanImageToVideo":
            cond_node = nid

    missing = [
        n for n, v in [
            ("load_image", load_image), ("pos_text", pos_text),
            ("neg_text", neg_text), ("cond_node", cond_node),
            ("create_video", create_video), ("save_video", save_video),
        ] if v is None
    ]
    if missing or not sampler_nodes_list:
        raise RuntimeError(
            f"workflow JSON missing expected nodes: {missing or 'no KSamplerAdvanced'}. "
            "CLIPTextEncode _meta.title must contain 'positive' / 'negative'."
        )

    wf[load_image]["inputs"]["image"] = keyframe_image
    positive, negative = _resolve_prompts(motion, positive_prompt, negative_prompt)
    wf[pos_text]["inputs"]["text"] = positive
    wf[neg_text]["inputs"]["text"] = negative
    for nid in sampler_nodes_list:
        wf[nid]["inputs"]["noise_seed"] = SEED
    wf[cond_node]["inputs"]["length"] = wan_frames
    video = wf[create_video]["inputs"]
    video["fps"] = FPS
    if wan_frames != frames:
        # Keep the reference frame and trim only the tail, before MP4 encoding.
        trim_id = str(max(map(int, wf)) + 1)
        wf[trim_id] = {
            "class_type": "ImageFromBatch",
            "inputs": {"image": video["images"], "batch_index": 0, "length": frames},
            "_meta": {"title": "Keep requested frames"},
        }
        video["images"] = [trim_id, 0]
    wf[save_video]["inputs"]["filename_prefix"] = (
        f"character_pipeline/base_animations/{animation_name}/{animation_name}"
    )
    return wf


def run(*, comfyui_root: Path = client.DEFAULT_ROOT, comfy_url: str = client.DEFAULT_URL,
        animation_name: str | None = None, source_image: Path | None = None,
        frames: int = NUM_FRAMES, tiled_decode: bool = False, motion: str | None = None,
        positive_prompt: str | None = None, negative_prompt: str | None = None) -> Path:
    """Submit W2 and return the MP4 reported by this job's SaveVideo node."""
    root = Path(comfyui_root).expanduser().resolve()
    base = motion if motion is not None else ANIMATION_NAME_BASE
    name = client.resolve_animation(root, animation_name, base, source_image is not None)
    if source_image is None:
        poses = root / "output" / client.ANIMATIONS / name / "poses"
        source_image = max(poses.glob(f"posed_{name}*.png"), key=lambda p: p.stat().st_mtime_ns, default=None)
        if source_image is None:
            raise FileNotFoundError(f"No W1 keyframe in {poses}. Use --source-image or run W1 first.")
    staged = client.stage_input(Path(source_image).expanduser(), root / "input")
    workflow = build_workflow(name, staged, frames, tiled_decode, motion=motion,
                              positive_prompt=positive_prompt, negative_prompt=negative_prompt)
    print(f"[W2] {name} | keyframe={source_image} | frames={frames} | tiled decode={tiled_decode}", flush=True)
    history = client.submit_and_wait(workflow, comfy_url, timeout_s=1800)
    result = client.saved_file(history, workflow, "SaveVideo", root / "output", ".mp4")
    print(f"  saved -> {result}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    client.add_run_arguments(parser, NUM_FRAMES)
    parser.add_argument("--source-image", type=Path, help="Image to use in place of a W1 output")
    parser.add_argument("--motion", choices=MOTIONS, help="Motion preset and default animation name")
    parser.add_argument("--positive-prompt", help="Custom motion description in place of --motion")
    parser.add_argument("--negative-prompt", help="Override the default exclusions for --positive-prompt")
    parser.add_argument("--tiled-decode", action="store_true", help="Use spatial and temporal VAE tiles")
    args = parser.parse_args()
    try:
        wan_frame_count(args.frames)
        _resolve_prompts(args.motion, args.positive_prompt, args.negative_prompt)
    except ValueError as error:
        parser.error(str(error))
    run(**vars(args))


if __name__ == "__main__":
    main()
