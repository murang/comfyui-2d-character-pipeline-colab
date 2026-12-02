"""Export a W2 video as a horizontal transparent sprite sheet.

With no arguments, read the latest W2 animation and use the original
greyscale export. Use --source-video to select an exact MP4.
"""
import argparse
import json
from pathlib import Path

if __package__:
    from . import workflow_client as client
else:
    import workflow_client as client

WORKFLOW_PATH = Path(__file__).parent.parent / "workflows" / "w3-spritesheet" / "workflow_api.json"
ANIMATION_NAME_BASE = "idle_breathing"
NUM_FRAMES = 33
CELL_SIZE = 128
RMBG_MODEL = "BiRefNet_toonout"


def build_workflow(animation_name: str, input_video_name: str, frames: int = NUM_FRAMES,
                   color: bool = False) -> dict:
    """Append slices and a horizontal stitch chain to the BiRefNet graph."""
    if frames < 1:
        raise ValueError(f"Frame count must be positive, got {frames}")
    wf = json.loads(WORKFLOW_PATH.read_text(encoding="utf-8"))
    wf["1"]["inputs"]["file"] = input_video_name
    wf["3"]["inputs"]["length"] = frames
    wf["10"]["inputs"]["model"] = RMBG_MODEL
    for resize_nid in ("20", "22"):
        wf[resize_nid]["inputs"]["width"] = CELL_SIZE
        wf[resize_nid]["inputs"]["height"] = CELL_SIZE

    rgba_batch_nid = "25"
    if color:
        wf[rgba_batch_nid]["inputs"]["image"] = ["20", 0]

    first_stitch_id = max(200, 100 + frames)
    save_id = str(max(300, first_stitch_id + frames - 1))

    for i in range(frames):
        wf[str(100 + i)] = {
            "class_type": "ImageFromBatch",
            "inputs": {
                "image": [rgba_batch_nid, 0],
                "batch_index": i,
                "length": 1,
            },
            "_meta": {"title": f"Slice frame {i}"},
        }

    prev_nid = str(100)
    for i in range(1, frames):
        stitch_nid = str(first_stitch_id + i - 1)
        wf[stitch_nid] = {
            "class_type": "ImageStitch",
            "inputs": {
                "image1": [prev_nid, 0],
                "image2": [str(100 + i), 0],
                "direction": "right",
                "match_image_size": False,
                "spacing_width": 0,
                "spacing_color": "white",
            },
            "_meta": {"title": f"Stitch frame {i}"},
        }
        prev_nid = stitch_nid

    wf[save_id] = {
        "class_type": "SaveImage",
        "inputs": {
            "images": [prev_nid, 0],
            "filename_prefix": (
                f"character_pipeline/base_animations/{animation_name}/"
                f"{animation_name}_spritesheet"
            ),
        },
        "_meta": {"title": "Save sprite sheet"},
    }
    return wf


def run(*, comfyui_root: Path = client.DEFAULT_ROOT, comfy_url: str = client.DEFAULT_URL,
        animation_name: str | None = None, source_video: Path | None = None,
        frames: int = NUM_FRAMES, color: bool = False) -> Path:
    """Submit W3 and return the PNG reported by this job's SaveImage node."""
    root = Path(comfyui_root).expanduser().resolve()
    name = client.resolve_animation(root, animation_name, ANIMATION_NAME_BASE, source_video is not None)
    if source_video is None:
        folder = root / "output" / client.ANIMATIONS / name
        source_video = max(folder.glob(f"{name}*.mp4"), key=lambda p: p.stat().st_mtime_ns, default=None)
        if source_video is None:
            raise FileNotFoundError(f"No W2 video in {folder}. Use --source-video or run W2 first.")
    staged = client.stage_input(Path(source_video).expanduser(), root / "input")
    workflow = build_workflow(name, staged, frames, color)
    print(f"[W3] {name} | video={source_video} | frames={frames} | cell={CELL_SIZE}px", flush=True)
    # The first export also downloads BiRefNet on the runtime.
    history = client.submit_and_wait(workflow, comfy_url, timeout_s=1800)
    result = client.saved_file(history, workflow, "SaveImage", root / "output", ".png")
    print(f"  saved -> {result}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    client.add_run_arguments(parser, NUM_FRAMES)
    parser.add_argument("--source-video", type=Path, help="MP4 to use in place of the latest W2 output")
    parser.add_argument("--color", action="store_true", help="Keep source colors in the RGBA sprite sheet")
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
