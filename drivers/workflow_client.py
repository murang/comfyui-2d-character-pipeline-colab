"""Local ComfyUI file staging and API calls shared by the W2/W3 drivers."""
import argparse
import hashlib
import json
import os
import re
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path


DEFAULT_ROOT = Path("F:/ComfyUI")
DEFAULT_URL = "http://127.0.0.1:8000"
ANIMATIONS = Path("character_pipeline/base_animations")


def add_run_arguments(parser: argparse.ArgumentParser, frames: int) -> None:
    parser.add_argument("--comfyui-root", type=Path, default=DEFAULT_ROOT,
                        help="ComfyUI installation with input/ and output/ directories")
    parser.add_argument("--comfy-url", default=DEFAULT_URL, help="URL of the running ComfyUI server")
    parser.add_argument("--animation-name", help="Exact animation output directory name")
    parser.add_argument("--frames", type=int, default=frames)


def resolve_animation(root: Path, name: str | None, base: str, explicit_input: bool) -> str:
    chosen = base if name is None else name
    if not re.fullmatch(r"[\w-][\w. -]*", chosen) or chosen.endswith((".", " ")):
        raise ValueError(f"Invalid animation directory name: {chosen!r}")
    if name is not None or explicit_input:
        return chosen

    # Without an explicit input/name, follow W1's versioned output directories.
    folder = root / "output" / ANIMATIONS
    pattern = re.compile(rf"{re.escape(base)}(?:_(\d+))?")
    candidates = []
    for path in folder.glob(f"{base}*"):
        match = pattern.fullmatch(path.name)
        if match and path.is_dir():
            candidates.append((int(match.group(1) or 1), path.name))
    if not candidates:
        raise FileNotFoundError(f"No animation matching {base!r} under {folder}. Supply an input file or run the previous stage.")
    return max(candidates)[1]


def stage_input(source: Path, input_dir: Path) -> str:
    """Publish a complete, immutable input name before submitting the graph."""
    digest = hashlib.sha256()
    descriptor, filename = tempfile.mkstemp(dir=input_dir)
    temp_path = Path(filename)
    try:
        with os.fdopen(descriptor, "wb") as tmp, source.open("rb") as src:
            while chunk := src.read(1024 * 1024):
                digest.update(chunk)
                tmp.write(chunk)
        target = input_dir / f"pipeline_{digest.hexdigest()}{source.suffix.lower()}"
        if not target.exists():
            os.replace(temp_path, target)
        return target.name
    finally:
        temp_path.unlink(missing_ok=True)


def submit_and_wait(workflow: dict, url: str, timeout_s: int) -> dict:
    url = url.rstrip("/")
    request = urllib.request.Request(
        f"{url}/prompt",
        data=json.dumps({"prompt": workflow}).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            prompt_id = json.load(response)["prompt_id"]
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"ComfyUI rejected the workflow: {error.read().decode(errors='replace')}") from error

    print(f"  enqueued: {prompt_id}", flush=True)
    deadline = time.monotonic() + timeout_s
    next_log = time.monotonic() + 20
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/history/{prompt_id}", timeout=30) as response:
                entry = json.load(response).get(prompt_id)
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            entry = None
        if entry is not None:
            status = entry.get("status", {})
            if status.get("status_str") == "error":
                raise RuntimeError(f"Job {prompt_id} failed: {status.get('messages')}")
            return entry
        if time.monotonic() >= next_log:
            print(f"  ...waiting for {prompt_id}", flush=True)
            next_log = time.monotonic() + 20
        time.sleep(2)
    raise TimeoutError(f"Job {prompt_id} did not finish within {timeout_s}s")


def saved_file(history: dict, workflow: dict, save_class: str, output_dir: Path, suffix: str) -> Path:
    """Read only the save node's result. SaveVideo may store its MP4 under images."""
    save_id = next(key for key, node in workflow.items() if node["class_type"] == save_class)
    outputs = history.get("outputs", {}).get(save_id, {})
    root = output_dir.resolve()
    for key in ("images", "videos", "gifs"):
        for item in outputs.get(key, []):
            if item.get("type", "output") != "output" or not item.get("filename"):
                continue
            path = (root / item.get("subfolder", "") / item["filename"]).resolve()
            if path.suffix.lower() == suffix and path.is_relative_to(root) and path.is_file():
                return path
    raise RuntimeError(f"{save_class} did not report an existing {suffix} in {root}: {outputs}")
