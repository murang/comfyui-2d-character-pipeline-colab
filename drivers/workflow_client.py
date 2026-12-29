"""Local ComfyUI file staging and API calls shared by the W2/W3 drivers."""
import argparse
import hashlib
import http.client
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


def _diagnostic(text: str, workflow: dict) -> str:
    # ComfyUI errors can echo prompt text or signed download URLs. Never dump
    # current_inputs, tracebacks or the entire response into a shared notebook.
    for node in workflow.values():
        prompt = node.get("inputs", {}).get("text")
        if isinstance(prompt, str) and prompt and prompt in text:
            text = re.sub(r"(?<!\w)" + re.escape(prompt) + r"(?!\w)", "[prompt]", text)
    text = re.sub(r"(?i)(?:https?://|data:|hf_|bearer\s+|(?:token|api[_-]?key|signature)['\"]?\s*[:=]\s*)\S+",
                  "[redacted]", text)
    return " ".join(text.split()).rstrip(":")[:800]


def _rejection(error: urllib.error.HTTPError, workflow: dict) -> str:
    message = f"ComfyUI rejected /prompt (HTTP {error.code})"
    try:
        payload = json.loads(error.read(65536))
    except (ValueError, OSError, http.client.HTTPException):
        return message
    if not isinstance(payload, dict):
        return message
    # Most validation failures have only a generic top-level message. Use
    # the first failing node's concrete reason, without the supplied values.
    for node_id, node in (payload.get("node_errors") or {}).items():
        if node.get("errors"):
            node_type = node.get("class_type") or workflow.get(node_id, {}).get("class_type", "?")
            message += f" at node {node_id} ({node_type})"
            reason = node["errors"][0]
            break
    else:
        reason = payload.get("error", {})
    if isinstance(reason, dict):
        reason = " ".join(str(reason.get(k) or "") for k in ("type", "message", "details"))
    detail = _diagnostic(str(reason), workflow)
    return f"{message}: {detail}" if detail else message


def _check_status(entry: dict, prompt_id: str, workflow: dict) -> None:
    status = entry.get("status") or {}
    for item in reversed(status.get("messages") or []):
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            continue
        event, data = item
        if event not in ("execution_error", "execution_interrupted") or not isinstance(data, dict):
            continue
        node_id = str(data.get("node_id", "?"))
        node_type = data.get("node_type") or workflow.get(node_id, {}).get("class_type", "?")
        cause = data.get("exception_type") or event
        detail = _diagnostic(f"{cause}: {data.get('exception_message') or ''}", workflow)
        raise RuntimeError(f"Job {prompt_id} failed at node {node_id} ({node_type}): {detail}")
    if status.get("status_str") == "error" or status.get("completed") is False:
        raise RuntimeError(f"Job {prompt_id} did not complete (no node error reported)")


def _submit(workflow: dict, url: str, body: bytes) -> str:
    request = urllib.request.Request(f"{url}/prompt", data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            result = json.load(response)
            prompt_id = result.get("prompt_id") if isinstance(result, dict) else None
            if not isinstance(prompt_id, str) or not prompt_id:
                raise ValueError("missing prompt_id")
            return prompt_id
    except urllib.error.HTTPError as error:
        raise RuntimeError(_rejection(error, workflow)) from None
    except (OSError, http.client.HTTPException, ValueError) as error:
        # The request may already be queued even when its response is lost.
        reason = _diagnostic(f"{type(error).__name__}: {error}", workflow)
        raise RuntimeError(f"ComfyUI /prompt submission unconfirmed ({reason}). "
                           "Check the queue before retrying.") from None


# Keep only the id and a digest, never the prompts or images. Colab preserves
# this module across cell interrupts, even when the polling loop is cancelled.
_unfinished: dict[tuple[str, bytes], str] = {}


def _still_known(url: str, prompt_id: str) -> bool:
    # Check the queue first. A job finishing between reads will then appear in
    # history. Only a confirmed absence from both permits a new submission.
    try:
        with urllib.request.urlopen(f"{url}/queue", timeout=10) as response:
            queue = json.load(response)
        for name in ("queue_running", "queue_pending"):
            if any(item[1] == prompt_id for item in queue[name]):
                return True
        with urllib.request.urlopen(f"{url}/history/{prompt_id}", timeout=10) as response:
            history = json.load(response)
        if not isinstance(history, dict):
            raise ValueError("invalid history")
        return prompt_id in history
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, IndexError) as error:
        raise RuntimeError(f"Job {prompt_id}: /queue or /history unavailable ({type(error).__name__}). "
                           "No duplicate job submitted.") from None


def submit_and_wait(workflow: dict, url: str, timeout_s: int) -> dict:
    url = url.rstrip("/")
    body = json.dumps({"prompt": workflow}).encode()
    key = (url, hashlib.sha256(body).digest())
    prompt_id = _unfinished.get(key)
    if prompt_id and _still_known(url, prompt_id):
        print(f"  resuming: {prompt_id}", flush=True)
    else:
        prompt_id = _submit(workflow, url, body)
        _unfinished[key] = prompt_id
        print(f"  enqueued: {prompt_id}", flush=True)
    deadline = time.monotonic() + timeout_s
    next_log = time.monotonic() + 20
    failures = 0
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/history/{prompt_id}", timeout=10) as response:
                history = json.load(response)
                if not isinstance(history, dict) or not isinstance(history.get(prompt_id, {}), dict):
                    raise ValueError("invalid history response")
                entry = history.get(prompt_id)
            # A valid empty history means the job is still queued or running.
            failures = 0
        except (OSError, http.client.HTTPException, ValueError) as error:
            failures += 1
            if failures >= 3:
                reason = _diagnostic(f"{type(error).__name__}: {error}", workflow)
                raise RuntimeError(f"Job {prompt_id}: ComfyUI /history failed {failures} times ({reason}). "
                                   "Check the queue before retrying.") from None
            entry = None
        if entry is not None:
            # A recorded failure is terminal too. An explicit retry should
            # submit it afresh instead of replaying the same error forever.
            _unfinished.pop(key, None)
            _check_status(entry, prompt_id, workflow)
            return entry
        if time.monotonic() >= next_log:
            print(f"  ...waiting for {prompt_id}", flush=True)
            next_log = time.monotonic() + 20
        time.sleep(2)
    raise TimeoutError(f"Job {prompt_id} did not finish within {timeout_s}s. Check the queue before retrying.")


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
    raise RuntimeError(f"Node {save_id} ({save_class}) did not report an existing {suffix} in {root}")
