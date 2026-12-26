"""
Download pipeline models from HuggingFace into the correct ComfyUI folders.

Usage:
    python drivers/download_models.py --comfyui-root /path/to/ComfyUI --w2
    python drivers/download_models.py --comfyui-root /content/ComfyUI --w2 --w3 --cache-root /content/drive/MyDrive/pipeline/models
    python drivers/download_models.py --comfyui-root /path/to/ComfyUI --all
    python drivers/download_models.py --comfyui-root /path/to/ComfyUI --all --token hf_xxx

You can also set the token via environment variable instead of --token:
    export HF_TOKEN="hf_xxxxxxxxxxxx"          (bash)
    $env:HF_TOKEN = "hf_xxxxxxxxxxxx"          (PowerShell)

Get a token at: https://huggingface.co/settings/tokens (Read access is enough)

Use --w3 to stage BiRefNet_toonout and its three runtime files before exporting.
SAM3 for W4/W5 is downloaded by its ComfyUI node when needed.
"""

import argparse
import hashlib
import os
import shutil
import sys
import time
from pathlib import Path
from typing import NamedTuple


class Model(NamedTuple):
    workflow: str
    repo: str
    source: str
    folder: str
    size_label: str
    name: str | None
    byte_count: int | None = None
    sha256: str | None = None
    revision: str | None = None

    def destination(self, models_dir: Path) -> Path:
        return models_dir / self.folder / (self.name or Path(self.source).name)


# This release includes the code and config loaded with the ToonOut weights.
BIREFNET_REV = "4d000788a9698c7f8d67c8c6ce2b40c768f5b909"

# Large-file sizes and SHA-256 digests come from the publishers' Git LFS pointers.
MODEL_LIST = [
    # ── W2: Video Generation ──────────────────────────────────────────────────
    Model("W2", "jayn7/WAN2.2-I2V_A14B-DISTILL-LIGHTX2V-4STEP-GGUF",
           "high_noise/wan2.2_i2v_A14b_high_noise_lightx2v_4step-Q5_K_M.gguf",
           "unet", "~10 GB",
           "wan2.2_i2v_high_noise_lightx2v_Q5_K_M.gguf", 10801896064,
           "e786081d38af57c0c98959d2950ce5b6b01af6b367f246de57ac879cf0dee57a"),
    Model("W2", "jayn7/WAN2.2-I2V_A14B-DISTILL-LIGHTX2V-4STEP-GGUF",
           "low_noise/wan2.2_i2v_A14b_low_noise_lightx2v_4step-Q5_K_M.gguf",
           "unet", "~10 GB",
           "wan2.2_i2v_low_noise_lightx2v_Q5_K_M.gguf", 10801896064,
           "f79a0945c95695106b4fd0f3b0e14968e7eecd7892eb299c414de315f70c3efd"),
    Model("W2", "city96/umt5-xxl-encoder-gguf",
           "umt5-xxl-encoder-Q5_K_M.gguf",
           "clip", "~4 GB",
           None, 4145878880,
           "eaea358bb438c5d211721a4feecc162000e3636e9cb96f51e216f1f44ebd12ce"),
    Model("W2", "Comfy-Org/Wan-2.1",
           "split_files/vae/wan_2.1_vae.safetensors",
           "vae", "~250 MB",
           "wan_2.1_vae.safetensors", 253815318,
           "2fc39d31359a4b0a64f55876d8ff7fa8d780956ae2cb13463b0223e15148976b"),

    # ComfyUI-RMBG loads this complete set from models/RMBG/BiRefNet/.
    Model("W3", "1038lab/BiRefNet", "BiRefNet_toonout.safetensors", "RMBG/BiRefNet",
          "885 MB", None, 884878824,
          "5ff451d2e1d15dd22a66efea05640f79e470467f89f8bdc239a81a6757f66093", BIREFNET_REV),
    Model("W3", "1038lab/BiRefNet", "birefnet.py", "RMBG/BiRefNet",
          "92 KB", None, 92068,
          "a9566611aa07a6fbb68ddb6ac8e19e62c879a428fbfc2f44efa53d233f2e302f", BIREFNET_REV),
    Model("W3", "1038lab/BiRefNet", "BiRefNet_config.py", "RMBG/BiRefNet",
          "298 B", None, 298,
          "e7b8c2a74f6cea6a59553d517f71d47f2c1d90e670a13416af17c25fe2f3dc52", BIREFNET_REV),
    Model("W3", "1038lab/BiRefNet", "config.json", "RMBG/BiRefNet",
          "402 B", None, 402,
          "966a1f0165b072d2d1309756e71907750e535ba5c3790d8cd0e69713ff3a56cd", BIREFNET_REV),

    # ── W4: Cosmetic Inpaint (shares UMT5 + VAE with W2) ─────────────────────
    Model("W4", "QuantStack/Wan2.1_14B_VACE-GGUF",
           "Wan2.1_14B_VACE-Q5_K_M.gguf",
           "unet", "~10 GB",
           None),
    Model("W4", "Kijai/WanVideo_comfy",
           "Wan21_CausVid_14B_T2V_lora_rank32_v2.safetensors",
           "loras", "~600 MB",
           None),

    # ── W1: Pose Edit ─────────────────────────────────────────────────────────
    Model("W1", "QuantStack/Qwen-Image-Edit-2509-GGUF",
           "Qwen-Image-Edit-2509-Q5_K_M.gguf",
           "unet", "~10 GB",
           None),
    Model("W1", "unsloth/Qwen2.5-VL-7B-Instruct-GGUF",
           "Qwen2.5-VL-7B-Instruct-Q5_K_M.gguf",
           "clip", "~5 GB",
           None),
    # mmproj (vision encoder) — must live beside the main CLIP GGUF with "mmproj" in name.
    # ComfyUI-GGUF auto-discovers it by matching the model name stem in the filename.
    Model("W1", "unsloth/Qwen2.5-VL-7B-Instruct-GGUF",
           "mmproj-F16.gguf",
           "clip", "~1.3 GB",
           "Qwen2.5-VL-7B-Instruct-mmproj-F16.gguf"),
    Model("W1", "Comfy-Org/Qwen-Image_ComfyUI",
           "split_files/vae/qwen_image_vae.safetensors",
           "vae", "~250 MB",
           "qwen_image_vae.safetensors"),
    Model("W1", "lightx2v/Qwen-Image-Lightning",
           "Qwen-Image-Edit-2509/Qwen-Image-Edit-2509-Lightning-4steps-V1.0-bf16.safetensors",
           "loras", "~600 MB",
           "Qwen-Image-Edit-2509-Lightning-4steps-V1.0-bf16.safetensors"),
    Model("W1", "InstantX/Qwen-Image-ControlNet-Union",
           "diffusion_pytorch_model.safetensors",
           "controlnet", "~2.5 GB",
           "Qwen-Image-InstantX-ControlNet-Union.safetensors"),
]


def matches_size(path: Path, model: Model) -> bool:
    if not path.is_file():
        return False
    if model.byte_count is None:
        return path.stat().st_size > 0
    return path.stat().st_size == model.byte_count


def valid_model(path: Path, model: Model) -> bool:
    if not matches_size(path, model):
        return False
    if model.sha256 is None:
        return True
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest() == model.sha256


def transfer_dir(target: Path) -> Path:
    return target.parent / ".cache" / "pipeline-downloads"


def require_space(directory: Path, needed: int) -> None:
    free = shutil.disk_usage(directory).free
    if needed > free:
        raise OSError(
            f"{directory}: need {needed / 1024**3:.1f} GiB, "
            f"only {free / 1024**3:.1f} GiB available."
        )


def remaining_download_bytes(model: Model, staging: Path) -> int:
    if model.byte_count is None:
        return 0
    # Hugging Face identifies interrupted local_dir transfers by their LFS digest.
    metadata = staging / ".cache" / "huggingface" / "download" / Path(model.source).parent
    partials = metadata.glob(f"*.{model.sha256}.incomplete")
    progress = max((p.stat().st_size for p in partials), default=0)
    return max(0, model.byte_count - progress)


class CopyIntegrityError(RuntimeError):
    """A candidate source did not produce the expected bytes in the destination."""


def _transfer_error(error: Exception) -> tuple[str, bool]:
    """Inspect wrapped Hub failures without printing request headers or signed URLs."""
    cause = error
    retryable = False
    kinds = []
    while cause is not None and len(kinds) < 6:
        status = getattr(getattr(cause, "response", None), "status_code", None)
        if isinstance(status, int):
            return f"HTTP {status}", status in (408, 429) or 500 <= status < 600
        kind = type(cause).__name__
        kinds.append(kind)
        if isinstance(cause, (TimeoutError, ConnectionError)) or kind in (
            "Timeout", "ReadTimeout", "ConnectTimeout", "ConnectionError", "ChunkedEncodingError",
        ):
            retryable = True
        cause = cause.__cause__ or cause.__context__
    return " / ".join(kinds), retryable


def _download_verified(model: Model, staging: Path, token: str | None) -> Path:
    from huggingface_hub import hf_hub_download

    label = f"{model.repo}/{model.source}"
    force = (staging / model.source).is_file()
    # Resume ordinary interruptions. A preallocated partial can have the right
    # length even if some chunks are missing, so verify before publishing it.
    for attempt in range(3):
        print(f"  [download] {label} ({model.size_label})", flush=True)
        try:
            staged = Path(hf_hub_download(
                repo_id=model.repo, filename=model.source, local_dir=staging,
                token=token, force_download=force, revision=model.revision,
            ))
        except Exception as error:
            detail, retryable = _transfer_error(error)
            if not retryable or attempt == 2:
                raise RuntimeError(f"Download failed for {label} ({detail}).") from None
            delay = 2 ** (attempt + 1)
            print(f"  [retry] {label} ({detail}), retrying in {delay}s", flush=True)
            time.sleep(delay)
            continue
        if valid_model(staged, model):
            return staged
        if force or attempt == 2:
            break
        print(f"  [retry] Integrity check failed for {label}, downloading a fresh copy.", flush=True)
        force = True
    raise RuntimeError(f"Integrity check failed for {label}.")


def download_one(model: Model, models_dir: Path, token: str | None,
                 *, copy_source: Path | None = None) -> Path:
    from huggingface_hub.utils import WeakFileLock

    target = model.destination(models_dir)
    staging = transfer_dir(target)
    staging.mkdir(parents=True, exist_ok=True)
    with WeakFileLock(staging / (target.name + ".lock")):
        if valid_model(target, model):
            print(f"  [skip] {target.name}")
            return target

        # Release space held by a local copy interrupted when a kernel stopped.
        pending = staging / (target.name + ".copying")
        pending.unlink(missing_ok=True)
        if copy_source is not None:
            require_space(staging, copy_source.stat().st_size)
            try:
                shutil.copyfile(copy_source, pending)
                if not valid_model(pending, model):
                    raise CopyIntegrityError(f"Integrity check failed copying {copy_source} to {target}.")
                pending.replace(target)
            finally:
                pending.unlink(missing_ok=True)
            print(f"  [copied] {target}")
            return target

        staged = staging / model.source
        if not valid_model(staged, model):
            require_space(staging, remaining_download_bytes(model, staging))
            staged = _download_verified(model, staging, token)
        staged.replace(target)
        print(f"  [ready] {target}")
        return target


TOKEN_FILE = Path(__file__).parent / ".tkn"


def load_token(cli_token: str | None) -> str | None:
    if cli_token:
        return cli_token
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    if TOKEN_FILE.exists():
        t = TOKEN_FILE.read_text().strip()
        if t:
            return t
    return None


def prepare_w2_models(comfyui_root: Path, cache_root: Path | None = None) -> list[Path]:
    """Verify W2 weights and optionally stage them from a persistent model cache."""
    return run(Path(comfyui_root), {"W2"}, None, cache_root=cache_root)


def restore_or_download(model: Model, models_dir: Path, cache_dir: Path, token: str | None) -> None:
    local = model.destination(models_dir)
    cached = model.destination(cache_dir)
    if valid_model(local, model):
        # Also fill the cache when it is enabled after a local-only run.
        download_one(model, cache_dir, token, copy_source=local)
        return
    if matches_size(cached, model):
        # On a new runtime read Drive once. Verify the local temporary file
        # before publishing it, including Python files that the node imports.
        try:
            download_one(model, models_dir, token, copy_source=cached)
            return
        except CopyIntegrityError:
            print(f"  [retry] Rechecking cached {cached.name}")
    download_one(model, cache_dir, token)
    download_one(model, models_dir, token, copy_source=cached)


def run(comfyui_root: Path, workflows: set[str], token: str | None,
        *, cache_root: Path | None = None) -> list[Path]:
    models_dir = (comfyui_root / "models").resolve()
    if not models_dir.is_dir():
        raise ValueError(f"Missing models directory: {models_dir}. Check the ComfyUI root.")

    token = load_token(token)
    cache_dir = Path(cache_root).resolve() if cache_root is not None else models_dir
    targets = [model for model in MODEL_LIST if model.workflow in workflows]
    # Check the runtime disk before spending time downloading the first model.
    required = 0
    for model in targets:
        target = model.destination(models_dir)
        if model.byte_count is None or (target.is_file() and target.stat().st_size == model.byte_count):
            continue
        staging = transfer_dir(target)
        if cache_dir == models_dir:
            staged = staging / model.source
            if not staged.is_file() or staged.stat().st_size != model.byte_count:
                required += remaining_download_bytes(model, staging)
        else:
            pending = staging / (target.name + ".copying")
            reusable = pending.stat().st_size if pending.is_file() else 0
            required += max(0, model.byte_count - reusable)
    require_space(models_dir, required)

    print(f"Preparing {len(targets)} model files for {', '.join(sorted(workflows))}")
    paths = []
    for model in targets:
        target = model.destination(models_dir)
        if cache_dir == models_dir:
            download_one(model, models_dir, token)
        else:
            restore_or_download(model, models_dir, cache_dir, token)
        paths.append(target)
    print(f"Models ready in {models_dir}")
    return paths


def interactive_menu():
    print("=== Pipeline Model Downloader ===\n")
    print("  1  W2 — Video Generation    (~25 GB, needed for every animation)")
    print("  2  W4 — Cosmetic Inpaint    (~11 GB extra, shares W2 encoder/VAE)")
    print("  3  W1 — Pose Edit           (~19 GB, only if you want OpenPose input)")
    print("  4  All models for W1, W2, W3 and W4")
    print("  5  W3 — Sprite Sheet (BiRefNet_toonout, ~885 MB)")
    print()
    choice = input("Select [1/2/3/4/5]: ").strip()
    mapping = {
        "1": {"W2"},
        "2": {"W2", "W4"},
        "3": {"W1"},
        "4": {"W1", "W2", "W3", "W4"},
        "5": {"W3"},
    }
    if choice not in mapping:
        print("Invalid choice.")
        sys.exit(1)
    return mapping[choice]


def main():
    # Hub reads these once, at import time. Keep the settings local to this CLI.
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    os.environ.setdefault("HF_HUB_VERBOSITY", "error")
    parser = argparse.ArgumentParser(description="Download pipeline models into ComfyUI")
    parser.add_argument("--comfyui-root", required=True,
                        help="Path to your ComfyUI installation (the folder containing models/)")
    parser.add_argument("--w1",    action="store_true", help="Download W1 models (pose edit)")
    parser.add_argument("--w2",    action="store_true", help="Download W2 models (video gen)")
    parser.add_argument("--w3",    action="store_true", help="Download W3 files (BiRefNet_toonout)")
    parser.add_argument("--w4",    action="store_true", help="Download W4 models (cosmetic inpaint)")
    parser.add_argument("--all",   action="store_true", help="Download all models")
    parser.add_argument("--token", default=None,
                        help="HuggingFace access token (or set HF_TOKEN env var)")
    parser.add_argument("--cache-root", type=Path, help="Persistent model cache, e.g. a Google Drive folder")
    args = parser.parse_args()

    comfyui_root = Path(args.comfyui_root).expanduser().resolve()

    if args.all:
        workflows = {"W1", "W2", "W3", "W4"}
    elif args.w1 or args.w2 or args.w3 or args.w4:
        workflows = set()
        if args.w1: workflows.add("W1")
        if args.w2: workflows.add("W2")
        if args.w3: workflows.add("W3")
        if args.w4: workflows.add("W4")
    else:
        workflows = interactive_menu()

    try:
        run(comfyui_root, workflows, args.token, cache_root=args.cache_root)
    except ImportError:
        sys.exit("[error] Missing downloader dependencies. Install huggingface_hub in this environment.")
    except (OSError, RuntimeError, ValueError) as error:
        sys.exit(f"[error] {error}")


if __name__ == "__main__":
    main()
