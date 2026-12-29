"""Install the W2/W3 runtime and manage its loopback ComfyUI process in Colab."""

import atexit
import json
import re
import socket
import subprocess
import tempfile
import time
import venv
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path
from urllib.request import Request, urlopen


PROJECT = Path(__file__).resolve().parents[1]
COMFY_REV = "dc3f8f314a987d23115ed278693e76cf6e72a5a0"
GGUF_REV = "6ea2651e7df66d7585f6ffee804b20e92fb38b8a"
RMBG_REV = "d7402513f23f58db7d56754b02a4f51a148b4941"
# SentencePiece 0.2.3 ships generated code requiring protobuf 7.36.1, while
# Colab can supply protobuf 6.x via the venv's inherited system site packages.
TOKENIZER_PACKAGES = ("sentencepiece==0.2.1", "protobuf==6.33.6")


def _checkout(destination: Path, repository: str, revision: str) -> None:
    if (destination / ".git").is_dir():
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=destination, text=True
        ).strip()
        if head != revision:
            raise RuntimeError(
                f"{destination} is at {head}. Choose a fresh runtime directory for {revision}."
            )
        return
    if destination.exists() and any(destination.iterdir()):
        raise RuntimeError(f"{destination} is occupied. Choose a fresh runtime directory.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        checkout = Path(staging) / "checkout"
        subprocess.run(["git", "init", "-q", checkout], check=True)
        url = f"https://github.com/{repository}.git"
        subprocess.run(["git", "fetch", "-q", "--depth=1", url, revision], cwd=checkout, check=True)
        subprocess.run(["git", "checkout", "-q", "--detach", "FETCH_HEAD"], cwd=checkout, check=True)
        checkout.replace(destination)


def _link_node(source: Path, destination: Path) -> None:
    if destination.resolve() == source.resolve():
        return
    # A new Git revision gets its own checkout. Reuse the previous link while
    # both checkouts provide the same single-file VRAM helper implementation.
    if destination.is_symlink() and source.name == "comfyui_vram_helpers":
        installed = destination / "__init__.py"
        if installed.is_file() and installed.read_bytes() == (source / "__init__.py").read_bytes():
            return
    if destination.is_symlink() or destination.exists():
        raise RuntimeError(f"Custom node path already in use: {destination}")
    destination.symlink_to(source, target_is_directory=source.is_dir())


def _check_gguf_tokenizer() -> None:
    """Exercise the generated module CLIPLoaderGGUF imports lazily for UMT5."""
    from sentencepiece import sentencepiece_model_pb2 as model

    sample = model.ModelProto()
    sample.pieces.add(piece="test", score=0.0)
    if model.ModelProto.FromString(sample.SerializeToString()) != sample:
        raise RuntimeError("SentencePiece ModelProto round trip failed.")


def _check_inference_packages() -> None:
    """Run in the server interpreter before downloading the WAN weights."""
    _check_gguf_tokenizer()

    import av
    import cv2
    import gguf
    import torch
    from kornia.filters import laplacian
    from timm.models.layers import DropPath
    from timm.models.registry import register_model
    from torchvision.ops import deform_conv2d
    from transformers import PreTrainedModel, PretrainedConfig

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the ComfyUI environment.")
    # BiRefNet actually calls this half-precision torchvision CUDA kernel.
    # Importing torchvision alone misses incompatible binary builds.
    image = torch.ones((1, 1, 2, 2), device="cuda", dtype=torch.float16)
    offsets = image.new_zeros((1, 2, 2, 2))
    kernel = image.new_ones((1, 1, 1, 1))
    deform_conv2d(image, offsets, kernel)
    torch.cuda.synchronize()
    print(f"ComfyUI dependencies ready on {torch.cuda.get_device_name()}.")


def install_pipeline(comfy_root: Path) -> Path:
    """Install into a Colab runtime directory and return its Python interpreter."""
    root = Path(comfy_root).resolve()
    _checkout(root, "Comfy-Org/ComfyUI", COMFY_REV)
    nodes = root / "custom_nodes"
    gguf = nodes / "ComfyUI-GGUF"
    _checkout(gguf, "city96/ComfyUI-GGUF", GGUF_REV)
    support = root / ".colab-runtime"
    rmbg = support / "ComfyUI-RMBG"
    _checkout(rmbg, "1038lab/ComfyUI-RMBG", RMBG_REV)
    # BiRefNet is a standalone custom node in this revision. Other RMBG
    # nodes pull in unrelated CUDA extensions and segmentation toolchains.
    _link_node(rmbg / "py" / "AILab_BiRefNet.py", nodes / "AILab_BiRefNet.py")
    _link_node(PROJECT / "custom_nodes" / "comfyui_vram_helpers", nodes / "comfyui_vram_helpers")

    env = support / "venv"
    python = env / "bin" / "python"
    if not python.exists():
        # Colab provides pip and its CUDA build of torch in the system site.
        venv.EnvBuilder(system_site_packages=True, with_pip=False).create(env)
    constraints = support / "colab-torch.txt"
    torch_pins = [f"{name}=={metadata.version(name)}" for name in ("torch", "torchvision", "torchaudio")]
    constraints.write_text("\n".join(torch_pins) + "\n", encoding="utf-8")
    subprocess.run([
        python, "-m", "pip", "install", "-c", constraints,
        "-r", root / "requirements.txt", "-r", gguf / "requirements.txt",
        *TOKENIZER_PACKAGES,
        # RMBG uses the pre-1.0 hf_hub_download(local_dir_use_symlinks=...)
        # API. The downloaded BiRefNet model imports timm and torchvision.ops.
        "huggingface-hub==0.36.0", "transformers==4.57.6", "timm==1.0.21", "opencv-python-headless",
    ], check=True)
    check = subprocess.run(
        [python, "-c", "from colab.setup_pipeline import _check_inference_packages; _check_inference_packages()"],
        cwd=PROJECT, stderr=subprocess.PIPE, text=True,
    )
    if check.returncode:
        # Colab may hide stderr inherited by a child process.
        detail = check.stderr.strip().rpartition("\n")[2] or f"exit code {check.returncode}"
        raise RuntimeError(f"ComfyUI 依赖检查失败，尚未启动服务。{detail[:800]}")
    return python


def run_model_download(command) -> None:
    """Stream downloader messages to Colab without exposing raw Hub logs or CLI arguments."""
    stage = next((arg[2:].upper() for arg in command if arg in ("--w2", "--w3")), "ComfyUI")
    allowed = ("Preparing ", "Models ready in ", "  [download] ", "  [retry] ",
               "  [skip] ", "  [ready] ", "  [copied] ", "[error] ")
    sensitive = re.compile(r"://|authorization:|bearer |token=|signature=|x-amz-|x-goog-|hf_[a-z0-9]{6,}", re.I)
    error = None
    # Only the driver's own single-line diagnostics should reach the notebook.
    # The Hub can log multi-line HTTP exceptions, including signed URLs.
    with subprocess.Popen(
        [command[0], "-u", *command[1:]], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
    ) as process:
        try:
            for raw in process.stdout:
                line = raw.rstrip("\r\n")
                if not line.startswith(allowed) or sensitive.search(line):
                    continue
                if line.startswith("[error] "):
                    error = line
                else:
                    print(line, flush=True)
            code = process.wait()
        except BaseException:
            process.kill()
            raise
    if code:
        raise RuntimeError(error or f"{stage} 模型准备失败，下载进程退出码 {code}。")


_process = None


def release_models(url: str) -> None:
    request = Request(f"{url}/free", data=b'{"unload_models": true, "free_memory": true}',
                      headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=30):
            pass
    except OSError as error:
        raise RuntimeError(f"ComfyUI /free 释放显存失败。{error}") from None


@contextmanager
def workflow_job(root: Path, stage: str, action: str):
    """Attach this action's context without dumping prompts, URLs or an entire server log."""
    log = root / ".colab-runtime" / "server.log"
    try:
        offset = log.stat().st_size
    except OSError:
        offset = 0
    try:
        yield
    except Exception as error:
        code = _process.poll() if _process is not None else None
        step = "生成视频" if stage == "W2" else "导出图集"
        reason = f"{type(error).__name__} · {error}"
        if code is not None:
            hint = f"ComfyUI 已退出（退出码 {code}），重跑「{step}」会重新启动服务。"
        elif "out of memory" in reason.lower() or "OutOfMemoryError" in reason:
            hint = "显存不足。请释放其他任务占用的显存。"
            hint += "也可从第 2 格改用 17 帧。" if stage == "W2" else "恢复外部视频时可先缩短视频或降低分辨率。"
        elif "unconfirmed" in reason:
            hint = "未收到任务 ID，任务可能仍在执行。请先检查服务日志和队列，避免重复提交。"
        elif isinstance(error, TimeoutError) or "/history" in reason:
            hint = f"连接恢复后重跑「{step}」，会先查询原任务的队列和历史记录。"
        else:
            hint = f"排除错误后重跑「{step}」，已通过校验的结果会保留。"
        # Only expose stack locations from this job. Exception text from the
        # structured API is already filtered, raw server output may contain secrets.
        locations = []
        try:
            with log.open("rb") as stream:
                end = stream.seek(0, 2)
                stream.seek(max(offset, end - 8192))
                tail = stream.read(8192).decode("utf-8", errors="replace")
            locations = re.findall(r'^\s*File "([^"\n]+\.py)", line (\d+)', tail, re.M)
        except OSError:
            pass  # A missing log must never mask the original exception.
        trace = " → ".join(f"{Path(path).name}:{line}" for path, line in locations[-3:])
        if trace:
            reason += f"\n服务端调用位置 {trace}"
        raise RuntimeError(f"[{stage}] 动作「{action}」失败。{reason}\n{hint}\n服务日志 {log}") from None


def stop_server() -> None:
    """Stop only the ComfyUI child started by this notebook kernel."""
    global _process
    if _process is not None and _process.poll() is None:
        _process.terminate()
        try:
            _process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            _process.kill()
            _process.wait()
    _process = None


atexit.register(stop_server)


def _read_json(url: str, timeout: float):
    with urlopen(url, timeout=timeout) as response:
        return json.load(response)


def _check_nodes(url: str) -> None:
    available = _read_json(f"{url}/object_info", timeout=90)
    required = {"ImageStitch", "SaveImage", "VAEDecodeTiled"}
    for workflow in ("w2-video-gen", "w3-spritesheet"):
        path = PROJECT / "workflows" / workflow / "workflow_api.json"
        graph = json.loads(path.read_text(encoding="utf-8"))
        required.update(node["class_type"] for node in graph.values())
    missing = sorted(required.difference(available))
    if missing:
        raise RuntimeError(f"ComfyUI failed to register these workflow nodes: {', '.join(missing)}")
    model_type, *details = available["BiRefNetRMBG"]["input"]["required"]["model"]
    models = model_type if isinstance(model_type, list) else details[0]["options"]
    if "BiRefNet_toonout" not in models:
        raise RuntimeError("The registered BiRefNet node lacks the BiRefNet_toonout model.")


def start_server(comfy_root: Path, *, extra_args=(), port: int = 8188) -> str:
    """Start or reuse our server and check the nodes used by W2 and W3."""
    global _process
    root = Path(comfy_root).resolve()
    python = root / ".colab-runtime" / "venv" / "bin" / "python"
    url = f"http://127.0.0.1:{port}"
    args = [str(python), "-u", str(root / "main.py"), "--listen", "127.0.0.1", "--port", str(port), *extra_args]
    if _process is not None and _process.poll() is None:
        if _process.args == args:
            # This exact process already passed the full /object_info check.
            # Avoid enumerating all nodes and model files on each cell retry.
            return url
        stop_server()
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError(f"Port {port} is in use. Choose a free port for this runtime.")

    log_path = root / ".colab-runtime" / "server.log"
    # Preserve a crashed worker's diagnostics when the next cell run restarts it.
    with log_path.open("ab") as log:
        log.write(b"\n--- ComfyUI start ---\n")
        log.flush()
        _process = subprocess.Popen(args, cwd=root, stdout=log, stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + 300
        while _process.poll() is None and time.monotonic() < deadline:
            try:
                _read_json(f"{url}/system_stats", timeout=3)
            except OSError:
                time.sleep(1)
                continue
            _check_nodes(url)
            return url
        raise RuntimeError(f"ComfyUI did not start (exit code {_process.poll()}).")
    except BaseException:
        stop_server()
        print(f"ComfyUI log: {log_path}")
        raise
