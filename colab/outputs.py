"""Validate Colab results before reusing them or publishing replacements."""

import shutil
import subprocess
from pathlib import Path

from PIL import Image

from drivers.run_w3_spritesheet import CELL_SIZE


# PyAV lives in ComfyUI's isolated interpreter. Only bad media should trigger
# another expensive W2 job. A missing package or disk error must stop the run.
_PROBE = """import av, sys
from itertools import islice
try:
    with av.open(sys.argv[1]) as video:
        if not video.streams.video:
            raise ValueError("没有视频轨道")
        print(sum(1 for _ in islice(video.decode(video=0), 4097)))
except (av.error.InvalidDataError, EOFError, ValueError) as exc:
    print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
    sys.exit(2)
"""


def video_frames(python: Path, clip: Path, expected: int | None = None) -> int:
    # Container metadata alone can report the expected length for a truncated MP4.
    result = subprocess.run([python, "-c", _PROBE, clip], capture_output=True, text=True)
    if result.returncode:
        detail = result.stderr.strip().rpartition("\n")[2] or f"退出码 {result.returncode}"
        if result.returncode == 2:
            raise ValueError(f"{clip.name} 无法解码。{detail[:500]}")
        raise RuntimeError(f"检查 {clip.name} 失败，请检查运行环境和文件权限。{detail[:500]}")
    count = int(result.stdout)
    # ImageFromBatch.length in the pinned ComfyUI release is capped at 4096.
    if count > 4096:
        raise ValueError(f"{clip.name} 超过图集节点的 4096 帧上限，请先裁短视频。")
    if count == 0 or (expected is not None and count != expected):
        raise ValueError(f"{clip.name} 实际有 {count} 帧，需要 {expected or '至少 1'} 帧。")
    return count


def video_stamp(clip: Path) -> tuple[int, int, int]:
    # Avoid decoding again during export. A replacement can preserve mtime and size.
    stat = clip.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def sheet_preview(sheet: Path, frames: int) -> Image.Image:
    with Image.open(sheet) as im:
        if im.format != "PNG" or im.mode != "RGBA" or im.size != (frames * CELL_SIZE, CELL_SIZE):
            raise ValueError(f"{sheet.name} 图集规格有误 {im.format} {im.mode} {im.size}")
        lo, hi = im.getchannel("A").getextrema()
        if lo != 0 or hi == 0:
            raise ValueError(f"{sheet.name} 图集没有有效的前景和透明背景。")
        indices = sorted({round(i * (frames - 1) / 4) for i in range(5)})
        preview = Image.new("RGBA", (len(indices) * CELL_SIZE, CELL_SIZE))
        for column, index in enumerate(indices):
            left = index * CELL_SIZE
            frame = im.crop((left, 0, left + CELL_SIZE, CELL_SIZE))
            preview.paste(frame, (column * CELL_SIZE, 0))
        return preview


def save_output(source: Path, target: Path) -> None:
    # Keep the previous result until the validated replacement is fully copied.
    pending = target.with_suffix(target.suffix + ".partial")
    try:
        shutil.copyfile(source, pending)
        pending.replace(target)
    finally:
        pending.unlink(missing_ok=True)
