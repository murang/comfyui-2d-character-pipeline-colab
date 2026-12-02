"""Choose W2 settings for the CUDA device assigned to this Colab session."""

import re
import warnings
from dataclasses import dataclass


@dataclass(frozen=True)
class GpuProfile:
    device: str
    total_gib: float
    free_gib: float
    tiled_decode: bool

    @property
    def server_args(self) -> tuple[str, ...]:
        # The GGUF workflow explicitly unloads experts between sampling stages.
        args = ("--disable-dynamic-vram", "--cache-none")
        return (*args, "--lowvram") if self.tiled_decode else args


def choose_profile(device: str, total_gib: float, free_gib: float) -> GpuProfile:
    """Select a decode profile from the assigned device and its free memory."""
    if not re.search(r"\b(A100|L4|RTX PRO 6000 Blackwell Server Edition)\b", device, re.IGNORECASE):
        raise RuntimeError(f"当前设备为 {device}。请在 Colab 运行时选择 A100、G4 或 L4 后重新连接。")
    # Compare usable GiB. An L4 marketed as 24 GB generally reports ~22 GiB.
    if free_gib < 18:
        warnings.warn(
            f"{device} 可用 {free_gib:.1f}/{total_gib:.1f} GiB，W2 可能显存不足。"
            "可先释放其他任务占用的显存，或选择 17 帧预览。", stacklevel=2,
        )
    use_tiles = bool(re.search(r"\bL4\b", device, re.IGNORECASE)) or free_gib < 32
    return GpuProfile(device, total_gib, free_gib, use_tiles)


def detect_profile() -> GpuProfile:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("当前 Colab 会话没有可用的 CUDA GPU。请在「更改运行时类型」中选择 GPU 后重新连接。")
    device = torch.cuda.current_device()
    free, total = torch.cuda.mem_get_info(device)
    return choose_profile(torch.cuda.get_device_name(device), total / 2**30, free / 2**30)
