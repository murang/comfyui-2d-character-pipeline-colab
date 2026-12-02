"""Wait for one named Google Colab GPU session on macOS or Linux/WSL."""

import argparse
from collections import deque
from dataclasses import dataclass
from datetime import datetime
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time


GPU_ORDER = ("L4", "A100", "G4")
INTERVAL = 30
SESSION_NAME = "character-gpu"


@dataclass(frozen=True)
class Session:
    name: str
    gpu: str


class CapacityUnavailable(RuntimeError):
    """The CLI reports a temporary capacity, usage or session limit (412)."""


class AcceleratorRejected(RuntimeError):
    """The backend rejected this accelerator for the account (400)."""


def log(message):
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def cli(*args):
    env = {**os.environ, "COLAB_CLI_ASSIGN_RETRIES": "0", "NO_COLOR": "1", "TERM": "dumb"}
    return subprocess.run(["colab", *args], stdin=subprocess.DEVNULL, capture_output=True,
                          text=True, encoding="utf-8", errors="replace", env=env)


def explain_error(output):
    if re.search(r"\b429\b|too many requests|rate.?limit", output, re.I):
        return "Colab 已限流，请按服务端提示稍后再试。"
    if re.search(r"\b(?:401|403)\b|unauthori[sz]ed|forbidden|credentials|authentication", output, re.I):
        return "请在同一终端执行 colab sessions，完成登录并确认账号权限。"
    return "请在同一终端运行 colab sessions 核对账号和活动会话。"


def list_sessions():
    result = cli("sessions")
    if result.returncode:
        raise RuntimeError("无法获取活动会话。" + explain_error(result.stderr))
    # v0.8.0 can suppress an authentication error and print an empty list.
    if re.search(r"\berror\b|authenticat|credentials|failed|https?://", result.stderr, re.I):
        raise RuntimeError("无法确认账号的活动会话。" + explain_error(result.stderr))
    sessions = []
    empty = False
    for line in result.stdout.splitlines():
        line = line.strip()
        if not line or re.fullmatch(r"\[colab\] Pruned \d+ stale local session\(s\)\.", line):
            continue
        if line == "[colab] No active sessions found on server.":
            empty = True
            continue
        match = re.fullmatch(r"\[(.+?)\] .+? \| Hardware: ([^|]+?) \| Shape: [^|]+ \| Variant: \S+", line)
        if not match:
            raise RuntimeError("无法识别 colab sessions 输出。请检查 CLI 版本并单独运行该命令。")
        sessions.append(Session(match[1], match[2].strip().upper()))
    if sessions and not empty:
        return sessions
    if empty and not sessions:
        return []
    raise RuntimeError("活动会话清单不完整，请运行 colab sessions 检查。")


def allocate(gpu, session, high_mem):
    args = ["new", "-s", session, "--gpu", gpu]
    if high_mem:
        args.append("--high-mem")
    result = cli(*args)
    output = result.stdout + "\n" + result.stderr
    if result.returncode == 0 and "[colab] Session READY." in result.stdout:
        return
    if result.returncode:
        if "[colab] Allocation refused (precondition failed)." in output:
            raise CapacityUnavailable()
        if f"[colab] Backend rejected accelerator '{gpu}'." in output:
            raise AcceleratorRejected()
    # A POST timeout may have created a VM. A new CLI call would use a new UUID.
    raise RuntimeError("申请结果未确认，已暂停申请以避免重复创建。" + explain_error(output))


def own_session(sessions, name):
    match = [s for s in sessions if s.name == name]
    if not match:
        return None
    if len(match) != 1 or match[0].gpu not in GPU_ORDER:
        raise RuntimeError(f"已有同名会话 {name}，硬件与目标不符。请运行 colab sessions 查看。")
    return match[0].gpu


def watch(list_sessions, allocate, wait, notify, *, session=SESSION_NAME, high_mem=False):
    order = deque(GPU_ORDER)
    rejected = set()
    while True:
        active = list_sessions()
        existing = own_session(active, session)
        if existing:
            notify(session, existing)
            return
        occupied = {s.gpu for s in active}
        for _ in GPU_ORDER:
            gpu = order[0]
            order.rotate(-1)
            if gpu not in occupied and gpu not in rejected:
                break
        else:
            log("当前没有可申请的候选型号，30 秒后刷新。")
            wait(INTERVAL)
            continue

        log(f"申请 {gpu} …")
        try:
            allocate(gpu, session, high_mem)
        except CapacityUnavailable:
            log(f"{gpu} 本次未获分配（容量、使用量或会话数限制），30 秒后尝试下一候选。")
        except AcceleratorRejected:
            rejected.add(gpu)
            if len(rejected) == len(GPU_ORDER):
                raise RuntimeError("账号的三个型号申请均被拒绝，请检查加速器资格和配额。")
            log(f"服务端拒绝了 {gpu}，本次运行跳过该型号。")
        except RuntimeError:
            # A lost POST response can leave a live VM. Only adopt it if the
            # server inventory and local session name identify it unambiguously.
            actual = own_session(list_sessions(), session)
            if actual:
                notify(session, actual)
                return
            raise
        else:
            # Give the inventory time to catch up. Never issue a second POST here.
            for i in range(3):
                if i:
                    wait(2)
                actual = own_session(list_sessions(), session)
                if actual:
                    notify(session, actual)
                    return
            raise RuntimeError("CLI 已返回成功，清单暂未确认目标会话。请运行 colab sessions 核对。")
        wait(INTERVAL)


def notify_ready(session, gpu):
    title = "Google Colab GPU 已就绪"
    message = f"{gpu} · {session}"
    log(f"\a{message}。轮询已结束。打开会话：colab url -s {session} --open")
    print(f"使用完毕释放：colab stop -s {session}", flush=True)
    if sys.platform == "darwin":
        # osascript receives fixed script text and separate data arguments.
        script = ('on run argv\n display notification (item 2 of argv) with title '
                  '(item 1 of argv) sound name "Glass"\nend run')
        command = ["osascript", "-e", script, title, message]
    elif "microsoft" in platform.release().lower() or "WSL_INTEROP" in os.environ:
        # The dialog can stay visible after the watcher exits.
        script = ("Add-Type -AssemblyName System.Windows.Forms; "
                  "[void][System.Windows.Forms.MessageBox]::Show("
                  "[Console]::In.ReadToEnd(), 'Google Colab')")
        command = ["powershell.exe", "-NoProfile", "-WindowStyle", "Hidden", "-Command", script]
        try:
            popup = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL, start_new_session=True)
            popup.stdin.write(f"Colab GPU ready: {gpu} ({session})".encode("utf-8"))
            popup.stdin.close()
        except OSError:
            log("Windows 通知未显示。上方已打印会话名和打开命令。")
        return
    elif shutil.which("notify-send"):
        command = ["notify-send", title, message]
    else:
        return
    try:
        subprocess.run(command, check=True)
    except (OSError, subprocess.CalledProcessError):
        log("系统通知未显示。上方已打印会话名和打开命令。")


def main():
    parser = argparse.ArgumentParser(description="每 30 秒按 L4 → A100 → G4 循环申请一个 Colab GPU。")
    parser.add_argument("--high-mem", action="store_true", help="在支持的型号上请求高系统内存")
    args = parser.parse_args()
    if not shutil.which("colab"):
        # WSL --exec starts without loading the user's shell profile.
        os.environ["PATH"] = str(Path.home() / ".local/bin") + os.pathsep + os.environ.get("PATH", "")
    if os.name != "posix" or not shutil.which("colab"):
        parser.exit(1, "请在装有 google-colab-cli 的 macOS 或 WSL/Linux 环境中运行。\n")
    import fcntl

    lock_dir = Path.home() / ".cache" / "character-pipeline"
    lock_dir.mkdir(parents=True, exist_ok=True)
    with (lock_dir / "gpu-watch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "本机已有一个 GPU 轮询脚本在运行。\n")
        watch(list_sessions, allocate, time.sleep, notify_ready, high_mem=args.high_mem)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\n已停止轮询。若中断时正在分配，请用 colab sessions 检查结果。")
    except (OSError, RuntimeError) as error:
        sys.exit(str(error))
