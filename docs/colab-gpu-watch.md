# 在 macOS 或 Windows 等待 Colab GPU

脚本使用 Google 官方 CLI，在你的电脑上申请名为 `character-gpu` 的会话。请保持终端打开，在一台设备上启动即可。[Google Colab CLI 0.8.0](https://pypi.org/project/google-colab-cli/0.8.0/)

## 安装并登录一次

Mac 使用「终端」。Windows 使用 WSL 的 Ubuntu 终端。以下命令使用 [uv](https://docs.astral.sh/uv/getting-started/installation/) 安装带 Python 3.12 的 CLI，然后列出当前账号的会话。第一次按 CLI 提示在浏览器登录。

```sh
uv tool install --python 3.12 'google-colab-cli==0.8.0'
export PATH="$(uv tool dir --bin):$PATH"
colab sessions
```

若 Windows 尚未安装 Ubuntu，可先在管理员 PowerShell 运行 `wsl --install -d Ubuntu`，按 Windows 提示完成安装，再在 Ubuntu 内执行上面的步骤。

## 启动

解压源码包，在仓库根目录打开终端。首次申请立即发出。脚本在每次申请结束后等待 30 秒，按 **L4 → A100 → G4** 循环。它通过 `colab sessions` 跳过当前账号任一会话已经占用的型号；全局库存以每次实际分配的答复为准。若三种型号均被已有会话占用，脚本只刷新清单。

**macOS 终端**

```sh
python3 tools/watch_colab_gpu.py
```

**Windows PowerShell**

```powershell
.\tools\watch_colab_gpu.ps1
```

如需高系统内存，在启动命令末尾加 `--high-mem`。如 WSL 发行版名称不同，可用 `.\tools\watch_colab_gpu.ps1 -Distro Ubuntu-24.04 --high-mem`。也可以直接在 Ubuntu 终端使用与 Mac 相同的命令。脚本每次调用 CLI 都会设置 `COLAB_CLI_ASSIGN_RETRIES=0`。

## 收到通知后

脚本确认服务端清单里的会话名称和 GPU 型号后结束轮询。Mac 会发系统通知，Windows 会弹窗，终端也会打印结果。重新启动时，如果这个命名会话已经存在，脚本会报告它。

在登录过 CLI 的 Mac 或 Ubuntu 终端执行 `colab url -s character-gpu --open` 可打开连到该 VM 的空白 Notebook。也可以执行 `colab url -s character-gpu` 并将链接复制到浏览器。已经打开的浏览器 Notebook 需要单独连接该 VM。用完后执行 `colab stop -s character-gpu` 释放资源。分配成功的 GPU 会使用账号的 Colab 资源。[官方会话命令](https://github.com/googlecolab/google-colab-cli/tree/v0.8.0#session-management)

等待期间按 **Ctrl+C** 可以退出。如果创建请求超时、登录失败或服务端限流，脚本会给出提示。创建结果不确定时，先运行 `colab sessions` 核对已分配的 VM，避免重复申请。
