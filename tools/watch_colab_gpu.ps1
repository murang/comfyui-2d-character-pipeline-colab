# Run the Colab GPU watcher using the CLI credentials in a WSL distribution.
[CmdletBinding(PositionalBinding = $false)]
param(
    [ValidateNotNullOrEmpty()]
    [string] $Distro = 'Ubuntu',

    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $WatcherArgs = @()
)

$ErrorActionPreference = 'Stop'
& wsl.exe --distribution $Distro --cd $PSScriptRoot --exec python3 watch_colab_gpu.py @WatcherArgs
exit $LASTEXITCODE
