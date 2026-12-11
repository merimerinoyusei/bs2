"""Run bs2 with Python-level outbound network access disabled, including workers.

Uses the installed interpreter directly, without the Python install manager.
This task needs only local files and multiprocessing IPC. The audit hook is
installed before loading bs2/PyTorch and is inherited by spawned worker entry.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ["DO_NOT_TRACK"] = "1"
# VsDevCmd.bat checks this before launching Send-VsDevShellTelemetry.
# Unlike the Python socket hook, this also covers the native compiler setup.
os.environ["VSCMD_SKIP_SENDTELEMETRY"] = "1"
os.environ["DOTNET_CLI_TELEMETRY_OPTOUT"] = "1"
os.environ["POWERSHELL_TELEMETRY_OPTOUT"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["WANDB_MODE"] = "disabled"


def local_host(host):
    if isinstance(host, bytes):
        host = host.decode("ascii", errors="replace")
    return host in (None, "", "localhost", "127.0.0.1", "::1", "0.0.0.0", "::")


def audit(event, args):
    if event == "socket.getaddrinfo" and not local_host(args[0]):
        raise PermissionError("Offline bs2: external DNS disabled")
    if event in ("socket.connect", "socket.sendto"):
        address = args[-1]
        if isinstance(address, tuple) and not local_host(address[0]):
            raise PermissionError("Offline bs2: external network disabled")


sys.addaudithook(audit)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == "__main__":
    # Keep this file as __main__ so Windows spawn executes the audit-hook setup
    # in every worker, before unpickling its bs2 task function.
    from bs2.cli import main
    main()
