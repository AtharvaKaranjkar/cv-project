"""Record hardware to results/env/hardware.txt and packages to packages.txt (Phase 0)."""
import os
import platform
import shutil
import subprocess
import sys

from gainnet.utils import ROOT


def run(*cmd) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=120).stdout.strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"unavailable: {exc}"


def main():
    env = ROOT / "results" / "env"
    env.mkdir(parents=True, exist_ok=True)
    ram = run("powershell", "-NoProfile", "-Command",
              "[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1)")
    cpu = run("powershell", "-NoProfile", "-Command",
              "(Get-CimInstance Win32_Processor).Name")
    # header line only: the full table lists other people's processes
    cuda = next((line.strip(" |") for line in run("nvidia-smi").splitlines()
                 if "CUDA" in line), "CUDA version unavailable")
    gpu = run("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv")
    lines = [f"OS: {platform.platform()}", f"CPU: {cpu} ({os.cpu_count()} threads)",
             f"RAM GB: {ram}", f"Free disk GB: {shutil.disk_usage(ROOT).free / 2**30:.1f}",
             f"Python: {sys.version.split()[0]}", "", gpu, "", cuda]
    (env / "hardware.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (env / "packages.txt").write_text(run(sys.executable, "-m", "pip", "freeze",
                                          "--exclude-editable") + "\n", encoding="utf-8")
    print("\n".join(lines[:7]))


if __name__ == "__main__":
    main()
