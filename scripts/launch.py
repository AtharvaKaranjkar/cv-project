"""Run a long job in its own console window, logging to results/logs/<run_id>.log.

    python scripts/launch.py <run_id> scripts/some_job.py --config configs/x.yaml

Running the same command again appends to the log and the job resumes itself.
Watch it with:  Get-Content results/logs/<run_id>.log -Tail 20 -Wait
"""
import os
import signal
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_and_log(log: Path, command: list) -> int:
    """Child side: copy the job's output to the console and the log, line by line."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)    # let the job save and exit itself
    log.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    with open(log, "ab") as f:
        def emit(data: bytes):
            f.write(data)
            f.flush()
            try:
                sys.stdout.buffer.write(data)
                sys.stdout.flush()
            except (OSError, AttributeError):
                pass

        emit(f"=== start: {' '.join(command)}\n".encode())
        job = subprocess.Popen([sys.executable, *command], cwd=ROOT, env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        for line in job.stdout:
            emit(line)
        code = job.wait()
        emit(f"=== exit code {code}\n".encode())
    return code


def main(argv) -> int:
    if argv[:1] == ["--child"]:
        code = run_and_log(Path(argv[1]), argv[2:])
        if sys.stdin and sys.stdin.isatty():
            try:
                input("Job finished. Press Enter to close.")
            except EOFError:        # Windows reports the null device as a terminal
                pass
        return code
    if len(argv) < 2:
        print(__doc__)
        return 2
    run_id, command = argv[0], argv[1:]
    log = ROOT / "results" / "logs" / f"{run_id}.log"
    flags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
    child = subprocess.Popen([sys.executable, __file__, "--child", str(log), *command],
                             cwd=ROOT, creationflags=flags)
    print(f"started pid {child.pid}\nlog: {log}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
