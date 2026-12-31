"""Train overnight, then shut the PC down.

Run from any terminal:
    python train_overnight.py                       30,000 episodes, then shut down
    python train_overnight.py --episodes 20000      shorter run
    python train_overnight.py --no-shutdown         train only, leave the PC on
    python train_overnight.py --resume checkpoints/<run>/latest.pt

Any option not listed here is passed straight to mappo_RNN.py.
Ctrl+C stops training and does NOT shut down.
During the countdown at the end, cancel with:  shutdown /a
"""

import ctypes
import os
import subprocess
import sys
import threading
import time
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAIN_SCRIPT = HERE / "mappo_RNN.py"
VENV_PYTHON = HERE.parent / ".venv" / "Scripts" / "python.exe"

SHUTDOWN_DELAY = 300  # seconds of warning before the PC turns off
EARLY_CRASH = 600  # a crash sooner than this leaves the PC on so you can see it

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def keep_awake(on):
    """Stop Windows from sleeping while this script runs. The screen can still turn off."""
    if os.name != "nt":
        return
    set_state = ctypes.windll.kernel32.SetThreadExecutionState
    set_state.argtypes = [ctypes.c_uint]
    set_state.restype = ctypes.c_uint
    if not set_state(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0)):
        print("WARNING: could not block sleep. Set Sleep to Never in Windows settings.", flush=True)


def main():
    parser = ArgumentParser(description="Train overnight, then shut down.")
    parser.add_argument("--episodes", type=int, default=30_000)
    parser.add_argument("--no-shutdown", action="store_true")
    args, extra = parser.parse_known_args()

    python = VENV_PYTHON if VENV_PYTHON.exists() else Path(sys.executable)
    command = [str(python), "-u", str(TRAIN_SCRIPT), "--episodes", str(args.episodes), *extra]

    log_dir = HERE / "overnight_logs"
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"train_{datetime.now():%Y-%m-%d_%H-%M-%S}.log"

    keep_awake(True)
    start = time.time()
    with open(log_path, "w", encoding="utf-8", buffering=1) as log:

        def say(text):
            print(text, flush=True)
            log.write(text + "\n")

        say(f"Command: {subprocess.list2cmdline(command)}")
        say(f"Log: {log_path}")
        say("Shutdown afterwards: " + ("no" if args.no_shutdown else "YES (Ctrl+C now to stop)"))

        process = subprocess.Popen(
            command,
            cwd=HERE,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
        )

        def copy_output():
            for line in process.stdout:
                log.write(line)
                try:
                    print(line, end="", flush=True)
                except (OSError, UnicodeError):
                    pass  # a console problem must not stop the log

        # Read in a thread, so a leftover StarCraft process can't block the shutdown.
        reader = threading.Thread(target=copy_output, daemon=True)
        reader.start()
        try:
            while process.poll() is None:
                time.sleep(1)
        except KeyboardInterrupt:
            process.terminate()
            process.wait()
            reader.join(timeout=10)
            say("\nStopped by you. Not shutting down.")
            return 1

        reader.join(timeout=10)
        elapsed = time.time() - start
        code = process.returncode
        result = "finished" if code == 0 else f"CRASHED (exit code {code})"
        say(f"\nTraining {result} after {elapsed / 3600:.2f} hours.")

        shut_down = not args.no_shutdown
        if code != 0 and elapsed < EARLY_CRASH:
            say("It crashed early, so the PC is staying on. The error is above.")
            shut_down = False
        if shut_down:
            say(f"Shutting down in {SHUTDOWN_DELAY} seconds. Cancel with: shutdown /a")

    keep_awake(False)
    if shut_down:
        subprocess.run(["shutdown", "/s", "/t", str(SHUTDOWN_DELAY)], check=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
