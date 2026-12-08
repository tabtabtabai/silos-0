"""Run the frozen task list with upstream RoboLab and the submission client."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from install_client import ROBOLAB_SHA


def commands(checkout, python, output, tasks, host, port):
    for name in tasks:
        yield [python, "policies/matrix/run.py", "--remote-host", host, "--remote-port", str(port),
               "--task", name, "--num-envs", "10", "--num-runs", "1", "--headless",
               "--instruction-type", "default", "--enable-subtask", "--renderer", "realtime",
               "--gripper-force-fix", "--open-loop-horizon", "8", "--output-folder-name", str(output)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robolab", type=Path, required=True)
    parser.add_argument("--python", required=True, help="Isaac/RoboLab environment's Python executable or python.sh")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", action="append", help="Select a task; repeat for multiple tasks")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    tasks = json.loads((root / "configs/tasks.json").read_text())["tasks"]
    selected = args.task or tasks
    if len(set(selected)) != len(selected) or any(t not in tasks for t in selected):
        parser.error("Select unique names from configs/tasks.json")
    checkout, output = args.robolab.resolve(), args.output.resolve()
    if output.exists():
        parser.error("Choose a new output directory; this launcher does not resume existing runs")
    sha = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if sha != ROBOLAB_SHA:
        parser.error(f"Expected RoboLab {ROBOLAB_SHA}")
    if not (checkout / "policies/matrix/run.py").is_file():
        parser.error("Run scripts/install_client.py first")
    env = {**os.environ, "PYTHONPATH": str(checkout) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    for cmd in commands(checkout, args.python, output, selected, args.host, args.port):
        print(shlex.join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, cwd=checkout, env=env, check=True)


if __name__ == "__main__":
    main()
