"""Install or check the Python environment for the GPU of this machine.

    py -3.11 tools/setup_env.py           detect the machine, create .venv if missing, install, check
    python tools/setup_env.py --check     detect the machine and check .venv only (night-run.ps1 runs this)
    python tools/setup_env.py --show      print the detected machine only

The machine is found in platforms/machines.json by GPU name. Its PyTorch build is pinned in
platforms/torch-<profile>.txt; every other package is pinned in requirements.txt. Both files go to pip
in one call, so no package can pull in the CPU torch from PyPI in place of the CUDA build.

The last line printed is one summary line, `... env=OK` or `... env=BROKEN: <reason>`; exit code 0 or 1.
Works with any Python 3.11; the checks always run inside .venv.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sidecar.machine import Machine, detect, torch_pins  # noqa: E402

VENV = ROOT / ".venv"
REQUIREMENTS = ROOT / "requirements.txt"
PYTHON_VERSION = (3, 11)

# Runs inside .venv. Prints one JSON line about torch and the GPU.
PROBE = r"""
import json, sys
info = {"python": "%d.%d.%d" % sys.version_info[:3]}
try:
    import torch
    info["torch"] = torch.__version__
    info["cuda_available"] = torch.cuda.is_available()
    if info["cuda_available"]:
        info["device"] = torch.cuda.get_device_name(0)
        info["arch_list"] = torch.cuda.get_arch_list()
        x = torch.randn(512, 512, device="cuda", dtype=torch.float16)
        info["fp16_matmul_ok"] = bool(torch.isfinite(x @ x).all().item())
except Exception as error:
    info["error"] = f"{type(error).__name__}: {error}"
print(json.dumps(info))
"""


def venv_python() -> Path:
    return VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def run(cmd: list[str]) -> None:
    print("+", " ".join(str(part) for part in cmd), flush=True)
    subprocess.run(cmd, check=True)


def create_venv() -> None:
    if sys.version_info[:2] != PYTHON_VERSION:
        raise SystemExit(f"{VENV} is missing: run this with Python 3.11 (py -3.11 tools/setup_env.py) to create it")
    run([sys.executable, "-m", "venv", str(VENV)])
    run([str(venv_python()), "-m", "pip", "install", "--upgrade", "pip"])


def install(machine: Machine) -> None:
    run([str(venv_python()), "-m", "pip", "install",
         "-r", str(machine.torch_requirements), "-r", str(REQUIREMENTS)])


def check(machine: Machine) -> list[str]:
    """Problems with .venv on this machine; empty when it is ready."""
    python = venv_python()
    if not python.exists():
        return [f"{VENV.name} is missing: run py -3.11 tools/setup_env.py"]
    problems = []
    result = subprocess.run([str(python), "-c", PROBE], capture_output=True, text=True)
    try:
        info = json.loads(result.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        return [f"could not run python in {VENV.name}: {result.stderr.strip()[-300:]}"]

    if tuple(int(n) for n in info["python"].split(".")[:2]) != PYTHON_VERSION:
        problems.append(f"{VENV.name} has Python {info['python']}, needs 3.11")
    if "error" in info:
        return problems + [f"torch does not work: {info['error']}"]
    wanted = torch_pins(machine.torch_profile)
    if info["torch"] != wanted["torch"]:
        problems.append(f"torch {info['torch']} installed, {machine.id} needs {wanted['torch']} "
                        f"({machine.torch_requirements.name})")
    if not info["cuda_available"]:
        problems.append("torch.cuda.is_available() is False")
    else:
        if machine.gpu.sm not in info["arch_list"]:
            problems.append(f"torch {info['torch']} has no {machine.gpu.sm} kernels for {info['device']}")
        if not info.get("fp16_matmul_ok"):
            problems.append("fp16 matmul on the GPU gave non-finite values")

    pip_check = subprocess.run([str(python), "-m", "pip", "check"], capture_output=True, text=True)
    if pip_check.returncode != 0:
        problems.append("pip check: " + "; ".join(pip_check.stdout.strip().splitlines()[:3]))
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="check .venv only, install nothing")
    mode.add_argument("--show", action="store_true", help="print the detected machine only")
    args = parser.parse_args()

    try:
        machine = detect()
    except Exception as error:
        print(f"machine=? env=BROKEN: {error}")
        return 1
    if not machine.known:
        print(f"WARNING: {machine.gpu.name} is not in platforms/machines.json; using guessed settings. "
              "Add an entry for this machine.")
    if args.show:
        print(machine.summary())
        return 0

    if not args.check:
        if not venv_python().exists():
            create_venv()
        install(machine)

    problems = check(machine)
    for problem in problems:
        print(f"  problem: {problem}")
    status = "env=OK" if not problems else f"env=BROKEN: {problems[0]}"
    print(f"{machine.summary()} {status}")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
