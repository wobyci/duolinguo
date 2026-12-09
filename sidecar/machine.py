"""Which machine is this? Matches the local NVIDIA GPU to an entry in platforms/machines.json.

Run:  python -m sidecar.machine        (prints the detected machine)

Does not import torch: it has to work before the environment is installed and when torch is broken.
Code that needs per-machine settings (VRAM budget, batch sizes) calls detect().
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLATFORMS_DIR = ROOT / "platforms"
MACHINES_FILE = PLATFORMS_DIR / "machines.json"


@dataclass(frozen=True)
class Gpu:
    name: str
    memory_mib: int
    compute_cap: float  # 8.6 for sm_86, 12.0 for sm_120

    @property
    def sm(self) -> str:
        """The CUDA architecture name PyTorch lists in torch.cuda.get_arch_list(), e.g. sm_120."""
        major, minor = f"{self.compute_cap:.1f}".split(".")
        return f"sm_{major}{minor}"


@dataclass(frozen=True)
class Machine:
    id: str
    description: str
    gpu: Gpu
    torch_profile: str
    vram_budget_mib: int
    known: bool  # False: no entry in machines.json matched, the settings were guessed from the GPU
    notes: str = ""

    @property
    def torch_requirements(self) -> Path:
        return PLATFORMS_DIR / f"torch-{self.torch_profile}.txt"

    def summary(self) -> str:
        return (f"machine={self.id} gpu=\"{self.gpu.name}\" {self.gpu.sm} vram={self.gpu.memory_mib}MiB "
                f"vram_budget_mib={self.vram_budget_mib} torch_profile={self.torch_profile}")


def load_config(path: Path | str = MACHINES_FILE) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def query_gpu(nvidia_smi: str = "nvidia-smi") -> Gpu:
    """The first GPU nvidia-smi lists (CUDA device 0 on a one-GPU machine)."""
    exe = shutil.which(nvidia_smi)
    if not exe:
        raise RuntimeError("nvidia-smi not found: install the NVIDIA driver")
    out = subprocess.run(
        [exe, "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True).stdout
    lines = [line for line in out.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError("nvidia-smi lists no GPU")
    name, memory, cap = (part.strip() for part in lines[0].split(","))
    return Gpu(name=name, memory_mib=int(float(memory)), compute_cap=float(cap))


def profile_supports(config: dict, profile: str, gpu: Gpu) -> bool:
    limits = config["torch_profiles"][profile]
    return limits["min_compute_cap"] <= gpu.compute_cap <= limits["max_compute_cap"]


def torch_pins(profile: str, platforms_dir: Path = PLATFORMS_DIR) -> dict[str, str]:
    """{'torch': '2.7.1+cu128', 'torchaudio': ...} as pinned in platforms/torch-<profile>.txt."""
    pins = {}
    for line in (platforms_dir / f"torch-{profile}.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if "==" in line and not line.startswith("-"):
            name, version = line.split("==", 1)
            pins[name.strip().lower()] = version.strip()
    return pins


def detect(gpu: Gpu | None = None, config: dict | None = None) -> Machine:
    """The machines.json entry for this GPU, or guessed settings if there is none."""
    config = config if config is not None else load_config()
    gpu = gpu if gpu is not None else query_gpu()

    for entry in config["machines"]:
        if re.search(entry["gpu_name_regex"], gpu.name, re.IGNORECASE):
            profile = entry["torch_profile"]
            if profile not in config["torch_profiles"]:
                raise ValueError(f"machine {entry['id']}: unknown torch_profile {profile!r}")
            if not profile_supports(config, profile, gpu):
                raise ValueError(f"machine {entry['id']}: torch_profile {profile} does not support "
                                 f"{gpu.name} ({gpu.sm})")
            return Machine(id=entry["id"], description=entry.get("description", ""), gpu=gpu,
                           torch_profile=profile, vram_budget_mib=int(entry["vram_budget_mib"]),
                           known=True, notes=entry.get("notes", ""))

    for profile in config["fallback_profile_order"]:
        if profile_supports(config, profile, gpu):
            break
    else:
        raise ValueError(f"no torch profile supports {gpu.name} ({gpu.sm}): add one to {MACHINES_FILE.name}")
    budget = max(0, gpu.memory_mib - int(config["fallback_reserve_mib"]))
    slug = re.sub(r"[^a-z0-9]+", "-", gpu.name.lower()).strip("-")
    return Machine(id=f"unknown-{slug}", description="not in platforms/machines.json", gpu=gpu,
                   torch_profile=profile, vram_budget_mib=budget, known=False)


if __name__ == "__main__":
    machine = detect()
    print(machine.summary())
    if not machine.known:
        print(f"note: no entry in {MACHINES_FILE.relative_to(ROOT)}, settings are guessed")
