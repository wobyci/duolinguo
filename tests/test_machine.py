"""Machine detection (sidecar/machine.py) and the platform files it reads. No GPU needed."""

import re

import pytest

from sidecar.machine import PLATFORMS_DIR, ROOT, Gpu, detect, load_config, torch_pins

RTX_3060_LAPTOP = Gpu("NVIDIA GeForce RTX 3060 Laptop GPU", 6144, 8.6)
RTX_5090_LAPTOP = Gpu("NVIDIA GeForce RTX 5090 Laptop GPU", 24463, 12.0)
RTX_4090 = Gpu("NVIDIA GeForce RTX 4090", 24564, 8.9)
RTX_5080 = Gpu("NVIDIA GeForce RTX 5080", 16303, 12.0)


@pytest.fixture(scope="module")
def config():
    return load_config()


def test_known_laptops(config):
    old = detect(RTX_3060_LAPTOP, config)
    new = detect(RTX_5090_LAPTOP, config)
    assert (old.id, old.torch_profile, old.vram_budget_mib, old.known) == ("laptop-3060", "cu124", 6144, True)
    assert (new.id, new.torch_profile, new.known) == ("laptop-5090", "cu128", True)
    assert new.gpu.sm == "sm_120" and old.gpu.sm == "sm_86"


def test_unknown_gpu_gets_a_profile_that_supports_it(config):
    ada = detect(RTX_4090, config)
    blackwell = detect(RTX_5080, config)
    assert not ada.known and ada.torch_profile == "cu124"
    assert not blackwell.known and blackwell.torch_profile == "cu128"
    assert blackwell.vram_budget_mib == RTX_5080.memory_mib - config["fallback_reserve_mib"]


def test_profile_that_cannot_run_the_gpu_is_refused(config):
    bad = {**config, "machines": [{**config["machines"][0], "gpu_name_regex": "RTX 5090"}]}
    with pytest.raises(ValueError, match="does not support"):
        detect(RTX_5090_LAPTOP, bad)


def test_every_profile_has_a_pinned_torch_file(config):
    machines = config["machines"]
    assert len({m["id"] for m in machines}) == len(machines)
    for profile in config["torch_profiles"]:
        pins = torch_pins(profile)
        assert pins["torch"].endswith("+" + profile), profile
        assert pins["torchaudio"] == pins["torch"], profile
    for machine in machines:
        assert machine["torch_profile"] in config["torch_profiles"]
        assert machine["vram_budget_mib"] > 0
    assert set(config["fallback_profile_order"]) <= set(config["torch_profiles"])
    assert (PLATFORMS_DIR / "machines.json").exists()


def test_requirements_txt_leaves_torch_to_the_platform_files():
    """A torch pin in requirements.txt would fight the per-machine build."""
    text = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert not re.search(r"^\s*(torch|torchaudio|sympy)\s*==", text, re.MULTILINE | re.IGNORECASE)
    assert "download.pytorch.org" not in text
