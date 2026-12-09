"""MuseTalk batch sizes chosen from the machine's VRAM budget (sidecar/lipsync.py). No GPU needed."""

from sidecar import lipsync
from sidecar.machine import Gpu, detect

LAPTOP_3060 = detect(Gpu("NVIDIA GeForce RTX 3060 Laptop GPU", 6144, 8.6))
LAPTOP_5090 = detect(Gpu("NVIDIA GeForce RTX 5090 Laptop GPU", 24463, 12.0))


def test_6_gb_keeps_the_t11_values():
    budget = LAPTOP_3060.vram_budget_mib
    assert budget == 6144
    assert lipsync.batch_sizes(budget, "full") == (1, 4, 8)
    assert lipsync.batch_sizes(budget, "tiny") == (1, 4, 8, 16)
    assert lipsync.render_batch_size(budget) == 8


def test_laptop_5090_tries_larger_batches():
    budget = LAPTOP_5090.vram_budget_mib
    sizes = lipsync.batch_sizes(budget, "full")
    assert sizes[:3] == (1, 4, 8) and max(sizes) > 16
    assert all(lipsync.vram_estimate_mib(b) <= budget for b in sizes)
    assert lipsync.render_batch_size(budget) == lipsync.RENDER_MAX_BATCH


def test_tiny_budget_still_runs():
    assert lipsync.batch_sizes(1000, "full") == (1,)
    assert lipsync.render_batch_size(1000) == 1


def test_estimate_matches_the_laptop_3060_measurement():
    assert abs(lipsync.vram_estimate_mib(8, "full") - 4782) < 250   # T11, laptop-3060
