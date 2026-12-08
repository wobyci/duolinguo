"""Smoke test: the sidecar package imports and CUDA is usable."""

import torch

import sidecar


def test_sidecar_imports():
    assert sidecar.__version__


def test_cuda_available():
    assert torch.cuda.is_available()
