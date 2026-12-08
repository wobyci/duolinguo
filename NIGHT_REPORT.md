# Night report

## T1 Repo skeleton: done (2026-12-08)

- Added the `sidecar/` package, `tests/test_smoke.py`, `bench/`, `tools/`, `pytest.ini` and `requirements.txt`
  (all installed packages pinned; torch/torchaudio come from the cu124 index). `out/` and `models/` exist
  locally and are git-ignored. The existing `.gitignore` already covered the required entries.
- `pytest.ini` sets `pythonpath = .` so tests can import `sidecar` without installing it.
- Check `pytest -q tests/test_smoke.py`: 2 passed in 1.76 s (includes `torch.cuda.is_available()`).
- Note: a direct `nvidia-smi` call from the headless session was refused (needs approval). T1 does not need it,
  but later benchmarks must print the GPU name from `nvidia-smi`.

## T2 Sidecar health server: done (2026-12-08)

- Added `sidecar/server.py` (WebSocket on `127.0.0.1:8765`, run with `python -m sidecar.server`) and
  `tools/check_health.py`. Pinned `websockets==15.0.1`. Bad requests get `{"ok":false,"error":...}`;
  the check only exercises `health`, not these error replies.
- Check `python tools/check_health.py`: exit 0, reply
  `{"ok": true, "gpu": "NVIDIA GeForce RTX 3060 Laptop GPU", "cuda": "12.4", "models": []}`.
- The GPU name comes from `torch.cuda.get_device_name`, not `nvidia-smi`. `models` is empty until one is loaded.
- Before AceStudioML integration: the server does not check the `Origin` header or any token, so a web page
  open in a browser on this machine could also connect. Decide what the Electron client sends, then restrict it.

## Licences

No models downloaded yet.
