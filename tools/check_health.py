"""Start the sidecar server, send a health request, print the reply.

Exits 0 only if the reply has `ok` and `gpu` set.
"""

import asyncio
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from websockets.asyncio.client import connect  # noqa: E402

from sidecar.server import HOST, PORT  # noqa: E402

STARTUP_TIMEOUT_S = 60
REPLY_TIMEOUT_S = 10


def port_in_use() -> bool:
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex((HOST, PORT)) == 0


async def request_health(server: subprocess.Popen) -> dict:
    """Connect as soon as the server is listening, then ask for its health."""
    deadline = time.monotonic() + STARTUP_TIMEOUT_S
    while True:
        if server.poll() is not None:
            raise RuntimeError(f"server exited with code {server.returncode}")
        try:
            # proxy=None: never route a loopback connection through a system proxy.
            async with connect(f"ws://{HOST}:{PORT}", proxy=None) as websocket:
                await websocket.send(json.dumps({"cmd": "health"}))
                return json.loads(await asyncio.wait_for(websocket.recv(), REPLY_TIMEOUT_S))
        except ConnectionRefusedError:
            if time.monotonic() > deadline:
                raise
            await asyncio.sleep(0.2)


def main() -> int:
    # An already running server would answer instead of the code under test.
    if port_in_use():
        print(f"FAIL: {HOST}:{PORT} is already in use; stop that process first")
        return 1

    server = subprocess.Popen([sys.executable, "-m", "sidecar.server"], cwd=ROOT)
    try:
        reply = asyncio.run(request_health(server))
    except Exception as exc:
        print(f"FAIL: {type(exc).__name__}: {exc}")
        return 1
    finally:
        server.terminate()
        server.wait(timeout=10)

    print(json.dumps(reply))
    return 0 if reply.get("ok") and reply.get("gpu") else 1


if __name__ == "__main__":
    sys.exit(main())
