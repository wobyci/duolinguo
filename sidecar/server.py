"""WebSocket server of the GPU sidecar.

Run with: python -m sidecar.server

Each request is one JSON text message with a "cmd" field; each gets one JSON reply.
"""

import asyncio
import json

import torch
from websockets.asyncio.server import serve

HOST = "127.0.0.1"
PORT = 8765


def health() -> dict:
    """Report the GPU the sidecar runs on and the models it has loaded."""
    cuda_ok = torch.cuda.is_available()
    return {
        "ok": cuda_ok,
        "gpu": torch.cuda.get_device_name(0) if cuda_ok else None,
        "cuda": torch.version.cuda,
        "models": [],  # no models are loaded yet
    }


COMMANDS = {"health": health}


def handle_message(message: str | bytes) -> dict:
    """Turn one request into one reply. Bad requests get an error reply, not a disconnect."""
    try:
        request = json.loads(message)
    except ValueError:
        return {"ok": False, "error": "request is not valid JSON"}

    cmd = request.get("cmd") if isinstance(request, dict) else None
    if not isinstance(cmd, str) or cmd not in COMMANDS:
        return {"ok": False, "error": f"unknown cmd: {cmd!r}"}
    return COMMANDS[cmd]()


async def handle_client(websocket) -> None:
    async for message in websocket:
        await websocket.send(json.dumps(handle_message(message)))


async def main() -> None:
    async with serve(handle_client, HOST, PORT) as server:
        print(f"sidecar listening on ws://{HOST}:{PORT}", flush=True)
        await server.serve_forever()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
