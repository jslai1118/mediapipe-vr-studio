#!/usr/bin/env python3
"""
MediaPipe VR Studio — All-in-One Windows Local Tuning Console & SteamVR Relay
=============================================================================
1. Serves the Local Tuning Console Web UI directly at http://127.0.0.1:5173 (from ../../web-dist)
   so you can open the full 3D 31-bone tuning console locally WITHOUT needing Node.js or hitting
   Chrome HTTPS iframe Mixed-Content blocks!
2. Listens on ws://127.0.0.1:8765 for 2092-byte binary VR packets and writes them atomically into
   Windows Named Shared Memory `Local\\MediaPipeVRSharedState` for `driver_mediapipe_vr.dll`.
3. Optionally writes Head 6DoF (X, Y, Z) into Trinus VR's `FreePIEDispatch` shared memory.
4. Listens on ws://0.0.0.0:8766 (and UDP :8767) for simultaneous Phone Ultra-Wide + Phone Main 2D
   landmark streams from the Android Camera2 Dual-Cam app.
"""

import asyncio
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import mmap
import os
from pathlib import Path
import struct
import threading
import time
from typing import Set
import webbrowser

import websockets
from websockets.server import WebSocketServerProtocol

PACKET_MAGIC = 0x56524D50
PACKET_VERSION = 1
PACKET_BYTE_LEN = 2092
SHM_TOTAL_BYTES = 2108  # uint32 seq + uint32 pad + float64 timestamp + 2092-byte SharedVRPacket
FLAG_TRINUS_HEAD_6DOF = 1 << 3

WEB_PORT = 5173
BRIDGE_WS_PORT = 8765
PHONE_WS_PORT = 8766
PHONE_UDP_PORT = 8767


class QuietCORSHTTPRequestHandler(SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Private-Network", "true")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, format: str, *args) -> None:
        # Keep console clean for 60Hz VR telemetry logs
        pass


def start_local_web_console(web_dir: Path, auto_open: bool = True) -> ThreadingHTTPServer | None:
    if not (web_dir / "index.html").exists():
        print(f"[Web UI] web-dist not found at {web_dir}; run `npm run build` or `npm run dev` if needed.")
        return None

    handler = partial(QuietCORSHTTPRequestHandler, directory=str(web_dir))
    try:
        httpd = ThreadingHTTPServer(("127.0.0.1", WEB_PORT), handler)
    except OSError as exc:
        print(f"[Web UI] Port {WEB_PORT} already in use ({exc}) — existing dev server will be used.")
        if auto_open and os.name == "nt":
            webbrowser.open(f"http://127.0.0.1:{WEB_PORT}")
        return None

    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{WEB_PORT}"
    print(f"[Web UI] Local Tuning Console ready at : {url}")
    if auto_open and os.name == "nt":
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    return httpd


class SharedMemoryWriter:
    def __init__(self) -> None:
        self.seq = 0
        self.is_windows = os.name == "nt"
        if self.is_windows:
            self.shm = mmap.mmap(-1, SHM_TOTAL_BYTES, tagname="Local\\MediaPipeVRSharedState")
            try:
                self.freepie_shm = mmap.mmap(-1, 128, tagname="FreePIEDispatch")
            except Exception:
                self.freepie_shm = None
        else:
            self.shm = mmap.mmap(-1, SHM_TOTAL_BYTES)
            self.freepie_shm = None

    def write_packet(self, raw_packet: bytes) -> bool:
        if len(raw_packet) != PACKET_BYTE_LEN:
            return False

        magic, version, _seq, flags = struct.unpack_from("<IIII", raw_packet, 0)
        if magic != PACKET_MAGIC or version != PACKET_VERSION:
            return False

        self.seq = (self.seq + 1) | 1
        struct.pack_into("<I", self.shm, 0, self.seq)

        struct.pack_into("<d", self.shm, 8, time.time())
        self.shm[16 : 16 + PACKET_BYTE_LEN] = raw_packet

        self.seq = (self.seq + 1) & ~1
        struct.pack_into("<I", self.shm, 0, self.seq)

        if self.freepie_shm and (flags & FLAG_TRINUS_HEAD_6DOF):
            hx, hy, hz = struct.unpack_from("<fff", raw_packet, 16)
            try:
                slot3_offset = 3 * 24
                struct.pack_into("<ffffff", self.freepie_shm, slot3_offset, 0.0, 0.0, 0.0, hx, hy, hz)
            except Exception:
                pass

        return True


shm_writer = SharedMemoryWriter()
ai_studio_phone_subscribers: Set[WebSocketServerProtocol] = set()


async def handle_ai_studio_bridge(ws: WebSocketServerProtocol) -> None:
    print(f"[SteamVR Relay] Tuning Console connected from {ws.remote_address}")
    frames = 0
    t0 = time.time()
    try:
        async for msg in ws:
            if isinstance(msg, bytes):
                if shm_writer.write_packet(msg):
                    frames += 1
                    now = time.time()
                    if now - t0 >= 5.0:
                        hz = frames / (now - t0)
                        print(f"[SteamVR Relay] Streaming 31-bone Hands + 7 FBT Trackers @ {hz:.1f} Hz")
                        frames = 0
                        t0 = now
    except websockets.ConnectionClosed:
        pass
    finally:
        print("[SteamVR Relay] Tuning Console disconnected")


async def handle_phone_dualcam_bus(ws: WebSocketServerProtocol) -> None:
    ai_studio_phone_subscribers.add(ws)
    try:
        async for msg in ws:
            if isinstance(msg, str):
                dead = []
                for sub in ai_studio_phone_subscribers:
                    if sub is not ws:
                        try:
                            await sub.send(msg)
                        except Exception:
                            dead.append(sub)
                for d in dead:
                    ai_studio_phone_subscribers.discard(d)
    except websockets.ConnectionClosed:
        pass
    finally:
        ai_studio_phone_subscribers.discard(ws)


class PhoneUDPProtocol(asyncio.DatagramProtocol):
    def datagram_received(self, data: bytes, addr) -> None:
        try:
            text = data.decode("utf-8")
            json.loads(text)
            for sub in list(ai_studio_phone_subscribers):
                asyncio.create_task(sub.send(text))
        except Exception:
            pass


async def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    web_dist = repo_root / "web-dist"

    print("=== MediaPipe VR Studio — Local Console & SteamVR Relay ===")
    start_local_web_console(web_dist, auto_open=True)
    print(f" -> SteamVR Binary Bridge : ws://127.0.0.1:{BRIDGE_WS_PORT} (2092-byte SharedVRPacket -> mmap)")
    print(f" -> Phone Dual-Cam Bus    : ws://0.0.0.0:{PHONE_WS_PORT} & UDP :{PHONE_UDP_PORT}")

    loop = asyncio.get_running_loop()
    await loop.create_datagram_endpoint(PhoneUDPProtocol, local_addr=("0.0.0.0", PHONE_UDP_PORT))

    async with websockets.serve(
        handle_ai_studio_bridge,
        "127.0.0.1",
        BRIDGE_WS_PORT,
        max_size=65536,
        origins=None,
    ), websockets.serve(
        handle_phone_dualcam_bus,
        "0.0.0.0",
        PHONE_WS_PORT,
        max_size=262144,
        origins=None,
    ):
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
