#!/usr/bin/env python3
"""
MediaPipe VR Studio — Windows Local Shared-Memory & Trinus FreePIE Relay
=========================================================================
1. Listens on ws://127.0.0.1:8765 for 2092-byte binary VR packets from the Google AI Studio Web App.
2. Atomically writes (seqlock) into Windows Named Shared Memory `Local\\MediaPipeVRSharedState`
   for `driver_mediapipe_vr.dll` (SteamVR 31-bone VRSkeletalTracking_Full hands + 7 Vive Trackers).
3. Optionally writes Head 6DoF (X, Y, Z) into Trinus VR's `FreePIEDispatch` shared memory so a 3DoF
   phone headset gains real 6DoF positional head tracking!
4. Listens on ws://0.0.0.0:8766 (and UDP :8767) for simultaneous Phone Ultra-Wide + Phone Main 2D
   landmark streams from the Android Camera2 Dual-Cam app and forwards them to the AI Studio App.
"""

import asyncio
import json
import mmap
import os
import struct
import time
from typing import Set

import websockets
from websockets.server import WebSocketServerProtocol

PACKET_MAGIC = 0x56524D50
PACKET_VERSION = 1
PACKET_BYTE_LEN = 2092
SHM_TOTAL_BYTES = 2108  # uint32 seq + uint32 pad + float64 timestamp + 2092-byte SharedVRPacket
FLAG_TRINUS_HEAD_6DOF = 1 << 3


class SharedMemoryWriter:
    def __init__(self) -> None:
        self.seq = 0
        self.is_windows = os.name == "nt"
        if self.is_windows:
            self.shm = mmap.mmap(-1, SHM_TOTAL_BYTES, tagname="Local\\MediaPipeVRSharedState")
            try:
                # FreePIE shared memory block (4 slots * 6 floats = 96 bytes + header) for Trinus 6DoF head bridge
                self.freepie_shm = mmap.mmap(-1, 128, tagname="FreePIEDispatch")
            except Exception:
                self.freepie_shm = None
        else:
            # Linux/macOS dev fallback using anonymous memory map for protocol verification
            self.shm = mmap.mmap(-1, SHM_TOTAL_BYTES)
            self.freepie_shm = None

    def write_packet(self, raw_packet: bytes) -> bool:
        if len(raw_packet) != PACKET_BYTE_LEN:
            return False

        magic, version, _seq, flags = struct.unpack_from("<IIII", raw_packet, 0)
        if magic != PACKET_MAGIC or version != PACKET_VERSION:
            return False

        # Lock-free Seqlock: odd = writing, even = stable
        self.seq = (self.seq + 1) | 1
        struct.pack_into("<I", self.shm, 0, self.seq)

        struct.pack_into("<d", self.shm, 8, time.time())
        self.shm[16 : 16 + PACKET_BYTE_LEN] = raw_packet

        self.seq = (self.seq + 1) & ~1
        struct.pack_into("<I", self.shm, 0, self.seq)

        # Optional Trinus FreePIE Head 6DoF Position Bridge (FreePieIO[3] = Head X, Y, Z)
        if self.freepie_shm and (flags & FLAG_TRINUS_HEAD_6DOF):
            hx, hy, hz = struct.unpack_from("<fff", raw_packet, 16)
            try:
                # FreePieIO slot 3 offset (each slot: yaw, pitch, roll, x, y, z floats = 24 bytes)
                slot3_offset = 3 * 24
                struct.pack_into("<ffffff", self.freepie_shm, slot3_offset, 0.0, 0.0, 0.0, hx, hy, hz)
            except Exception:
                pass

        return True


shm_writer = SharedMemoryWriter()
ai_studio_phone_subscribers: Set[WebSocketServerProtocol] = set()


async def handle_ai_studio_bridge(ws: WebSocketServerProtocol) -> None:
    print(f"[SteamVR Relay] Google AI Studio App connected from {ws.remote_address}")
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
                        print(f"[SteamVR Relay] Writing 31-bone Hands + 7 FBT Trackers @ {hz:.1f} Hz")
                        frames = 0
                        t0 = now
    except websockets.ConnectionClosed:
        pass
    finally:
        print("[SteamVR Relay] Google AI Studio App disconnected")


async def handle_phone_dualcam_bus(ws: WebSocketServerProtocol) -> None:
    """
    Bidirectional bus on port 8766:
      - Android Camera2 Dual-Cam Sender pushes JSON frames {role: 'phone_ultrawide'|'phone_main', ...}
      - Google AI Studio App subscribes and receives them in real time for 3-view DLT triangulation.
    """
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
    print("=== MediaPipe VR Studio Local Relay ===")
    print(" -> SteamVR Binary Bridge : ws://127.0.0.1:8765 (2092-byte SharedVRPacket -> mmap)")
    print(" -> Phone Dual-Cam Bus    : ws://0.0.0.0:8766 & UDP :8767")

    loop = asyncio.get_running_loop()
    await loop.create_datagram_endpoint(PhoneUDPProtocol, local_addr=("0.0.0.0", 8767))

    async with websockets.serve(handle_ai_studio_bridge, "127.0.0.1", 8765, max_size=65536), \
               websockets.serve(handle_phone_dualcam_bus, "0.0.0.0", 8766, max_size=262144):
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
