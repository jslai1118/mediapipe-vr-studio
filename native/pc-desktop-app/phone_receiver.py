"""
v2.0 Multi-Node Zero-Firewall Phone Hub (`PhoneMultiNodeHub`):
  - Simultaneously manages Galaxy S20 FE (Headset HMD Hands) + Galaxy A54 (Desk Base Station Pose)
    without them ever overwriting each other!
  - Zero-Firewall Discovery + Reverse-Connect:
      1. Every 1.2s, PC sends outbound UDP `MPVR_PC_SCAN` from an ephemeral socket to:
         - All Default Gateways (finds A54 hotspot phone itself immediately!)
         - All Directed Subnet Broadcasts + dynamic ARP peers (finds S20 FE on A54 hotspot!)
         - Any manually specified phone IPs.
      2. Phones reply `MPVR_NODE_READY|...` back through the outbound UDP firewall pinhole.
      3. PC connects OUTBOUND via full-duplex `MPV2` TCP to `phone_ip:8770`, completely bypassing
         Windows Public Network inbound firewall on hotspots!
  - Full-duplex `MPV2` binary framing carries:
      - HELLO metadata (node_id, model, mount, compute_mode, lens_desc, fov_diag)
      - Compact LANDMARKS JSON (HMD hands or Desk 33-point full-body pose + world 3D)
      - VIDEO JPEG frames (PC-Offload mode -> runs Hand-only for HMD or Pose-only for Desk!)
      - PC -> Phone CONTROL JSON (per-node compute mode switch, flip_h, RTT ping, and TTS/Beep/Vibrate feedback!)
  - Retains full backwards compatibility with legacy inbound TCP :8768 (`MPVF` & `MPV2`) and UDP :8767.
"""

from collections import deque
from dataclasses import dataclass, field
import json
import socket
import struct
import threading
import time
from typing import Deque, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from math_kinematics import CameraObservation, Landmark2D, Vec3
from pc_vision import PCVisionHub
from steamvr_manager import LocalNetworkInfo, get_local_network_info

PHONE_UDP_PORT = 8767
PHONE_TCP_VIDEO_PORT = 8768
PHONE_CTRL_UDP_PORT = 8769
PHONE_DEFAULT_NODE_TCP_PORT = 8770

MPVF_MAGIC = b"MPVF"
MPVF_HEADER_FMT = "<4sBBBBfII"  # 20 bytes legacy video framing
MPVF_HEADER_SIZE = struct.calcsize(MPVF_HEADER_FMT)

MPV2_MAGIC = b"MPV2"
MPV2_HEADER_FMT = "<4sBBHI"  # magic, msg_type, flags, reserved, payload_len (12 bytes)
MPV2_HEADER_SIZE = struct.calcsize(MPV2_HEADER_FMT)
MPV2_VIDEO_SUB_FMT = "<BBBBfII"  # role, mount, rot, flags, fov, seq, phone_ts_low32 (16 bytes)
MPV2_VIDEO_SUB_SIZE = struct.calcsize(MPV2_VIDEO_SUB_FMT)

MSG_HELLO_JSON = 1
MSG_LANDMARKS_JSON = 2
MSG_VIDEO_JPEG = 3
MSG_CONTROL_JSON = 4
MSG_PONG_JSON = 5


def _recv_exact(conn: socket.socket, n: int) -> Optional[bytes]:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


@dataclass
class PhoneNodeSnapshot:
    node_id: str
    ip: str
    tcp_port: int
    model: str
    mount: str  # 'headset' | 'desk'
    compute_mode: str  # 'phone_edge' | 'pc_offload'
    lens_desc: str
    fov_diag: float
    version: str
    connected: bool
    is_reverse: bool
    fps: int
    kbps: float
    rtt_ms: float
    flip_h: bool
    detected_summary: str


@dataclass
class _PhoneNode:
    node_id: str
    ip: str
    tcp_port: int = PHONE_DEFAULT_NODE_TCP_PORT
    model: str = "Android"
    mount: str = "headset"  # 'headset' | 'desk'
    compute_mode: str = "pc_offload"
    lens_desc: str = "-"
    fov_diag: float = 120.0
    version: str = ""
    connected: bool = False
    is_reverse: bool = True
    fps: int = 0
    kbps: float = 0.0
    rtt_ms: float = 18.0
    flip_h: bool = False
    last_rx_t: float = 0.0
    detected_summary: str = "-"
    conn: Optional[socket.socket] = None
    send_lock: threading.Lock = field(default_factory=threading.Lock)
    latest_rgb: Optional[np.ndarray] = None
    latest_rgb_by_role: Dict[str, np.ndarray] = field(default_factory=dict)
    latest_role: str = "phone_ultrawide"
    observations: Dict[str, CameraObservation] = field(default_factory=dict)
    obs_ring: Deque[CameraObservation] = field(default_factory=lambda: deque(maxlen=16))


class PhoneMultiNodeHub:
    def __init__(self, vision_hub: PCVisionHub) -> None:
        self.vision_hub = vision_hub
        self._stop = threading.Event()
        self._lock = threading.Lock()

        self._nodes: Dict[str, _PhoneNode] = {}
        self._connecting_ips: Set[str] = set()
        self._manual_targets: Set[Tuple[str, int]] = set()
        self.local_net = LocalNetworkInfo()
        self.bind_errors: List[str] = []

        # Global mirror / swap overrides from PC UI
        self.flip_hmd_h: bool = False
        self.flip_desk_h: bool = False
        self.swap_hands: bool = False

        # Backwards-compat properties for quick UI badges
        self._udp_sock: Optional[socket.socket] = None
        self._tcp_sock: Optional[socket.socket] = None
        self._threads: List[threading.Thread] = []

    # Backwards-compat attribute aliases
    @property
    def flip_phone_h(self) -> bool:
        return self.flip_hmd_h

    @flip_phone_h.setter
    def flip_phone_h(self, val: bool) -> None:
        self.flip_hmd_h = val

    def start(self) -> None:
        self._stop.clear()
        self.bind_errors.clear()
        self.local_net = get_local_network_info()
        threads = [
            threading.Thread(target=self._scan_loop, daemon=True, name="MPVR-ZeroFW-Scan"),
            threading.Thread(target=self._ping_loop, daemon=True, name="MPVR-RTT-Ping"),
            threading.Thread(target=self._udp_legacy_loop, daemon=True, name="PhoneUDP8767"),
            threading.Thread(target=self._tcp_inbound_loop, daemon=True, name="PhoneTCP8768"),
        ]
        for t in threads:
            t.start()
        self._threads = threads

    def stop(self) -> None:
        self._stop.set()
        for s in (self._udp_sock, self._tcp_sock):
            try:
                if s:
                    s.close()
            except Exception:
                pass
        with self._lock:
            for node in self._nodes.values():
                if node.conn:
                    try:
                        node.conn.close()
                    except Exception:
                        pass
                    node.conn = None
                    node.connected = False
        for t in self._threads:
            t.join(timeout=1.0)
        self._threads.clear()

    def connect_manual_phone(self, ip: str, port: int = PHONE_DEFAULT_NODE_TCP_PORT) -> None:
        ip = ip.strip()
        if not ip:
            return
        with self._lock:
            self._manual_targets.add((ip, port))
        self._maybe_spawn_outbound(ip, port, hint_node_id=None, hint_mount=None)

    def send_node_command(self, node_id: str, payload: dict) -> bool:
        with self._lock:
            node = self._nodes.get(node_id)
            if not node or not node.connected or node.conn is None:
                return False
            conn = node.conn
            slock = node.send_lock
        return self._send_mpv2_frame(conn, slock, MSG_CONTROL_JSON, json.dumps(payload, ensure_ascii=False).encode("utf-8"))

    def push_compute_mode_for_mount(self, mount: str, mode: str) -> int:
        """Switch compute mode (`pc_offload` | `phone_edge`) for all connected phones with matching mount ('headset'|'desk'|'all')."""
        sent = 0
        with self._lock:
            targets = [
                n.node_id for n in self._nodes.values()
                if n.connected and (mount == "all" or n.mount == mount)
            ]
        for nid in targets:
            if self.send_node_command(nid, {"cmd": "set_mode", "mode": mode}):
                sent += 1
        return sent

    def push_compute_mode_to_phone(self, mode: str) -> bool:
        """Backwards-compat helper: switches headset phone (or any connected phone)."""
        return self.push_compute_mode_for_mount("headset", mode) > 0 or self.push_compute_mode_for_mount("all", mode) > 0

    def push_feedback(
        self,
        tone: str = "",
        tts: str = "",
        vibrate_ms: Optional[int] = None,
        vibrate_pattern: Optional[List[int]] = None,
        flash_color: str = "",
        target: str = "headset",  # 'headset' | 'desk' | 'all'
    ) -> int:
        """Push audio beep + zh-TW TTS + forehead vibration pulse to connected phones (for speakerless PCs like AG32C)."""
        cmd: dict = {"cmd": "feedback"}
        if tone:
            cmd["tone"] = tone
        if tts:
            cmd["tts"] = tts
        if vibrate_pattern:
            cmd["vibrate_pattern"] = vibrate_pattern
        elif vibrate_ms is not None:
            cmd["vibrate_ms"] = int(vibrate_ms)
        if flash_color:
            cmd["flash_color"] = flash_color

        with self._lock:
            matched = [
                n.node_id for n in self._nodes.values()
                if n.connected and (target == "all" or n.mount == target)
            ]
            # If user asked for 'headset' feedback but only a desk phone is connected, fall back to all connected phones!
            if not matched and target == "headset":
                matched = [n.node_id for n in self._nodes.values() if n.connected]

        sent = 0
        for nid in matched:
            if self.send_node_command(nid, cmd):
                sent += 1
        return sent

    def get_nodes_snapshot(self) -> List[PhoneNodeSnapshot]:
        now = time.monotonic()
        out: List[PhoneNodeSnapshot] = []
        with self._lock:
            for n in self._nodes.values():
                stale = (now - n.last_rx_t) > 3.5 and not n.connected
                if stale and (now - n.last_rx_t) > 30.0:
                    continue
                out.append(PhoneNodeSnapshot(
                    node_id=n.node_id,
                    ip=n.ip,
                    tcp_port=n.tcp_port,
                    model=n.model,
                    mount=n.mount,
                    compute_mode=n.compute_mode,
                    lens_desc=n.lens_desc,
                    fov_diag=n.fov_diag,
                    version=n.version,
                    connected=n.connected or ((now - n.last_rx_t) < 2.5),
                    is_reverse=n.is_reverse,
                    fps=n.fps if (now - n.last_rx_t) < 2.5 else 0,
                    kbps=n.kbps if (now - n.last_rx_t) < 2.5 else 0.0,
                    rtt_ms=n.rtt_ms,
                    flip_h=n.flip_h,
                    detected_summary=n.detected_summary,
                ))
        out.sort(key=lambda x: (0 if x.mount == "headset" else 1, not x.connected, x.node_id))
        return out

    def get_fresh_observations(self, max_age_ms: float = 320.0) -> Dict[str, CameraObservation]:
        """
        Return merged observations keyed cleanly without collision:
          - Headset phone (S20 FE) -> 'phone_ultrawide' / 'phone_main' (mount='headset')
          - Desk phone (A54)       -> 'desk_phone' (mount='desk')
        """
        now_ms = time.monotonic() * 1000.0
        out: Dict[str, CameraObservation] = {}
        with self._lock:
            for n in self._nodes.values():
                for role_key, obs in n.observations.items():
                    if (now_ms - obs.timestamp_ms) > max_age_ms:
                        continue
                    if n.mount == "desk" or obs.mount == "desk":
                        out["desk_phone"] = obs
                    else:
                        out[role_key] = obs
        return out

    def get_desk_ring_snapshot(self) -> List[CameraObservation]:
        with self._lock:
            for n in self._nodes.values():
                if n.mount == "desk" and n.obs_ring:
                    return list(n.obs_ring)
        return []

    def get_latest_rgb_for_mount(self, mount: str) -> Tuple[Optional[np.ndarray], Optional[str]]:
        with self._lock:
            for n in self._nodes.values():
                if n.mount == mount and n.latest_rgb is not None:
                    return n.latest_rgb, n.node_id
        return None, None

    def get_rgb_by_role(self, role: str) -> Tuple[Optional[np.ndarray], Optional[str]]:
        with self._lock:
            for n in self._nodes.values():
                rgb = n.latest_rgb_by_role.get(role)
                if rgb is not None:
                    return rgb, n.node_id
        return None, None

    def get_latest_phone_rgb(self) -> Optional[np.ndarray]:
        rgb, _ = self.get_latest_rgb_for_mount("headset")
        if rgb is not None:
            return rgb
        rgb2, _ = self.get_latest_rgb_for_mount("desk")
        return rgb2

    def has_connected_mount(self, mount: str) -> bool:
        now = time.monotonic()
        with self._lock:
            return any(
                n.mount == mount and (n.connected or (now - n.last_rx_t) < 2.5)
                for n in self._nodes.values()
            )

    # -------------------- Zero-Firewall Active Scanner & Outbound Reverse-Connect --------------------

    def _scan_loop(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            sock.bind(("0.0.0.0", 0))  # Ephemeral outbound port -> stateful firewall allows replies!
            sock.settimeout(0.25)
        except OSError:
            sock.close()
            return

        last_net_refresh = 0.0
        last_scan_send = 0.0
        probe_bytes = f"MPVR_PC_SCAN:{PHONE_TCP_VIDEO_PORT}:{PHONE_UDP_PORT}".encode("utf-8")

        try:
            while not self._stop.is_set():
                now = time.monotonic()
                if now - last_net_refresh >= 4.0:
                    self.local_net = get_local_network_info()
                    last_net_refresh = now

                if now - last_scan_send >= 1.2:
                    last_scan_send = now
                    targets: List[str] = []
                    seen: Set[str] = set()
                    # Priority order: Default Gateways (A54 hotspot!), ARP peers (S20 FE!), directed broadcasts, global broadcast
                    for ip in (
                        self.local_net.gateways
                        + self.local_net.arp_peers
                        + self.local_net.broadcasts
                        + ["255.255.255.255"]
                    ):
                        if ip and ip not in seen:
                            seen.add(ip)
                            targets.append(ip)
                    with self._lock:
                        for mip, _mport in self._manual_targets:
                            if mip not in seen:
                                seen.add(mip)
                                targets.append(mip)
                        manual_copy = list(self._manual_targets)

                    for t_ip in targets:
                        try:
                            sock.sendto(probe_bytes, (t_ip, PHONE_CTRL_UDP_PORT))
                        except Exception:
                            pass

                    # Also retry manual phone targets directly over TCP if not yet connected
                    for mip, mport in manual_copy:
                        self._maybe_spawn_outbound(mip, mport, None, None)

                # Drain all replies arriving during this window
                deadline = time.monotonic() + 0.35
                while not self._stop.is_set() and time.monotonic() < deadline:
                    try:
                        data, addr = sock.recvfrom(512)
                    except socket.timeout:
                        break
                    except OSError:
                        break
                    msg = data.decode("utf-8", errors="ignore").strip()
                    if msg.startswith("MPVR_NODE_READY|"):
                        parts = msg.split("|")
                        nid = parts[1] if len(parts) > 1 else f"PHONE-{addr[0]}"
                        mount = parts[2] if len(parts) > 2 else "headset"
                        tcp_port = int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else PHONE_DEFAULT_NODE_TCP_PORT
                        self._maybe_spawn_outbound(addr[0], tcp_port, hint_node_id=nid, hint_mount=mount)
        finally:
            try:
                sock.close()
            except Exception:
                pass

    def _maybe_spawn_outbound(
        self, ip: str, tcp_port: int, hint_node_id: Optional[str], hint_mount: Optional[str]
    ) -> None:
        with self._lock:
            if ip in self._connecting_ips:
                return
            for n in self._nodes.values():
                if n.ip == ip and n.connected:
                    return
                if hint_node_id and n.node_id == hint_node_id and n.connected:
                    return
            self._connecting_ips.add(ip)

        threading.Thread(
            target=self._connect_outbound_worker,
            args=(ip, tcp_port, hint_node_id, hint_mount),
            daemon=True,
            name=f"MPVR-Out-{ip}",
        ).start()

    def _connect_outbound_worker(
        self, ip: str, tcp_port: int, hint_node_id: Optional[str], hint_mount: Optional[str]
    ) -> None:
        conn: Optional[socket.socket] = None
        try:
            conn = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.settimeout(1.8)
            conn.connect((ip, tcp_port))
        except Exception:
            if conn:
                try:
                    conn.close()
                except Exception:
                    pass
            with self._lock:
                self._connecting_ips.discard(ip)
            return

        with self._lock:
            self._connecting_ips.discard(ip)
        self._handle_mpv2_connection(conn, ip, tcp_port, is_reverse=True, hint_node_id=hint_node_id, hint_mount=hint_mount)

    def _ping_loop(self) -> None:
        while not self._stop.is_set():
            time.sleep(2.0)
            if self._stop.is_set():
                break
            now_ms = time.monotonic() * 1000.0
            with self._lock:
                nids = [n.node_id for n in self._nodes.values() if n.connected]
            for nid in nids:
                self.send_node_command(nid, {"cmd": "ping", "pc_ms": now_ms})

    # -------------------- Full-Duplex MPV2 TCP Stream Handler --------------------

    @staticmethod
    def _send_mpv2_frame(conn: socket.socket, slock: threading.Lock, msg_type: int, payload: bytes) -> bool:
        hdr = struct.pack(MPV2_HEADER_FMT, MPV2_MAGIC, msg_type, 0, 0, len(payload))
        try:
            with slock:
                conn.sendall(hdr + payload)
            return True
        except Exception:
            return False

    def _get_or_create_node(self, node_id: str, ip: str, tcp_port: int, is_reverse: bool, mount: str) -> _PhoneNode:
        with self._lock:
            node = self._nodes.get(node_id)
            if node is None:
                # Re-use existing entry for same IP if previously created with placeholder ID
                for k, existing in list(self._nodes.items()):
                    if existing.ip == ip and k.startswith("PHONE-"):
                        del self._nodes[k]
                        existing.node_id = node_id
                        self._nodes[node_id] = existing
                        node = existing
                        break
            if node is None:
                node = _PhoneNode(node_id=node_id, ip=ip, tcp_port=tcp_port, mount=mount, is_reverse=is_reverse)
                self._nodes[node_id] = node
            node.ip = ip
            node.tcp_port = tcp_port
            node.is_reverse = is_reverse
            return node

    def _handle_mpv2_connection(
        self,
        conn: socket.socket,
        ip: str,
        tcp_port: int,
        is_reverse: bool,
        hint_node_id: Optional[str] = None,
        hint_mount: Optional[str] = None,
        prefetched_magic: Optional[bytes] = None,
    ) -> None:
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.settimeout(5.0)

        node_id = hint_node_id or f"PHONE-{ip}"
        node = self._get_or_create_node(node_id, ip, tcp_port, is_reverse, hint_mount or "headset")
        with self._lock:
            if node.conn and node.conn is not conn:
                try:
                    node.conn.close()
                except Exception:
                    pass
            node.conn = conn
            node.connected = True
            node.last_rx_t = time.monotonic()

        bytes_win = 0
        frames_win = 0
        t0 = time.monotonic()
        fps = 30

        try:
            first_magic = prefetched_magic
            while not self._stop.is_set():
                if first_magic is not None:
                    rest = _recv_exact(conn, MPV2_HEADER_SIZE - 4)
                    if not rest:
                        break
                    hdr = first_magic + rest
                    first_magic = None
                else:
                    try:
                        hdr = _recv_exact(conn, MPV2_HEADER_SIZE)
                    except socket.timeout:
                        continue
                    if not hdr:
                        break

                magic, msg_type, _flags, _res, payload_len = struct.unpack(MPV2_HEADER_FMT, hdr)
                if magic != MPV2_MAGIC or payload_len > 2_500_000:
                    break
                payload = _recv_exact(conn, payload_len) if payload_len > 0 else b""
                if payload is None:
                    break

                now = time.monotonic()
                bytes_win += MPV2_HEADER_SIZE + payload_len

                if msg_type == MSG_HELLO_JSON:
                    try:
                        j = json.loads(payload.decode("utf-8"))
                        new_id = str(j.get("node_id") or node.node_id)
                        if new_id != node.node_id:
                            with self._lock:
                                if node.node_id in self._nodes and self._nodes[node.node_id] is node:
                                    del self._nodes[node.node_id]
                                node.node_id = new_id
                                self._nodes[new_id] = node
                        with self._lock:
                            node.model = str(j.get("model") or node.model)
                            node.mount = "desk" if j.get("mount") == "desk" else "headset"
                            node.compute_mode = str(j.get("compute_mode") or node.compute_mode)
                            node.lens_desc = str(j.get("lens_desc") or node.lens_desc)
                            node.fov_diag = float(j.get("fov_diag") or node.fov_diag)
                            node.version = str(j.get("version") or "")
                            node.flip_h = bool(j.get("flip_h", False))
                            node.last_rx_t = now
                    except Exception:
                        pass

                elif msg_type == MSG_PONG_JSON:
                    try:
                        j = json.loads(payload.decode("utf-8"))
                        sent_ms = float(j.get("pc_ms", 0.0))
                        if sent_ms > 0.0:
                            rtt = max(1.0, min(300.0, (now * 1000.0) - sent_ms))
                            with self._lock:
                                node.rtt_ms = node.rtt_ms * 0.7 + rtt * 0.3
                    except Exception:
                        pass

                elif msg_type == MSG_LANDMARKS_JSON:
                    obs = self._parse_landmarks_payload(payload, node, now)
                    if obs is not None:
                        frames_win += 1
                        self._store_node_obs(node, obs, None, now)

                elif msg_type == MSG_VIDEO_JPEG:
                    if len(payload) <= MPV2_VIDEO_SUB_SIZE:
                        continue
                    role_id, mount_id, rot_code, flags, fov_diag, _seq, _pts = struct.unpack_from(MPV2_VIDEO_SUB_FMT, payload, 0)
                    jpeg_bytes = payload[MPV2_VIDEO_SUB_SIZE:]
                    obs, rgb = self._decode_and_infer_video(node, role_id, mount_id, rot_code, flags, fov_diag, jpeg_bytes, fps, now)
                    if rgb is not None:
                        frames_win += 1
                        self._store_node_obs(node, obs, rgb, now)

                if now - t0 >= 1.0:
                    dt = max(0.01, now - t0)
                    fps = max(1, int(frames_win / dt)) if frames_win > 0 else 0
                    with self._lock:
                        node.fps = fps
                        node.kbps = (bytes_win / 1024.0) / dt
                    bytes_win = 0
                    frames_win = 0
                    t0 = now
        except Exception:
            pass
        finally:
            with self._lock:
                if node.conn is conn:
                    node.conn = None
                    node.connected = False
            try:
                conn.close()
            except Exception:
                pass

    def _parse_landmarks_payload(self, raw_bytes: bytes, node: _PhoneNode, now_s: float) -> Optional[CameraObservation]:
        try:
            payload = json.loads(raw_bytes.decode("utf-8"))
        except Exception:
            return None

        mount = "desk" if payload.get("mount") == "desk" else "headset"
        role = str(payload.get("role") or ("desk_phone" if mount == "desk" else "phone_ultrawide"))
        if mount == "desk":
            role = "desk_phone"
        fov = float(payload.get("fovDiagDeg", 123.0 if mount == "desk" else 120.0))

        def parse_2d(arr) -> Optional[List[Landmark2D]]:
            if not isinstance(arr, list):
                return None
            res = []
            for it in arr:
                if isinstance(it, list) and len(it) >= 2:
                    res.append(Landmark2D(float(it[0]), float(it[1]), float(it[2]) if len(it) > 2 else 0.0, float(it[3]) if len(it) > 3 else 0.96))
                elif isinstance(it, dict):
                    res.append(Landmark2D(float(it.get("u", 0)), float(it.get("v", 0)), float(it.get("zRel", 0)), float(it.get("visibility", 0.96))))
            return res

        def parse_w3d(arr) -> Optional[List[Vec3]]:
            if not isinstance(arr, list):
                return None
            res: List[Vec3] = []
            for it in arr:
                if isinstance(it, list) and len(it) >= 3:
                    x, y, z = float(it[0]), float(it[1]), float(it[2])
                elif isinstance(it, dict):
                    x, y, z = float(it.get("x", 0)), float(it.get("y", 0)), float(it.get("z", 0))
                else:
                    continue
                res.append((x, -y, -z) if mount == "headset" else (-x, -y, z))
            return res

        p2d = parse_2d(payload.get("pose2D"))
        pw3d = parse_w3d(payload.get("poseWorld3D"))
        l2d = parse_2d(payload.get("leftHand2D"))
        lw3d = parse_w3d(payload.get("leftHandWorld3D"))
        r2d = parse_2d(payload.get("rightHand2D"))
        rw3d = parse_w3d(payload.get("rightHandWorld3D"))

        extra_flip = self.flip_desk_h if mount == "desk" else self.flip_hmd_h
        if extra_flip:
            def mirror_2d(arr: Optional[List[Landmark2D]]) -> Optional[List[Landmark2D]]:
                return [Landmark2D(1.0 - lm.u, lm.v, lm.z_rel, lm.visibility) for lm in arr] if arr else None
            def mirror_3d(arr: Optional[List[Vec3]]) -> Optional[List[Vec3]]:
                return [(-v[0], v[1], v[2]) for v in arr] if arr else None
            p2d = mirror_2d(p2d)
            pw3d = mirror_3d(pw3d)
            l2d, r2d = mirror_2d(r2d), mirror_2d(l2d)
            lw3d, rw3d = mirror_3d(rw3d), mirror_3d(lw3d)

        if self.swap_hands:
            l2d, r2d = r2d, l2d
            lw3d, rw3d = rw3d, lw3d

        aligned_ts_ms = (now_s * 1000.0) - (node.rtt_ms * 0.5) - 14.0
        with self._lock:
            node.mount = mount
            node.compute_mode = "phone_edge"
            if mount == "desk":
                node.detected_summary = "全身偵測中" if p2d else "等待入鏡"
            else:
                hc = (1 if l2d else 0) + (1 if r2d else 0)
                node.detected_summary = f"偵測 {hc} 手"

        return CameraObservation(
            role=role,
            timestamp_ms=aligned_ts_ms,
            fps=int(payload.get("fps", 30)),
            mount=mount,
            fov_diag_deg=fov,
            aspect=16.0 / 9.0,
            node_id=node.node_id,
            pose_2d=p2d,
            pose_world_3d=pw3d,
            left_hand_2d=l2d,
            left_hand_world_3d=lw3d,
            right_hand_2d=r2d,
            right_hand_world_3d=rw3d,
        )

    def _decode_and_infer_video(
        self,
        node: _PhoneNode,
        role_id: int,
        mount_id: int,
        rot_code: int,
        flags: int,
        fov_diag: float,
        jpeg_bytes: bytes,
        fps: int,
        now_s: float,
    ) -> Tuple[Optional[CameraObservation], Optional[np.ndarray]]:
        mount = "desk" if mount_id == 1 else "headset"
        role = "desk_phone" if mount == "desk" else ("phone_main" if role_id == 1 else "phone_ultrawide")
        extra_flip = self.flip_desk_h if mount == "desk" else self.flip_hmd_h
        swap_handed = bool(flags & 1) ^ self.swap_hands
        flip_h = bool(flags & 2) ^ extra_flip

        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return None, None

        if rot_code == 1:
            bgr = cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
        elif rot_code == 2:
            bgr = cv2.rotate(bgr, cv2.ROTATE_180)
        elif rot_code == 3:
            bgr = cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
        if flip_h:
            bgr = cv2.flip(bgr, 1)

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # Role-strict PC inference: Desk A54 runs Pose-only (saves 50% PC CPU!), HMD runs Hand-only!
        run_pose = (mount == "desk")
        run_hands = (mount == "headset")
        det_key = f"{node.node_id}:{role}"
        det = self.vision_hub.get_detector(det_key, with_hands=run_hands, with_pose=run_pose)
        obs = None
        aligned_ts_ms = (now_s * 1000.0) - (node.rtt_ms * 0.5) - 18.0
        if det is not None:
            obs = det.detect_rgb(
                rgb,
                role=role,
                mount=mount,
                fov_diag_deg=fov_diag if 30.0 <= fov_diag <= 160.0 else (123.0 if mount == "desk" else 120.0),
                fps=max(1, fps),
                run_hands=run_hands,
                run_pose=run_pose,
                swap_handedness=swap_handed,
                node_id=node.node_id,
                aligned_ts_ms=aligned_ts_ms,
            )

        with self._lock:
            node.mount = mount
            node.compute_mode = "pc_offload"
            if obs is not None:
                if mount == "desk":
                    node.detected_summary = "全身偵測中" if obs.pose_2d else "等待入鏡"
                else:
                    hc = (1 if obs.left_hand_2d else 0) + (1 if obs.right_hand_2d else 0)
                    node.detected_summary = f"偵測 {hc} 手"
        return obs, rgb

    def _store_node_obs(self, node: _PhoneNode, obs: Optional[CameraObservation], rgb: Optional[np.ndarray], now_s: float) -> None:
        with self._lock:
            if obs is not None:
                node.observations[obs.role] = obs
                node.obs_ring.append(obs)
                node.latest_role = obs.role
            if rgb is not None:
                node.latest_rgb = rgb
                role_key = obs.role if obs is not None else ("desk_phone" if node.mount == "desk" else node.latest_role)
                node.latest_rgb_by_role[role_key] = rgb
            node.last_rx_t = now_s

    # -------------------- Backwards-Compatible Inbound Listeners (:8768 TCP + :8767 UDP) --------------------

    def _tcp_inbound_loop(self) -> None:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            srv.bind(("0.0.0.0", PHONE_TCP_VIDEO_PORT))
            srv.listen(6)
        except OSError as exc:
            self.bind_errors.append(f"TCP :{PHONE_TCP_VIDEO_PORT} 綁定失敗 ({exc})")
            srv.close()
            return
        srv.settimeout(0.5)
        self._tcp_sock = srv

        while not self._stop.is_set():
            try:
                conn, addr = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(
                target=self._dispatch_inbound_tcp, args=(conn, addr[0]), daemon=True, name=f"PhoneIn-{addr[0]}"
            ).start()

    def _dispatch_inbound_tcp(self, conn: socket.socket, ip: str) -> None:
        conn.settimeout(3.0)
        magic = _recv_exact(conn, 4)
        if magic == MPV2_MAGIC:
            self._handle_mpv2_connection(conn, ip, PHONE_TCP_VIDEO_PORT, is_reverse=False, prefetched_magic=magic)
        elif magic == MPVF_MAGIC:
            self._handle_legacy_mpvf(conn, ip, magic)
        else:
            try:
                conn.close()
            except Exception:
                pass

    def _handle_legacy_mpvf(self, conn: socket.socket, ip: str, first_magic: bytes) -> None:
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.settimeout(3.0)
        node = self._get_or_create_node(f"LEGACY-{ip}", ip, PHONE_TCP_VIDEO_PORT, is_reverse=False, mount="headset")
        with self._lock:
            node.connected = True
            node.model = "Legacy APK"
        bytes_win = 0
        frames_win = 0
        t0 = time.monotonic()
        fps = 30
        try:
            pending_magic: Optional[bytes] = first_magic
            while not self._stop.is_set():
                if pending_magic is not None:
                    rest = _recv_exact(conn, MPVF_HEADER_SIZE - 4)
                    if not rest:
                        break
                    hdr = pending_magic + rest
                    pending_magic = None
                else:
                    hdr = _recv_exact(conn, MPVF_HEADER_SIZE)
                    if not hdr:
                        break
                magic, role_id, mount_id, rot_code, flags, fov_diag, _seq, jpeg_len = struct.unpack(MPVF_HEADER_FMT, hdr)
                if magic != MPVF_MAGIC or jpeg_len == 0 or jpeg_len > 2_000_000:
                    break
                jpeg_bytes = _recv_exact(conn, jpeg_len)
                if not jpeg_bytes:
                    break
                now = time.monotonic()
                obs, rgb = self._decode_and_infer_video(node, role_id, mount_id, rot_code, flags, fov_diag, jpeg_bytes, fps, now)
                if rgb is not None:
                    self._store_node_obs(node, obs, rgb, now)
                    frames_win += 1
                    bytes_win += MPVF_HEADER_SIZE + jpeg_len
                if now - t0 >= 1.0:
                    dt = max(0.01, now - t0)
                    fps = max(1, int(frames_win / dt))
                    with self._lock:
                        node.fps = fps
                        node.kbps = (bytes_win / 1024.0) / dt
                    frames_win = 0
                    bytes_win = 0
                    t0 = now
        except Exception:
            pass
        finally:
            with self._lock:
                node.connected = False
            try:
                conn.close()
            except Exception:
                pass

    def _udp_legacy_loop(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("0.0.0.0", PHONE_UDP_PORT))
        except OSError as exc:
            self.bind_errors.append(f"UDP :{PHONE_UDP_PORT} 綁定失敗 ({exc})")
            sock.close()
            return
        sock.settimeout(0.5)
        self._udp_sock = sock

        while not self._stop.is_set():
            try:
                data, addr = sock.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                break

            if data.startswith(b"MPVR_DISCOVER"):
                try:
                    sock.sendto(f"MPVR_HERE:{PHONE_UDP_PORT}:{PHONE_TCP_VIDEO_PORT}".encode("utf-8"), addr)
                except Exception:
                    pass
                continue

            now = time.monotonic()
            node = self._get_or_create_node(f"UDP-{addr[0]}", addr[0], PHONE_UDP_PORT, is_reverse=False, mount="headset")
            obs = self._parse_landmarks_payload(data, node, now)
            if obs is not None:
                self._store_node_obs(node, obs, None, now)


# Backwards-compat class alias
PhoneDualModeReceiver = PhoneMultiNodeHub
