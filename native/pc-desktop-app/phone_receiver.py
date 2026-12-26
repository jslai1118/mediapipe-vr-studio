"""
Dual-mode Phone Receiver for the native Windows Desktop App:
  1. UDP :8767 — receives phone-computed MediaPipe landmarks (`phone_edge` mode)
                 AND answers Android's `MPVR_DISCOVER` auto-discovery broadcast.
  2. TCP :8768 — receives raw JPEG camera frames (`MPVF` binary framing) in `pc_offload` mode,
                 decodes with OpenCV, rotates per metadata, and runs PC-side MediaPipe!
  3. UDP :8769 (outbound to phone) — pushes live compute-mode switch (`pc_offload` <-> `phone_edge`)
                 so the user can flip compute side from either PC or Android.
"""

import json
import socket
import struct
import threading
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from math_kinematics import CameraObservation, Landmark2D, Vec3
from pc_vision import PCVisionHub

PHONE_UDP_PORT = 8767
PHONE_TCP_VIDEO_PORT = 8768
PHONE_CTRL_UDP_PORT = 8769

MPVF_MAGIC = b"MPVF"
MPVF_HEADER_FMT = "<4sBBBBfII"  # magic, role, mount, rotCode, flags, fovDiag, seq, jpegLen
MPVF_HEADER_SIZE = struct.calcsize(MPVF_HEADER_FMT)  # 20 bytes


def _recv_exact(conn: socket.socket, n: int) -> Optional[bytes]:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


class PhoneDualModeReceiver:
    def __init__(self, vision_hub: PCVisionHub) -> None:
        self.vision_hub = vision_hub
        self._stop = threading.Event()
        self._lock = threading.Lock()

        self._observations: Dict[str, CameraObservation] = {}
        self.latest_phone_rgb: Optional[np.ndarray] = None
        self.latest_phone_role: str = ""
        self.phone_ip: Optional[str] = None
        self.active_phone_mode: str = "未連線"  # '手機端算' | '電腦端算 (影像串流)' | '未連線'
        self.phone_fps: int = 0
        self.phone_kbps: float = 0.0
        self._last_rx_t: float = 0.0
        self.flip_phone_h: bool = False
        self.swap_hands: bool = False

        self._udp_sock: Optional[socket.socket] = None
        self._tcp_sock: Optional[socket.socket] = None
        self._threads: List[threading.Thread] = []

    def start(self) -> None:
        self._stop.clear()
        t1 = threading.Thread(target=self._udp_loop, daemon=True, name="PhoneUDP8767")
        t2 = threading.Thread(target=self._tcp_accept_loop, daemon=True, name="PhoneTCP8768")
        t1.start()
        t2.start()
        self._threads = [t1, t2]

    def stop(self) -> None:
        self._stop.set()
        for s in (self._udp_sock, self._tcp_sock):
            try:
                if s:
                    s.close()
            except Exception:
                pass
        for t in self._threads:
            t.join(timeout=1.0)
        self._threads.clear()

    def push_compute_mode_to_phone(self, mode: str) -> bool:
        """Send live compute-mode switch (`pc_offload` or `phone_edge`) to the connected Android app."""
        ip = self.phone_ip
        if not ip:
            return False
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                msg = f"SET_MODE:{mode}".encode("utf-8")
                s.sendto(msg, (ip, PHONE_CTRL_UDP_PORT))
            return True
        except Exception:
            return False

    def get_fresh_observations(self, max_age_ms: float = 300.0) -> Dict[str, CameraObservation]:
        now_ms = time.monotonic() * 1000.0
        with self._lock:
            out = {k: v for k, v in self._observations.items() if (now_ms - v.timestamp_ms) < max_age_ms}
            if time.monotonic() - self._last_rx_t > 2.0:
                self.active_phone_mode = "未連線"
                self.phone_fps = 0
                self.phone_kbps = 0.0
            return out

    def get_latest_phone_rgb(self) -> Optional[np.ndarray]:
        with self._lock:
            return self.latest_phone_rgb

    # -------------------- UDP :8767 (Phone-Computed Landmarks + Auto Discovery) --------------------

    def _udp_loop(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("0.0.0.0", PHONE_UDP_PORT))
        except OSError:
            sock.close()
            return
        sock.settimeout(0.5)
        self._udp_sock = sock

        bytes_win = 0
        frames_win = 0
        t0 = time.monotonic()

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

            try:
                payload = json.loads(data.decode("utf-8"))
            except Exception:
                continue

            role = payload.get("role")
            if role not in ("phone_ultrawide", "phone_main"):
                continue

            mount = "desk" if payload.get("mount") == "desk" else "headset"
            fov = float(payload.get("fovDiagDeg", 78.0 if role == "phone_main" else 118.0))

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

            if self.flip_phone_h:
                def mirror_2d(arr: Optional[List[Landmark2D]]) -> Optional[List[Landmark2D]]:
                    return [Landmark2D(1.0 - lm.u, lm.v, lm.z_rel, lm.visibility) for lm in arr] if arr else None
                def mirror_3d(arr: Optional[List[Vec3]]) -> Optional[List[Vec3]]:
                    return [(-v[0], v[1], v[2]) for v in arr] if arr else None
                p2d = mirror_2d(p2d)
                pw3d = mirror_3d(pw3d)
                # Mirroring horizontally reflects image chirality (left <-> right)
                l2d, r2d = mirror_2d(r2d), mirror_2d(l2d)
                lw3d, rw3d = mirror_3d(rw3d), mirror_3d(lw3d)

            if self.swap_hands:
                l2d, r2d = r2d, l2d
                lw3d, rw3d = rw3d, lw3d

            obs = CameraObservation(
                role=role,
                timestamp_ms=time.monotonic() * 1000.0,
                fps=int(payload.get("fps", 30)),
                mount=mount,
                fov_diag_deg=fov,
                pose_2d=p2d,
                pose_world_3d=pw3d,
                left_hand_2d=l2d,
                left_hand_world_3d=lw3d,
                right_hand_2d=r2d,
                right_hand_world_3d=rw3d,
            )

            now = time.monotonic()
            bytes_win += len(data)
            frames_win += 1
            if now - t0 >= 1.0:
                dt = max(0.01, now - t0)
                with self._lock:
                    self.phone_fps = int(frames_win / dt)
                    self.phone_kbps = (bytes_win / 1024.0) / dt
                bytes_win = 0
                frames_win = 0
                t0 = now

            with self._lock:
                self._observations[role] = obs
                self.phone_ip = addr[0]
                self.active_phone_mode = "手機端算 (座標 UDP)"
                self._last_rx_t = now

    # -------------------- TCP :8768 (PC-Offload JPEG Camera Stream) --------------------

    def _tcp_accept_loop(self) -> None:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            srv.bind(("0.0.0.0", PHONE_TCP_VIDEO_PORT))
            srv.listen(4)
        except OSError:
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
                target=self._handle_video_client, args=(conn, addr[0]), daemon=True, name="PhoneVideoRx"
            ).start()

    def _handle_video_client(self, conn: socket.socket, ip: str) -> None:
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.settimeout(3.0)
        bytes_win = 0
        frames_win = 0
        t0 = time.monotonic()
        fps = 30

        try:
            while not self._stop.is_set():
                hdr = _recv_exact(conn, MPVF_HEADER_SIZE)
                if not hdr:
                    break
                magic, role_id, mount_id, rot_code, flags, fov_diag, _seq, jpeg_len = struct.unpack(MPVF_HEADER_FMT, hdr)
                if magic != MPVF_MAGIC or jpeg_len == 0 or jpeg_len > 2_000_000:
                    break
                jpeg_bytes = _recv_exact(conn, jpeg_len)
                if not jpeg_bytes:
                    break

                role = "phone_main" if role_id == 1 else "phone_ultrawide"
                mount = "desk" if mount_id == 1 else "headset"
                swap_handed = bool(flags & 1) ^ self.swap_hands
                flip_h = bool(flags & 2) ^ self.flip_phone_h

                arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is None:
                    continue

                if rot_code == 1:
                    bgr = cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
                elif rot_code == 2:
                    bgr = cv2.rotate(bgr, cv2.ROTATE_180)
                elif rot_code == 3:
                    bgr = cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)

                if flip_h:
                    bgr = cv2.flip(bgr, 1)

                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                det = self.vision_hub.get_detector(role, with_pose=(mount == "desk"))
                obs = None
                if det is not None:
                    obs = det.detect_rgb(
                        rgb,
                        role=role,
                        mount=mount,
                        fov_diag_deg=fov_diag if 30.0 <= fov_diag <= 160.0 else (78.0 if role == "phone_main" else 118.0),
                        fps=fps,
                        run_pose=(mount == "desk" and role == "phone_ultrawide"),
                        swap_handedness=swap_handed,
                    )

                now = time.monotonic()
                bytes_win += MPVF_HEADER_SIZE + jpeg_len
                frames_win += 1
                if now - t0 >= 1.0:
                    dt = max(0.01, now - t0)
                    fps = max(1, int(frames_win / dt))
                    with self._lock:
                        self.phone_fps = fps
                        self.phone_kbps = (bytes_win / 1024.0) / dt
                    bytes_win = 0
                    frames_win = 0
                    t0 = now

                with self._lock:
                    if obs is not None:
                        self._observations[role] = obs
                    self.latest_phone_rgb = rgb
                    self.latest_phone_role = role
                    self.phone_ip = ip
                    self.active_phone_mode = "電腦端算 (影像 TCP)"
                    self._last_rx_t = now
        except Exception:
            pass
        finally:
            try:
                conn.close()
            except Exception:
                pass
