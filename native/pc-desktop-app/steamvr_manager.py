r"""
SteamVR IPC, 2-way driver heartbeat + HMD pose reader, one-click SteamVR driver installer/fixer,
and Windows LAN/Hotspot network & firewall diagnostics for v2.0 Multi-Node VR Studio.
"""

import base64
from dataclasses import dataclass, field
import ipaddress
import json
import mmap
import os
from pathlib import Path
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
from typing import List, Optional, Set, Tuple

PACKET_MAGIC = 0x56524D50
PACKET_VERSION = 1
PACKET_BYTE_LEN = 2092
SHM_TOTAL_BYTES = 2108
STATUS_MAGIC = 0x53545256
STATUS_BYTES = 64
FREEPIE_SLOTS = 4
FREEPIE_SLOT_BYTES = 28  # int32 data_id + 6 floats (yaw, pitch, roll, x, y, z)
FREEPIE_TOTAL_BYTES = FREEPIE_SLOTS * FREEPIE_SLOT_BYTES  # 112 bytes

ASCII_DRIVER_INSTALL_DIR = Path(r"C:\ProgramData\MediaPipeVR\driver\mediapipe_vr")


@dataclass
class DriverLiveStatus:
    connected: bool = False
    driver_version_str: str = "-"
    heartbeat: int = 0
    packets_applied: int = 0
    hmd_pose_valid: bool = False
    left_active: bool = False
    right_active: bool = False
    trackers_active: int = 0
    hmd_pos: Tuple[float, float, float] = (0.0, 1.5, 0.0)
    hmd_quat: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)  # [x, y, z, w]


@dataclass
class SteamVRDiagnostics:
    steam_path: Optional[str] = None
    steamvr_dir: Optional[str] = None
    vrserver_running: bool = False
    driver_registered_path: Optional[str] = None
    driver_dll_exists: bool = False
    multi_driver_enabled: bool = False
    blocked_by_safe_mode: bool = False
    driver_enabled_setting: bool = True
    log_path: str = ""


@dataclass
class LocalNetworkInfo:
    local_ips: List[str] = field(default_factory=list)
    gateways: List[str] = field(default_factory=list)
    broadcasts: List[str] = field(default_factory=list)
    arp_peers: List[str] = field(default_factory=list)


class SteamVRSharedMemoryBridge:
    def __init__(self) -> None:
        self.seq = 0
        self.freepie_data_id = 0
        self.is_windows = os.name == "nt"
        self._last_hb = 0
        self._last_hb_change_t = 0.0

        if self.is_windows:
            self.shm = mmap.mmap(-1, SHM_TOTAL_BYTES, tagname="Local\\MediaPipeVRSharedState")
            try:
                self.status_shm = mmap.mmap(-1, STATUS_BYTES, tagname="Local\\MediaPipeVRDriverStatus")
            except Exception:
                self.status_shm = None
            try:
                # Official FreePIE IO shared memory name ("FPGeneric"), 4 slots x 28 bytes
                self.freepie_shm = mmap.mmap(-1, FREEPIE_TOTAL_BYTES, tagname="FPGeneric")
            except Exception:
                self.freepie_shm = None
        else:
            self.shm = mmap.mmap(-1, SHM_TOTAL_BYTES)
            self.status_shm = None
            self.freepie_shm = mmap.mmap(-1, FREEPIE_TOTAL_BYTES)

    def write_packet(self, raw_packet: bytes) -> bool:
        if len(raw_packet) != PACKET_BYTE_LEN:
            return False
        magic, version, _seq, _flags = struct.unpack_from("<4I", raw_packet, 0)
        if magic != PACKET_MAGIC or version != PACKET_VERSION:
            return False

        self.seq = (self.seq + 1) | 1
        struct.pack_into("<I", self.shm, 0, self.seq)
        struct.pack_into("<d", self.shm, 8, time.time())
        self.shm[16 : 16 + PACKET_BYTE_LEN] = raw_packet
        self.seq = (self.seq + 1) & ~1
        struct.pack_into("<I", self.shm, 0, self.seq)
        return True

    def write_freepie_head_pos(self, dx: float, dy: float, dz: float, slot_mode: str = "both") -> bool:
        """Write relative Head 6DoF position into FreePIE IO (`FPGeneric`) for Trinus VR."""
        if not self.freepie_shm:
            return False
        self.freepie_data_id = (self.freepie_data_id + 1) & 0x7FFFFFFF
        if slot_mode == "slot0":
            slots = (0,)
        elif slot_mode == "slot1":
            slots = (1,)
        else:
            slots = (0, 1)
        try:
            for idx in slots:
                # struct freepie_io_shared_data { int32 data_id; float yaw, pitch, roll, x, y, z; }
                struct.pack_into("<i6f", self.freepie_shm, idx * FREEPIE_SLOT_BYTES, self.freepie_data_id, 0.0, 0.0, 0.0, dx, dy, dz)
            return True
        except Exception:
            return False

    def read_driver_status(self) -> DriverLiveStatus:
        if not self.status_shm:
            return DriverLiveStatus()
        try:
            vals = struct.unpack_from("<8I3f4fI", self.status_shm, 0)
            magic, ver_int, hb, applied, hmd_ok, l_act, r_act, tr_act = vals[:8]
            hmd_pos = (vals[8], vals[9], vals[10])
            hmd_quat = (vals[11], vals[12], vals[13], vals[14])
            if magic != STATUS_MAGIC:
                return DriverLiveStatus()
            now = time.time()
            if hb != self._last_hb and hb > 0:
                self._last_hb = hb
                self._last_hb_change_t = now
            alive = hb > 0 and (now - self._last_hb_change_t) < 1.5
            maj = ver_int // 10000
            mn = (ver_int % 10000) // 100
            pat = ver_int % 100
            return DriverLiveStatus(
                connected=alive,
                driver_version_str=f"v{maj}.{mn}.{pat}",
                heartbeat=hb,
                packets_applied=applied,
                hmd_pose_valid=bool(hmd_ok),
                left_active=bool(l_act),
                right_active=bool(r_act),
                trackers_active=tr_act,
                hmd_pos=hmd_pos,
                hmd_quat=hmd_quat,
            )
        except Exception:
            return DriverLiveStatus()

    def close(self) -> None:
        for m in (self.shm, self.status_shm, self.freepie_shm):
            try:
                if m:
                    m.close()
            except Exception:
                pass


# -------------------- Local Network, Hotspot Gateway & Windows Firewall Helpers --------------------

_IPV4_RE = re.compile(r"\b(\d{1,3}(?:\.\d{1,3}){3})\b")


def _is_usable_lan_ipv4(ip_str: str) -> bool:
    try:
        ip = ipaddress.IPv4Address(ip_str)
        return not (ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_unspecified)
    except Exception:
        return False


def get_local_network_info() -> LocalNetworkInfo:
    """
    Collect local IPv4s, default gateways (on a phone hotspot, the gateway IS the hotspot phone!),
    directed subnet broadcasts, and dynamic ARP neighbors (finds other phones even when AP filters broadcasts).
    Supports Traditional/Simplified Chinese and English Windows `ipconfig`.
    """
    local_ips: List[str] = []
    gateways: List[str] = []
    broadcasts: List[str] = []
    arp_peers: List[str] = []
    seen_ips: Set[str] = set()
    seen_gws: Set[str] = set()
    seen_bcasts: Set[str] = set()
    active_nets: List[ipaddress.IPv4Network] = []

    if os.name == "nt":
        try:
            out = subprocess.check_output(
                ["ipconfig"],
                creationflags=0x08000000,
                text=True,
                errors="ignore",
                timeout=3.0,
            )
            cur_ip: Optional[str] = None
            cur_mask: Optional[str] = None
            for raw_line in out.splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                low = line.lower()
                # Match IPv4 Address (EN / zh-TW / zh-CN)
                if ("ipv4" in low or "ip address" in low) and ":" in line:
                    m = _IPV4_RE.search(line.split(":", 1)[1])
                    if m and _is_usable_lan_ipv4(m.group(1)):
                        cur_ip = m.group(1)
                        cur_mask = None
                        if cur_ip not in seen_ips:
                            seen_ips.add(cur_ip)
                            local_ips.append(cur_ip)
                elif ("subnet mask" in low or "子網路遮罩" in line or "子网掩码" in line) and ":" in line:
                    m = _IPV4_RE.search(line.split(":", 1)[1])
                    if m and cur_ip:
                        cur_mask = m.group(1)
                        try:
                            net = ipaddress.IPv4Network(f"{cur_ip}/{cur_mask}", strict=False)
                            active_nets.append(net)
                            bc = str(net.broadcast_address)
                            if bc not in seen_bcasts:
                                seen_bcasts.add(bc)
                                broadcasts.append(bc)
                        except Exception:
                            pass
                elif ("default gateway" in low or "預設閘道" in line or "默认网关" in line) and ":" in line:
                    m = _IPV4_RE.search(line.split(":", 1)[1])
                    if m and _is_usable_lan_ipv4(m.group(1)):
                        gw = m.group(1)
                        if gw not in seen_gws:
                            seen_gws.add(gw)
                            gateways.append(gw)
                elif cur_ip and ":" not in line:
                    # Continuation line under Default Gateway (when IPv6 gateway is printed first)
                    m = _IPV4_RE.search(line)
                    if m and _is_usable_lan_ipv4(m.group(1)):
                        gw = m.group(1)
                        if gw not in seen_gws and gw not in seen_ips:
                            seen_gws.add(gw)
                            gateways.append(gw)
        except Exception:
            pass

        # Parse dynamic ARP neighbors on active local subnets (finds S20 FE on A54 hotspot even if broadcast is filtered!)
        try:
            arp_out = subprocess.check_output(
                ["arp", "-a"],
                creationflags=0x08000000,
                text=True,
                errors="ignore",
                timeout=2.5,
            )
            seen_peers: Set[str] = set()
            for line in arp_out.splitlines():
                m = _IPV4_RE.search(line)
                if not m:
                    continue
                ip_s = m.group(1)
                if ip_s in seen_ips or ip_s in seen_bcasts or ip_s in seen_peers or not _is_usable_lan_ipv4(ip_s):
                    continue
                ip_obj = ipaddress.IPv4Address(ip_s)
                if any(ip_obj in net for net in active_nets):
                    # Skip broadcast/network addresses
                    if any(ip_obj == net.broadcast_address or ip_obj == net.network_address for net in active_nets):
                        continue
                    seen_peers.add(ip_s)
                    arp_peers.append(ip_s)
                    if len(arp_peers) >= 32:
                        break
        except Exception:
            pass
    else:
        # Non-Windows fallback (Linux CI / dev)
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                s.connect(("8.8.8.8", 80))
                ip_s = s.getsockname()[0]
                if _is_usable_lan_ipv4(ip_s):
                    local_ips.append(ip_s)
                    net = ipaddress.IPv4Network(f"{ip_s}/24", strict=False)
                    broadcasts.append(str(net.broadcast_address))
            finally:
                s.close()
        except Exception:
            pass

    if not broadcasts:
        for ip_s in local_ips:
            try:
                net = ipaddress.IPv4Network(f"{ip_s}/24", strict=False)
                bc = str(net.broadcast_address)
                if bc not in seen_bcasts:
                    seen_bcasts.add(bc)
                    broadcasts.append(bc)
            except Exception:
                pass

    return LocalNetworkInfo(
        local_ips=local_ips,
        gateways=gateways,
        broadcasts=broadcasts,
        arp_peers=arp_peers,
    )


def check_windows_firewall_opened() -> bool:
    if os.name != "nt":
        return True
    try:
        res = subprocess.run(
            ["netsh", "advfirewall", "firewall", "show", "rule", "name=MediaPipeVR_TCP"],
            capture_output=True,
            text=True,
            errors="ignore",
            creationflags=0x08000000,
            timeout=3.0,
        )
        return res.returncode == 0 and "8768" in res.stdout
    except Exception:
        return False


def open_windows_firewall_ports() -> Tuple[bool, str]:
    """Elevate once via PowerShell -EncodedCommand (UTF-16LE base64, zero escaping pitfalls) to add profile=any rules."""
    if os.name != "nt":
        return False, "僅支援 Windows。"
    ps_inner = "\n".join([
        'netsh advfirewall firewall delete rule name="MediaPipeVR_UDP" | Out-Null',
        'netsh advfirewall firewall delete rule name="MediaPipeVR_TCP" | Out-Null',
        'netsh advfirewall firewall delete rule name="MediaPipeVR_CTRL" | Out-Null',
        'netsh advfirewall firewall add rule name="MediaPipeVR_UDP" dir=in action=allow protocol=UDP localport=8767 profile=any | Out-Null',
        'netsh advfirewall firewall add rule name="MediaPipeVR_TCP" dir=in action=allow protocol=TCP localport=8768 profile=any | Out-Null',
        'netsh advfirewall firewall add rule name="MediaPipeVR_CTRL" dir=in action=allow protocol=UDP localport=8769 profile=any | Out-Null',
    ])
    enc_inner = base64.b64encode(ps_inner.encode("utf-16-le")).decode("ascii")
    ps_launch = f"Start-Process powershell -Verb RunAs -Wait -WindowStyle Hidden -ArgumentList '-NoProfile','-EncodedCommand','{enc_inner}'"
    enc_launch = base64.b64encode(ps_launch.encode("utf-16-le")).decode("ascii")
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-EncodedCommand", enc_launch],
            capture_output=True,
            text=True,
            errors="ignore",
            creationflags=0x08000000,
            timeout=25.0,
        )
        if res.returncode == 0 and check_windows_firewall_opened():
            return True, "已放行 Windows 公用／私人網路防火牆（UDP 8767、TCP 8768、UDP 8769）！"
        return False, "未完成防火牆放行（請在彈出的系統管理員 UAC 視窗點「是」）。\n註：v2.0 電腦會主動反向連往手機 :8770，即使不開防火牆通常也能直連。"
    except Exception as exc:
        return False, f"防火牆設定失敗：{exc}"


# -------------------- SteamVR Auto-Discovery & Installer --------------------

def find_bundled_driver_source() -> Optional[Path]:
    candidates = []
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.append(exe_dir / "mediapipe_vr")
        meipass = getattr(sys, "_MEIPASS", "")
        if meipass:
            candidates.append(Path(meipass) / "mediapipe_vr")
    here = Path(__file__).resolve()
    if len(here.parents) > 2:
        candidates.append(here.parents[2] / "native" / "steamvr-driver" / "mediapipe_vr")
    candidates.append(Path.cwd() / "mediapipe_vr")
    for c in candidates:
        if (c / "driver.vrdrivermanifest").exists():
            return c
    return None


def find_steam_and_steamvr() -> Tuple[Optional[Path], Optional[Path]]:
    if os.name != "nt":
        return None, None
    steam_path: Optional[Path] = None
    try:
        import winreg
        for root in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
            for sub in (r"Software\Valve\Steam", r"Software\WOW6432Node\Valve\Steam"):
                try:
                    with winreg.OpenKey(root, sub) as k:
                        val, _ = winreg.QueryValueEx(k, "SteamPath")
                        if val:
                            steam_path = Path(str(val).replace("/", "\\"))
                            break
                except OSError:
                    continue
            if steam_path:
                break
    except Exception:
        pass

    if not steam_path or not steam_path.exists():
        for fallback in (Path(r"C:\Program Files (x86)\Steam"), Path(r"C:\Program Files\Steam"), Path(r"D:\Steam")):
            if fallback.exists():
                steam_path = fallback
                break

    candidates = []
    if steam_path:
        candidates.append(steam_path / "steamapps" / "common" / "SteamVR")
        vdf = steam_path / "steamapps" / "libraryfolders.vdf"
        if vdf.exists():
            try:
                txt = vdf.read_text(encoding="utf-8", errors="ignore")
                for m in re.finditer(r'"path"\s+"([^"]+)"', txt):
                    lib = Path(m.group(1).replace("\\\\", "\\"))
                    candidates.append(lib / "steamapps" / "common" / "SteamVR")
            except Exception:
                pass

    vrpath_file = Path(os.environ.get("LOCALAPPDATA", "")) / "openvr" / "openvrpaths.vrpath"
    if vrpath_file.exists():
        try:
            data = json.loads(vrpath_file.read_text(encoding="utf-8-sig"))
            for rt in data.get("runtime", []):
                candidates.append(Path(rt))
        except Exception:
            pass

    steamvr_dir = None
    for c in candidates:
        if (c / "bin" / "win64" / "vrpathreg.exe").exists():
            steamvr_dir = c
            break
    return steam_path, steamvr_dir


def is_vrserver_running() -> bool:
    if os.name != "nt":
        return False
    try:
        out = subprocess.check_output(
            ["tasklist", "/FI", "IMAGENAME eq vrserver.exe", "/NH"],
            creationflags=0x08000000,
            text=True,
            errors="ignore",
        )
        return "vrserver.exe" in out.lower()
    except Exception:
        return False


def get_steamvr_diagnostics() -> SteamVRDiagnostics:
    diag = SteamVRDiagnostics(log_path=str(Path(tempfile.gettempdir()) / "mediapipe_vr_driver.log"))
    if os.name != "nt":
        return diag

    steam_path, steamvr_dir = find_steam_and_steamvr()
    diag.steam_path = str(steam_path) if steam_path else None
    diag.steamvr_dir = str(steamvr_dir) if steamvr_dir else None
    diag.vrserver_running = is_vrserver_running()

    vrpath_file = Path(os.environ.get("LOCALAPPDATA", "")) / "openvr" / "openvrpaths.vrpath"
    if vrpath_file.exists():
        try:
            data = json.loads(vrpath_file.read_text(encoding="utf-8-sig"))
            for drv in data.get("external_drivers", []) or []:
                if "mediapipe_vr" in str(drv).lower():
                    diag.driver_registered_path = str(drv)
                    diag.driver_dll_exists = (Path(drv) / "bin" / "win64" / "driver_mediapipe_vr.dll").exists()
                    break
        except Exception:
            pass

    if steam_path:
        cfg_file = steam_path / "config" / "steamvr.vrsettings"
        if cfg_file.exists():
            try:
                j = json.loads(cfg_file.read_text(encoding="utf-8-sig"))
                diag.multi_driver_enabled = bool(j.get("steamvr", {}).get("activateMultipleDrivers", False))
                drv_sec = j.get("driver_mediapipe_vr", {})
                diag.blocked_by_safe_mode = bool(drv_sec.get("blocked_by_safe_mode", False))
                diag.driver_enabled_setting = bool(drv_sec.get("enable", True))
            except Exception:
                pass
    return diag


def install_or_repair_steamvr_driver() -> Tuple[bool, str]:
    if os.name != "nt":
        return False, "SteamVR 驅動安裝僅支援 Windows。"

    src = find_bundled_driver_source()
    if not src or not (src / "bin" / "win64" / "driver_mediapipe_vr.dll").exists():
        return False, "找不到 mediapipe_vr\\bin\\win64\\driver_mediapipe_vr.dll，請確認完整解壓 Release zip。"

    steam_path, steamvr_dir = find_steam_and_steamvr()
    if not steamvr_dir:
        return False, "找不到 SteamVR！請先透過 Steam 安裝並啟動過一次 SteamVR。"

    try:
        ASCII_DRIVER_INSTALL_DIR.parent.mkdir(parents=True, exist_ok=True)
        if ASCII_DRIVER_INSTALL_DIR.exists():
            shutil.rmtree(ASCII_DRIVER_INSTALL_DIR, ignore_errors=True)
        shutil.copytree(src, ASCII_DRIVER_INSTALL_DIR, dirs_exist_ok=True)
    except Exception as exc:
        return False, f"複製驅動到 {ASCII_DRIVER_INSTALL_DIR} 失敗（請先完全關閉 SteamVR 後再重試）：{exc}"

    vrpathreg = steamvr_dir / "bin" / "win64" / "vrpathreg.exe"

    vrpath_file = Path(os.environ.get("LOCALAPPDATA", "")) / "openvr" / "openvrpaths.vrpath"
    if vrpath_file.exists():
        try:
            data = json.loads(vrpath_file.read_text(encoding="utf-8-sig"))
            for old in list(data.get("external_drivers", []) or []):
                if "mediapipe_vr" in str(old).lower():
                    subprocess.run([str(vrpathreg), "removedriver", str(old)], creationflags=0x08000000)
        except Exception:
            pass

    res = subprocess.run(
        [str(vrpathreg), "adddriver", str(ASCII_DRIVER_INSTALL_DIR)],
        capture_output=True,
        text=True,
        creationflags=0x08000000,
    )
    if res.returncode != 0:
        return False, f"vrpathreg 註冊失敗: {res.stdout} {res.stderr}"

    if steam_path:
        cfg_file = steam_path / "config" / "steamvr.vrsettings"
        cfg_file.parent.mkdir(parents=True, exist_ok=True)
        try:
            j = json.loads(cfg_file.read_text(encoding="utf-8-sig")) if cfg_file.exists() else {}
        except Exception:
            j = {}
        j.setdefault("steamvr", {})["activateMultipleDrivers"] = True
        pwr = j.setdefault("power", {})
        pwr["pauseCompositorOnStandby"] = False
        pwr["turnOffScreensTimeout"] = 3600
        drv_sec = j.setdefault("driver_mediapipe_vr", {})
        drv_sec["enable"] = True
        drv_sec["blocked_by_safe_mode"] = False
        drv_sec["loadPriority"] = -10
        cfg_file.write_text(json.dumps(j, indent=3), encoding="utf-8")

    return (
        True,
        f"驅動已安裝至 {ASCII_DRIVER_INSTALL_DIR} 並啟用多驅動共存／解除安全模式封鎖！\n"
        "下一步：請完全關閉再重新啟動 SteamVR，接著開 Trinus VR（或直接開「測試模擬器」確認雙手出現）。",
    )


def uninstall_steamvr_driver() -> Tuple[bool, str]:
    if os.name != "nt":
        return False, "僅支援 Windows。"
    _, steamvr_dir = find_steam_and_steamvr()
    if not steamvr_dir:
        return False, "找不到 SteamVR。"
    vrpathreg = steamvr_dir / "bin" / "win64" / "vrpathreg.exe"
    vrpath_file = Path(os.environ.get("LOCALAPPDATA", "")) / "openvr" / "openvrpaths.vrpath"
    if vrpath_file.exists():
        try:
            data = json.loads(vrpath_file.read_text(encoding="utf-8-sig"))
            for old in list(data.get("external_drivers", []) or []):
                if "mediapipe_vr" in str(old).lower():
                    subprocess.run([str(vrpathreg), "removedriver", str(old)], creationflags=0x08000000)
        except Exception:
            pass
    return True, "已從 SteamVR 移除 MediaPipeVR 驅動註冊（請重開 SteamVR 生效）。"
