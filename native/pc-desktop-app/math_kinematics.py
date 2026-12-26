"""
Core 3D math, One-Euro filters, v2.0 multi-camera diagonal-baseline auto-calibration,
60Hz+30Hz temporal ring-buffer stereo FBT fusion, seamless Inside-Out <-> Outside-In hand handoff,
Valve OpenVR 31-bone skeletal hand kinematics (middle-finger anti-false-trigger click),
blind in-VR recenter gesture detector, and 2092-byte SharedVRPacket serializer.
"""

from dataclasses import dataclass, field
import math
import struct
from typing import Dict, List, Optional, Tuple

import numpy as np

PACKET_MAGIC = 0x56524D50  # "MPVR"
PACKET_VERSION = 1
PACKET_BYTE_LEN = 2092

FLAG_LEFT_TRACKED = 1 << 0
FLAG_RIGHT_TRACKED = 1 << 1
FLAG_LEGACY_EMULATION = 1 << 2
FLAG_TRINUS_HEAD_6DOF = 1 << 3
FLAG_HANDS_HEAD_RELATIVE = 1 << 4
FLAG_PINCH_BUTTONS = 1 << 5
FLAG_SHOW_CONTROLLER_MODEL = 1 << 6

STEAMVR_BONE_PARENTS = [
    -1,  # 0: Root
    0,  # 1: Wrist
    1, 2, 3, 4,  # 2..5: Thumb
    1, 6, 7, 8, 9,  # 6..10: Index
    1, 11, 12, 13, 14,  # 11..15: Middle
    1, 16, 17, 18, 19,  # 16..20: Ring
    1, 21, 22, 23, 24,  # 21..25: Pinky
    0, 0, 0, 0, 0,  # 26..30: Aux
]

Vec3 = Tuple[float, float, float]
Quat = Tuple[float, float, float, float]  # [x, y, z, w]


# -------------------- Vector & Quaternion Helpers --------------------

def v_add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v_scale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def v_lerp(a: Vec3, b: Vec3, t: float) -> Vec3:
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)


def v_dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v_cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def v_dist(a: Vec3, b: Vec3) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def v_norm(a: Vec3, fallback: Vec3 = (0.0, 1.0, 0.0)) -> Vec3:
    l = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
    if l < 1e-6:
        return fallback
    return (a[0] / l, a[1] / l, a[2] / l)


def q_identity() -> Quat:
    return (0.0, 0.0, 0.0, 1.0)


def q_norm(q: Quat) -> Quat:
    l = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    if l < 1e-7:
        return (0.0, 0.0, 0.0, 1.0)
    return (q[0] / l, q[1] / l, q[2] / l, q[3] / l)


def q_mul(a: Quat, b: Quat) -> Quat:
    return (
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    )


def q_invert(q: Quat) -> Quat:
    qn = q_norm(q)
    return (-qn[0], -qn[1], -qn[2], qn[3])


def q_from_axis_angle(axis: Vec3, rad: float) -> Quat:
    u = v_norm(axis, (1.0, 0.0, 0.0))
    half = rad * 0.5
    s = math.sin(half)
    return (u[0] * s, u[1] * s, u[2] * s, math.cos(half))


def q_rotate_vec(q: Quat, v: Vec3) -> Vec3:
    qx, qy, qz, qw = q
    vx, vy, vz = v
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return (
        vx + qw * tx + (qy * tz - qz * ty),
        vy + qw * ty + (qz * tx - qx * tz),
        vz + qw * tz + (qx * ty - qy * tx),
    )


def q_from_basis(x_ax: Vec3, y_ax: Vec3, z_ax: Vec3) -> Quat:
    m00, m01, m02 = x_ax[0], y_ax[0], z_ax[0]
    m10, m11, m12 = x_ax[1], y_ax[1], z_ax[1]
    m20, m21, m22 = x_ax[2], y_ax[2], z_ax[2]
    tr = m00 + m11 + m22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m21 - m12) / s
        y = (m02 - m20) / s
        z = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(max(1e-8, 1.0 + m00 - m11 - m22)) * 2.0
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(max(1e-8, 1.0 + m11 - m00 - m22)) * 2.0
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = math.sqrt(max(1e-8, 1.0 + m22 - m00 - m11)) * 2.0
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s
    return q_norm((x, y, z, w))


def q_slerp(a: Quat, b: Quat, t: float) -> Quat:
    dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
    bx, by, bz, bw = b
    if dot < 0.0:
        dot = -dot
        bx, by, bz, bw = -bx, -by, -bz, -bw
    if dot > 0.9995:
        return q_norm((
            a[0] + (bx - a[0]) * t,
            a[1] + (by - a[1]) * t,
            a[2] + (bz - a[2]) * t,
            a[3] + (bw - a[3]) * t,
        ))
    theta0 = math.acos(max(-1.0, min(1.0, dot)))
    theta = theta0 * t
    s0 = math.cos(theta) - dot * math.sin(theta) / math.sin(theta0)
    s1 = math.sin(theta) / math.sin(theta0)
    return q_norm((a[0] * s0 + bx * s1, a[1] * s0 + by * s1, a[2] * s0 + bz * s1, a[3] * s0 + bw * s1))


# -------------------- One-Euro Filters --------------------

def _alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * max(0.01, cutoff))
    return 1.0 / (1.0 + tau / max(1e-4, dt))


class Vec3OneEuroFilter:
    def __init__(self) -> None:
        self.prev_t: Optional[float] = None
        self.x_hat: Optional[Vec3] = None
        self.dx_hat: Vec3 = (0.0, 0.0, 0.0)

    def reset(self) -> None:
        self.prev_t = None
        self.x_hat = None
        self.dx_hat = (0.0, 0.0, 0.0)

    def filter(self, x: Vec3, ts_ms: float, min_cutoff: float, beta: float, pred_ms: float) -> Vec3:
        if self.prev_t is None or self.x_hat is None:
            self.prev_t = ts_ms
            self.x_hat = x
            self.dx_hat = (0.0, 0.0, 0.0)
            return x
        dt = max(1e-3, min(0.15, (ts_ms - self.prev_t) * 1e-3))
        self.prev_t = ts_ms

        raw_dx = ((x[0] - self.x_hat[0]) / dt, (x[1] - self.x_hat[1]) / dt, (x[2] - self.x_hat[2]) / dt)
        ad = _alpha(1.0, dt)
        self.dx_hat = (
            self.dx_hat[0] + ad * (raw_dx[0] - self.dx_hat[0]),
            self.dx_hat[1] + ad * (raw_dx[1] - self.dx_hat[1]),
            self.dx_hat[2] + ad * (raw_dx[2] - self.dx_hat[2]),
        )
        speed = math.sqrt(self.dx_hat[0] ** 2 + self.dx_hat[1] ** 2 + self.dx_hat[2] ** 2)
        cutoff = min_cutoff + beta * speed * 10.0
        a = _alpha(cutoff, dt)
        self.x_hat = (
            self.x_hat[0] + a * (x[0] - self.x_hat[0]),
            self.x_hat[1] + a * (x[1] - self.x_hat[1]),
            self.x_hat[2] + a * (x[2] - self.x_hat[2]),
        )
        if pred_ms > 0.1:
            ps = pred_ms * 1e-3
            return (
                self.x_hat[0] + self.dx_hat[0] * ps,
                self.x_hat[1] + self.dx_hat[1] * ps,
                self.x_hat[2] + self.dx_hat[2] * ps,
            )
        return self.x_hat


class QuatOneEuroFilter:
    def __init__(self) -> None:
        self.prev_t: Optional[float] = None
        self.q_hat: Optional[Quat] = None

    def reset(self) -> None:
        self.prev_t = None
        self.q_hat = None

    def filter(self, q: Quat, ts_ms: float, min_cutoff: float, beta: float) -> Quat:
        qn = q_norm(q)
        if self.prev_t is None or self.q_hat is None:
            self.prev_t = ts_ms
            self.q_hat = qn
            return qn
        dt = max(1e-3, min(0.15, (ts_ms - self.prev_t) * 1e-3))
        self.prev_t = ts_ms
        dot = abs(self.q_hat[0] * qn[0] + self.q_hat[1] * qn[1] + self.q_hat[2] * qn[2] + self.q_hat[3] * qn[3])
        angle = 2.0 * math.acos(min(1.0, dot))
        ang_vel = angle / dt
        a = _alpha(min_cutoff + beta * ang_vel * 2.0, dt)
        self.q_hat = q_slerp(self.q_hat, qn, a)
        return self.q_hat


# -------------------- Data Classes --------------------

@dataclass
class Landmark2D:
    u: float
    v: float
    z_rel: float = 0.0
    visibility: float = 0.96


@dataclass
class CameraObservation:
    role: str  # 'c300_wide' | 'desk_phone' | 'phone_ultrawide' | 'phone_main'
    timestamp_ms: float
    fps: int = 30
    mount: str = "headset"  # 'headset' | 'desk'
    fov_diag_deg: float = 115.0
    aspect: float = 16.0 / 9.0
    node_id: str = ""
    pose_2d: Optional[List[Landmark2D]] = None
    pose_world_3d: Optional[List[Vec3]] = None
    left_hand_2d: Optional[List[Landmark2D]] = None
    left_hand_world_3d: Optional[List[Vec3]] = None
    right_hand_2d: Optional[List[Landmark2D]] = None
    right_hand_world_3d: Optional[List[Vec3]] = None


@dataclass
class StudioConfig:
    # Input & per-node compute mode (v2.0 S20 FE HMD + A54 Desk Base Station)
    pc_camera_index: int = 0
    enable_pc_camera: bool = False  # Enable Anker PowerConf C300
    simulator_mode: bool = False  # Instant SteamVR verification without cameras
    phone_compute_mode: str = "phone_edge"  # Legacy alias for HMD phone compute mode
    hmd_compute_mode: str = "phone_edge"  # S20 FE default: on-device Adreno GPU 60fps
    desk_compute_mode: str = "pc_offload"  # A54 default: cool 30fps stream to PC (or 'phone_edge')
    hand_source: str = "auto"  # 'auto' | 'hmd_phone' | 'external_cameras'
    enable_out_of_fov_handoff: bool = True  # Seamless HMD -> C300+A54 forearm takeover when hands drop out of view
    enable_gesture_recenter: bool = True  # Both hands Ring+Pinky pinch 2.5s = blind in-VR recenter
    fbt_mode: str = "7_point"  # 'off' | '3_point' | '5_point' | '7_point'
    enable_trinus_head_6dof: bool = True
    trinus_freepie_slot: str = "both"  # 'slot0' (CBVR) | 'slot1' (PSVR/newer) | 'both'
    trinus_pos_scale: float = 1.0  # 1.0 = meters, 100.0 = cm
    trinus_invert_z: bool = False
    flip_phone_h: bool = False  # HMD phone horizontal flip
    flip_desk_h: bool = False  # Desk A54 horizontal flip
    flip_c300_h: bool = False  # PC Anker C300 horizontal flip
    swap_hands: bool = False
    manual_phone_ips: str = ""  # Optional comma-separated manual phone IPs for outbound connect

    # Smoothing
    filter_min_cutoff: float = 1.35
    filter_beta: float = 0.045
    prediction_ms: float = 12.0

    # Calibration (AG32C 31.5" top C300 + desk-side A54 diagonal baseline)
    phone_main_focal_weight: float = 2.2
    baseline_meters: float = 0.72
    camera_distance_meters: float = 1.75
    player_height_meters: float = 1.72
    origin_offset_y: float = 0.0
    desk_phone_side: str = "left"  # 'left' | 'right' side of AG32C monitor
    calibrated: bool = False
    c300_pos: List[float] = field(default_factory=lambda: [0.0, 1.32, -1.75])
    c300_look_at: List[float] = field(default_factory=lambda: [0.0, 1.02, 0.0])
    desk_pos: List[float] = field(default_factory=lambda: [-0.68, 0.86, -1.55])
    desk_look_at: List[float] = field(default_factory=lambda: [0.0, 0.98, 0.0])

    # Hand 31-bone & middle-finger click
    metacarpal_ratio: float = 0.25
    anti_twist_strength: float = 0.85
    wrist_pitch_offset_deg: float = 0.0
    click_pinch_finger: str = "middle"  # 'middle' (default) | 'index'
    pinch_buttons_in_skeletal: bool = True
    legacy_controller_emulation: bool = False
    show_controller_model: bool = False  # False = bare hands only (hide Index controller 3D mesh)
    pinch_activate_mm: float = 24.0
    pinch_release_mm: float = 34.0
    click_exclusive_margin_mm: float = 8.0
    click_hold_ms: float = 45.0


@dataclass
class PinchState:
    index_mm: float = 99.0
    middle_mm: float = 99.0
    ring_mm: float = 99.0
    pinky_mm: float = 99.0
    click_pressed: bool = False
    button_a: bool = False
    button_b: bool = False
    joystick_xy: Tuple[float, float] = (0.0, 0.0)
    curl: Tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0)


@dataclass
class SolvedHand:
    tracked: bool
    base_pos: Vec3
    base_quat: Quat
    bones_local: List[Tuple[Vec3, Quat]]  # 31 (pos, quat)
    pinch: PinchState
    active_cameras: int = 0
    source_tag: str = "無"  # 'HMD' | '外置接管' | '融合' | '外部' | '無'


@dataclass
class TrackerPose:
    active: bool
    pos: Vec3
    quat: Quat


# -------------------- Camera Projection & 3-Second Standing Auto-Calibration --------------------

def _focal_norm(fov_diag_deg: float, aspect: float = 16.0 / 9.0) -> Tuple[float, float]:
    asp = max(0.5, min(2.5, aspect))
    tan_half_diag = math.tan(math.radians(max(30.0, min(160.0, fov_diag_deg))) * 0.5)
    tan_half_h = tan_half_diag / math.sqrt(1.0 + asp * asp)
    tan_half_w = tan_half_h * asp
    return 0.5 / tan_half_w, 0.5 / tan_half_h


def _cam_basis(pos: Vec3, look_at: Vec3, fov_diag_deg: float, weight: float, aspect: float = 16.0 / 9.0):
    fwd = v_norm(v_sub(look_at, pos), (0.0, 0.0, 1.0))
    # Camera right = cross(up_world, fwd) in SteamVR RH coords (+X right, +Y up, -Z player forward -> camera looks +Z)
    right = v_norm(v_cross((0.0, 1.0, 0.0), fwd), (1.0, 0.0, 0.0))
    # Verify handedness: for camera at (0, 1.3, -1.75) looking +Z (0, 0, +1):
    # cross((0,1,0), (0,0,1)) = (+1, 0, 0)? Wait:
    # From camera facing +Z looking at player standing at Z=0 facing -Z:
    # Player's RIGHT shoulder is at world +X; in an UNMIRRORED image facing the player,
    # world +X appears on the LEFT of the image (u < 0.5), while world -X (player's LEFT) appears on the RIGHT (u > 0.5)!
    # Wait: let's check what v1.2.3 used:
    # v1.2.3 had: right = cross(fwd, (0,1,0)). For fwd=(0,0,1), cross((0,0,1),(0,1,0)) = (-1, 0, 0)!
    # That means image +u points along world -X (player's LEFT shoulder is on the RIGHT side of an unmirrored camera image),
    # which matches MediaPipe on an unmirrored camera (`lm[11]` left shoulder has u > 0.5, `lm[12]` right shoulder has u < 0.5)!
    # Let's preserve that EXACT convention!
    right = v_norm(v_cross(fwd, (0.0, 1.0, 0.0)), (-1.0, 0.0, 0.0))
    up = v_norm(v_cross(right, fwd), (0.0, 1.0, 0.0))
    fx, fy = _focal_norm(fov_diag_deg, aspect)
    return pos, right, up, fwd, fx, fy, weight


def _unproject_ray(lm: Landmark2D, basis):
    pos, right, up, fwd, fx, fy, w = basis
    nx = (lm.u - 0.5) / fx
    ny = (0.5 - lm.v) / fy
    d = v_norm(v_add(fwd, v_add(v_scale(right, nx), v_scale(up, ny))))
    return pos, d, max(0.05, lm.visibility) * w


def _triangulate_rays(rays) -> Optional[Vec3]:
    if len(rays) < 2:
        return None
    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    eye = np.eye(3, dtype=np.float64)
    for o, d, w in rays:
        dv = np.array(d, dtype=np.float64)
        ov = np.array(o, dtype=np.float64)
        P = (eye - np.outer(dv, dv)) * w
        A += P
        b += P @ ov
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    sol = np.linalg.solve(A, b)
    if not np.all(np.isfinite(sol)):
        return None
    return (float(sol[0]), float(sol[1]), float(sol[2]))


def _standing_anthropometric_points(height_m: float) -> Dict[int, Vec3]:
    """
    Standard standing human landmark template (SteamVR world coords: player at X=0, Z=0, feet Y=0, facing -Z).
    Note: MediaPipe Pose index 11=Left Shoulder (-X), 12=Right Shoulder (+X).
    """
    h = max(1.30, min(2.15, height_m))
    return {
        0: (0.0, 0.935 * h, -0.085),       # Nose
        7: (-0.048 * h, 0.942 * h, 0.005), # Left Ear
        8: (+0.048 * h, 0.942 * h, 0.005), # Right Ear
        11: (-0.115 * h, 0.818 * h, 0.01), # Left Shoulder
        12: (+0.115 * h, 0.818 * h, 0.01), # Right Shoulder
        23: (-0.068 * h, 0.525 * h, 0.00), # Left Hip
        24: (+0.068 * h, 0.525 * h, 0.00), # Right Hip
        25: (-0.068 * h, 0.285 * h, -0.01),# Left Knee
        26: (+0.068 * h, 0.285 * h, -0.01),# Right Knee
        27: (-0.065 * h, 0.048 * h, 0.02), # Left Ankle
        28: (+0.065 * h, 0.048 * h, 0.02), # Right Ankle
    }


def calibrate_external_camera_from_standing_samples(
    samples: List[CameraObservation],
    player_height_m: float,
    prior_pos: Vec3,
    prior_look_at: Vec3 = (0.0, 1.00, 0.0),
) -> Tuple[bool, Vec3, Vec3, float, str]:
    """
    3-Second Boardless Standing Calibration for an external camera (C300 atop AG32C OR A54 on desk).
    Solves camera 3D position (cx, cy, cz) and look-at target (lx, ly, 0) via damped Levenberg-Marquardt
    against the median observed standing skeleton. Works for diagonal high/low stereo placements!

    Returns: (ok, solved_pos, solved_look_at, rms_px_norm, summary_str)
    """
    valid_samples = [s for s in samples if s.pose_2d and len(s.pose_2d) == 33]
    if len(valid_samples) < 5:
        return False, prior_pos, prior_look_at, 999.0, "樣本不足（鏡頭未拍到身體）"

    fov = float(np.median([s.fov_diag_deg for s in valid_samples]))
    aspect = float(np.median([s.aspect for s in valid_samples]))
    fx, fy = _focal_norm(fov, aspect)
    template = _standing_anthropometric_points(player_height_m)

    # Compute robust median (u, v, vis) for each template landmark across the 2.5s standing capture
    obs_pts: List[Tuple[np.ndarray, float, float, float]] = []
    for idx, world_pt in template.items():
        us = [s.pose_2d[idx].u for s in valid_samples if s.pose_2d and s.pose_2d[idx].visibility > 0.45]
        vs = [s.pose_2d[idx].v for s in valid_samples if s.pose_2d and s.pose_2d[idx].visibility > 0.45]
        viss = [s.pose_2d[idx].visibility for s in valid_samples if s.pose_2d and s.pose_2d[idx].visibility > 0.45]
        if len(us) >= max(3, len(valid_samples) // 3):
            u_m = float(np.median(us))
            v_m = float(np.median(vs))
            if 0.02 <= u_m <= 0.98 and 0.02 <= v_m <= 0.98:
                # Core torso/head points get higher weight
                w = float(np.median(viss)) * (1.5 if idx in (0, 11, 12, 23, 24) else 1.0)
                obs_pts.append((np.array(world_pt, dtype=np.float64), u_m, v_m, w))

    if len(obs_pts) < 4:
        return False, prior_pos, prior_look_at, 999.0, f"可見關節過少 ({len(obs_pts)} < 4)"

    # Parameter vector theta = [cx, cy, cz, lx, ly] (camera pos + look_at on Z=0 plane, 5 DoF, roll=0)
    theta = np.array(
        [prior_pos[0], prior_pos[1], prior_pos[2], prior_look_at[0], prior_look_at[1]],
        dtype=np.float64,
    )
    prior_vec = theta.copy()

    def residuals(th: np.ndarray) -> np.ndarray:
        cpos = (float(th[0]), float(th[1]), float(th[2]))
        lpos = (float(th[3]), float(th[4]), 0.0)
        pos, right, up, fwd, _fx, _fy, _ = _cam_basis(cpos, lpos, fov, 1.0, aspect)
        c_np = np.array(pos, dtype=np.float64)
        r_np = np.array(right, dtype=np.float64)
        u_np = np.array(up, dtype=np.float64)
        f_np = np.array(fwd, dtype=np.float64)

        res = []
        for wpt, u_obs, v_obs, w in obs_pts:
            d = wpt - c_np
            zc = max(0.25, float(np.dot(d, f_np)))
            xc = float(np.dot(d, r_np))
            yc = float(np.dot(d, u_np))
            u_hat = 0.5 + fx * (xc / zc)
            v_hat = 0.5 - fy * (yc / zc)
            sw = math.sqrt(w)
            res.append((u_hat - u_obs) * sw)
            res.append((v_hat - v_obs) * sw)

        # Gentle regularization toward plausible physical bounds (prevents planar degeneracy drift)
        res.append((th[0] - prior_vec[0]) * 0.035)
        res.append((th[1] - prior_vec[1]) * 0.045)
        res.append((th[2] - prior_vec[2]) * 0.030)
        res.append((th[3] - prior_vec[3]) * 0.050)
        res.append((th[4] - prior_vec[4]) * 0.050)
        return np.array(res, dtype=np.float64)

    def clamp_theta(th: np.ndarray) -> np.ndarray:
        th = th.copy()
        th[0] = float(np.clip(th[0], -2.6, 2.6))    # X left/right
        th[1] = float(np.clip(th[1], 0.30, 2.40))   # Y height (0.3m desk .. 2.4m high mount)
        th[2] = float(np.clip(th[2], -3.80, -0.55)) # Z always in front of player
        th[3] = float(np.clip(th[3], -1.2, 1.2))    # look_at X
        th[4] = float(np.clip(th[4], 0.35, 1.85))   # look_at Y
        return th

    lam = 1e-2
    r = residuals(theta)
    cost = float(np.dot(r, r))
    eps = 1e-4

    for _ in range(30):
        J = np.zeros((len(r), len(theta)), dtype=np.float64)
        for j in range(len(theta)):
            th_p = theta.copy()
            th_p[j] += eps
            J[:, j] = (residuals(th_p) - r) / eps
        JTJ = J.T @ J
        JTr = J.T @ r
        diag = np.diag(np.maximum(1e-4, np.diag(JTJ)))
        try:
            step = -np.linalg.solve(JTJ + lam * diag, JTr)
        except np.linalg.LinAlgError:
            lam *= 10.0
            continue
        cand = clamp_theta(theta + step)
        r_cand = residuals(cand)
        cost_cand = float(np.dot(r_cand, r_cand))
        if cost_cand < cost:
            theta = cand
            r = r_cand
            cost = cost_cand
            lam = max(1e-5, lam * 0.4)
            if float(np.linalg.norm(step)) < 1e-4:
                break
        else:
            lam = min(1e4, lam * 4.0)

    # Pure reprojection RMS (excluding prior penalty rows)
    reproj = r[: len(obs_pts) * 2]
    rms = float(math.sqrt(float(np.mean(reproj * reproj))))
    solved_pos: Vec3 = (round(float(theta[0]), 3), round(float(theta[1]), 3), round(float(theta[2]), 3))
    solved_look: Vec3 = (round(float(theta[3]), 3), round(float(theta[4]), 3), 0.0)
    dist = math.hypot(solved_pos[0], solved_pos[2])
    az_deg = math.degrees(math.atan2(solved_pos[0], -solved_pos[2]))
    ok = rms < 0.085
    desc = f"位置({solved_pos[0]:+.2f}m, 高{solved_pos[1]:.2f}m, 距{dist:.2f}m, 偏角{az_deg:+.0f}°) · 誤差{rms*100:.1f}%"
    return ok, solved_pos, solved_look, rms, desc


# -------------------- Multi-Camera Async Ring Fusion & Out-of-FOV Hand Handoff --------------------

def _build_relaxed_proxy_hand(wrist: Vec3, forearm_dir: Vec3, side: str) -> List[Vec3]:
    """
    Construct a natural relaxed 21-point hand skeleton aligned along the external camera's forearm
    vector (elbow -> wrist) when the hand leaves the headset S20 FE camera's FOV.
    """
    sign = 1.0 if side == "right" else -1.0
    fwd = v_norm(forearm_dir, (0.0, -0.7, -0.7))
    # Palm faces slightly inward toward torso
    inward_hint = (-sign, 0.2, 0.0)
    across = v_norm(v_cross(fwd, inward_hint), (0.0, 0.0, -1.0))
    palm_n = v_norm(v_cross(across, fwd), (-sign, 0.0, 0.0))

    def pt(f_m: float, a_m: float, n_m: float) -> Vec3:
        return (
            wrist[0] + fwd[0] * f_m + across[0] * a_m + palm_n[0] * n_m,
            wrist[1] + fwd[1] * f_m + across[1] * a_m + palm_n[1] * n_m,
            wrist[2] + fwd[2] * f_m + across[2] * a_m + palm_n[2] * n_m,
        )

    pts: List[Vec3] = [wrist] * 21
    # Relaxed thumb (open, far from middle/index so pinch is ALWAYS false)
    pts[1] = pt(0.024, -0.026 * sign, 0.008)
    pts[2] = pt(0.048, -0.044 * sign, 0.014)
    pts[3] = pt(0.070, -0.052 * sign, 0.018)
    pts[4] = pt(0.090, -0.054 * sign, 0.020)

    # Relaxed 4 fingers with slight natural curl (0.28 rad per joint)
    finger_specs = [
        (5, -0.026 * sign, 0.074, (0.036, 0.024, 0.017)),
        (9, -0.008 * sign, 0.080, (0.040, 0.026, 0.018)),
        (13, +0.010 * sign, 0.075, (0.037, 0.024, 0.017)),
        (17, +0.027 * sign, 0.067, (0.030, 0.020, 0.015)),
    ]
    for base, a_off, mcp_f, lens in finger_specs:
        pts[base] = pt(mcp_f, a_off, 0.0)
        cf, cn = mcp_f, 0.0
        ang = 0.25
        for seg_i, l in enumerate(lens):
            cf += math.cos(ang) * l
            cn += math.sin(ang) * l
            pts[base + 1 + seg_i] = pt(cf, a_off, cn)
            ang += 0.30
    return pts


class MultiCameraFusionEngine:
    def __init__(self) -> None:
        self.body_filters = [Vec3OneEuroFilter() for _ in range(33)]
        self.left_filters = [Vec3OneEuroFilter() for _ in range(21)]
        self.right_filters = [Vec3OneEuroFilter() for _ in range(21)]
        self._prev_body_depth: Dict[int, float] = {}
        self._last_hmd_hand_ms: Dict[str, float] = {"left": -9999.0, "right": -9999.0}
        self._last_hmd_joints: Dict[str, Optional[List[Vec3]]] = {"left": None, "right": None}
        self._handoff_alpha: Dict[str, float] = {"left": 0.0, "right": 0.0}
        self._prev_ts_ms: float = 0.0

    def reset(self) -> None:
        for f in self.body_filters + self.left_filters + self.right_filters:
            f.reset()
        self._prev_body_depth.clear()
        self._last_hmd_hand_ms = {"left": -9999.0, "right": -9999.0}
        self._last_hmd_joints = {"left": None, "right": None}
        self._handoff_alpha = {"left": 0.0, "right": 0.0}

    def _build_external_bases(self, observations: Dict[str, CameraObservation], cfg: StudioConfig):
        c300_obs = observations.get("c300_wide")
        desk_obs = observations.get("desk_phone")
        c300_asp = c300_obs.aspect if c300_obs else (16.0 / 9.0)
        desk_asp = desk_obs.aspect if desk_obs else (16.0 / 9.0)
        c300_fov = c300_obs.fov_diag_deg if c300_obs else 115.0
        desk_fov = desk_obs.fov_diag_deg if desk_obs else 123.0

        if cfg.calibrated and len(cfg.c300_pos) == 3 and len(cfg.desk_pos) == 3:
            c300_p: Vec3 = (cfg.c300_pos[0], cfg.c300_pos[1], cfg.c300_pos[2])
            c300_l: Vec3 = (cfg.c300_look_at[0], cfg.c300_look_at[1], cfg.c300_look_at[2])
            desk_p: Vec3 = (cfg.desk_pos[0], cfg.desk_pos[1], cfg.desk_pos[2])
            desk_l: Vec3 = (cfg.desk_look_at[0], cfg.desk_look_at[1], cfg.desk_look_at[2])
        else:
            # Sensible AG32C 31.5" default: C300 centered atop monitor (1.32m high), A54 on left/right desk (0.86m high)
            side_sign = -1.0 if cfg.desk_phone_side == "left" else 1.0
            c300_p = (0.0, 1.32, -cfg.camera_distance_meters)
            c300_l = (0.0, 1.02, 0.0)
            desk_p = (side_sign * max(0.50, cfg.baseline_meters), 0.86, -max(1.0, cfg.camera_distance_meters - 0.18))
            desk_l = (0.0, 0.98, 0.0)

        return {
            "c300_wide": _cam_basis(c300_p, c300_l, c300_fov, 1.15, c300_asp),
            "desk_phone": _cam_basis(desk_p, desk_l, desk_fov, 1.0, desk_asp),
            "phone_ultrawide": _cam_basis(desk_p, desk_l, desk_fov, 1.0, desk_asp),
            "phone_main": _cam_basis((desk_p[0] + 0.018, desk_p[1], desk_p[2]), desk_l, 78.0, cfg.phone_main_focal_weight, desk_asp),
        }

    @staticmethod
    def _closest_in_ring(ring: List[CameraObservation], target_ts_ms: float, max_diff_ms: float = 65.0) -> Optional[CameraObservation]:
        best = None
        best_dt = max_diff_ms
        for o in ring:
            if not o.pose_2d or len(o.pose_2d) != 33:
                continue
            dt = abs(o.timestamp_ms - target_ts_ms)
            if dt < best_dt:
                best_dt = dt
                best = o
        return best

    def fuse(
        self,
        observations: Dict[str, CameraObservation],
        cfg: StudioConfig,
        ts_ms: float,
        c300_ring: Optional[List[CameraObservation]] = None,
        desk_ring: Optional[List[CameraObservation]] = None,
        hmd_quat: Quat = (0.0, 0.0, 0.0, 1.0),
        hmd_pose_valid: bool = False,
    ):
        dt_s = max(0.005, min(0.1, (ts_ms - self._prev_ts_ms) * 1e-3)) if self._prev_ts_ms > 0.0 else (1.0 / 60.0)
        self._prev_ts_ms = ts_ms

        bases = self._build_external_bases(observations, cfg)

        # 1. Body 33 reconstruction with 60Hz (C300) + 30Hz (A54 Desk) temporal ring alignment
        c300_obs = observations.get("c300_wide")
        desk_obs = observations.get("desk_phone")
        has_c300_pose = c300_obs is not None and c300_obs.pose_2d is not None and len(c300_obs.pose_2d) == 33
        has_desk_pose = desk_obs is not None and desk_obs.pose_2d is not None and len(desk_obs.pose_2d) == 33
        primary = c300_obs if has_c300_pose else (desk_obs if has_desk_pose else None)
        body_tracked = primary is not None
        stereo_active = False

        # Find C300 frame temporally matched to A54 Desk frame so 60Hz + 30Hz stereo has zero motion ghosting
        c300_matched: Optional[CameraObservation] = None
        if has_c300_pose and has_desk_pose and desk_obs is not None:
            if c300_ring:
                c300_matched = self._closest_in_ring(c300_ring, desk_obs.timestamp_ms, max_diff_ms=70.0)
            if c300_matched is None:
                c300_matched = c300_obs
            stereo_active = True

        # Fallback monocular shoulder depth when only 1 external camera sees a joint
        mono_depth = cfg.camera_distance_meters
        if primary is not None and primary.pose_2d:
            lsh, rsh = primary.pose_2d[11], primary.pose_2d[12]
            fx = bases[primary.role][4]
            span = max(0.055, math.hypot(lsh.u - rsh.u, lsh.v - rsh.v))
            real_sh = 0.39 * (cfg.player_height_meters / 1.72)
            mono_depth = max(0.75, min(3.4, (real_sh * fx) / span))

        body33: List[Vec3] = []
        stereo_joints_count = 0
        for i in range(33):
            pt: Optional[Vec3] = None

            if stereo_active and c300_matched and c300_obs and desk_obs and c300_matched.pose_2d and c300_obs.pose_2d and desk_obs.pose_2d:
                lm_c_match = c300_matched.pose_2d[i]
                lm_d = desk_obs.pose_2d[i]
                if lm_c_match.visibility > 0.25 and lm_d.visibility > 0.25:
                    ray_c = _unproject_ray(lm_c_match, bases["c300_wide"])
                    ray_d = _unproject_ray(lm_d, bases["desk_phone"])
                    p_st = _triangulate_rays([ray_c, ray_d])
                    if p_st is not None:
                        c_origin = bases["c300_wide"][0]
                        st_depth = v_dist(p_st, c_origin)
                        if 0.45 <= st_depth <= 4.5:
                            # Apply 60Hz fresh lateral motion delta from latest C300 frame on top of aligned stereo 3D point!
                            lm_c_now = c300_obs.pose_2d[i]
                            if lm_c_now.visibility > 0.25:
                                _, d_match, _ = ray_c
                                _, d_now, _ = _unproject_ray(lm_c_now, bases["c300_wide"])
                                delta = v_sub(v_scale(d_now, st_depth), v_scale(d_match, st_depth))
                                pt = v_add(p_st, delta)
                            else:
                                pt = p_st
                            self._prev_body_depth[i] = st_depth
                            stereo_joints_count += 1

            # Occlusion / single-camera fallback: use whichever camera sees joint `i` best, anchored smoothly to last known depth
            if pt is None and body_tracked:
                best_obs: Optional[CameraObservation] = None
                best_vis = 0.15
                for cand in (c300_obs, desk_obs):
                    if cand and cand.pose_2d and len(cand.pose_2d) == 33 and cand.pose_2d[i].visibility > best_vis:
                        best_vis = cand.pose_2d[i].visibility
                        best_obs = cand
                if best_obs is None:
                    best_obs = primary
                if best_obs and best_obs.pose_2d:
                    b_cam = bases[best_obs.role]
                    o, d, _ = _unproject_ray(best_obs.pose_2d[i], b_cam)
                    rel_z = best_obs.pose_world_3d[i][2] if (best_obs.pose_world_3d and len(best_obs.pose_world_3d) == 33) else 0.0
                    est_d = mono_depth + rel_z * 0.85
                    if i in self._prev_body_depth:
                        est_d = self._prev_body_depth[i] * 0.72 + est_d * 0.28
                    self._prev_body_depth[i] = max(0.5, min(4.2, est_d))
                    pt = v_add(o, v_scale(d, self._prev_body_depth[i]))

            if pt is None:
                pt = (0.0, 1.0 + cfg.origin_offset_y, 0.0)
            else:
                pt = (pt[0], pt[1] + cfg.origin_offset_y, pt[2])
            body33.append(self.body_filters[i].filter(pt, ts_ms, cfg.filter_min_cutoff, cfg.filter_beta, cfg.prediction_ms))

        # Compute world head center from body33 for World -> HMD-relative out-of-FOV handoff
        head_body_world = v_lerp(v_lerp(body33[7], body33[8], 0.5), body33[0], 0.35) if body_tracked else (0.0, 1.55, 0.0)

        # 2. Decide head-mounted egocentric hands vs desk external hands
        phone_uw = observations.get("phone_ultrawide")
        phone_main = observations.get("phone_main")
        phone_is_headset = (phone_uw is not None and phone_uw.mount == "headset") or (
            phone_main is not None and phone_main.mount == "headset"
        )
        use_headset = cfg.hand_source == "hmd_phone" or (cfg.hand_source == "auto" and phone_is_headset)

        left_proxy = False
        right_proxy = False
        left_src = "無"
        right_src = "無"

        if use_headset:
            l_joints, l_cams, left_proxy, left_src = self._fuse_hybrid_headset_hand(
                "left", observations, body33, body_tracked, head_body_world, hmd_quat, hmd_pose_valid,
                self.left_filters, cfg, ts_ms, dt_s,
            )
            r_joints, r_cams, right_proxy, right_src = self._fuse_hybrid_headset_hand(
                "right", observations, body33, body_tracked, head_body_world, hmd_quat, hmd_pose_valid,
                self.right_filters, cfg, ts_ms, dt_s,
            )
        else:
            l_joints, l_cams = self._fuse_external_hand("left", observations, bases, body33[15], self.left_filters, cfg, ts_ms)
            r_joints, r_cams = self._fuse_external_hand("right", observations, bases, body33[16], self.right_filters, cfg, ts_ms)
            left_src = "外部" if l_joints else "無"
            right_src = "外部" if r_joints else "無"

        return {
            "body33": body33,
            "body_tracked": body_tracked,
            "stereo_fbt": stereo_joints_count >= 10,
            "left_hand_21": l_joints,
            "right_hand_21": r_joints,
            "left_cams": l_cams,
            "right_cams": r_cams,
            "left_is_proxy": left_proxy,
            "right_is_proxy": right_proxy,
            "left_source": left_src,
            "right_source": right_src,
            "hands_head_relative": use_headset,
        }

    def _fuse_hybrid_headset_hand(
        self,
        side: str,
        observations: Dict[str, CameraObservation],
        body33: List[Vec3],
        body_tracked: bool,
        head_world: Vec3,
        hmd_quat: Quat,
        hmd_pose_valid: bool,
        filters: List[Vec3OneEuroFilter],
        cfg: StudioConfig,
        ts_ms: float,
        dt_s: float,
    ) -> Tuple[Optional[List[Vec3]], int, bool, str]:
        """
        v2.0 Inside-Out + Outside-In Hybrid Hand Fusion:
          - Inside S20 FE FOV: exact 3x3 linear PnP 21-joint hand (plus gentle depth stabilization from C300+A54).
          - Outside S20 FE FOV (>100ms): smoothly crossfades (150ms) to C300+A54 stereo forearm/wrist relaxed proxy hand
            transformed into HMD-local space via SteamVR's live `hmd_quat`!
        """
        hmd_raw, hmd_cams = self._solve_raw_headset_hand(side, observations, cfg)
        inv_hmd = q_invert(hmd_quat) if hmd_pose_valid else q_identity()

        # External camera wrist/elbow transformed into HMD-local coordinates (translation-invariant wrt real head!)
        ext_proxy: Optional[List[Vec3]] = None
        ext_wrist_hmd: Optional[Vec3] = None
        if body_tracked:
            elbow_idx, wrist_idx = (13, 15) if side == "left" else (14, 16)
            w_rel_world = v_sub(body33[wrist_idx], head_world)
            e_rel_world = v_sub(body33[elbow_idx], head_world)
            w_hmd = q_rotate_vec(inv_hmd, w_rel_world)
            e_hmd = q_rotate_vec(inv_hmd, e_rel_world)
            # Sanity clamp (arm reach <= 0.95m from head)
            if 0.12 <= v_dist(w_hmd, (0.0, 0.0, 0.0)) <= 1.05:
                ext_wrist_hmd = w_hmd
                ext_proxy = _build_relaxed_proxy_hand(w_hmd, v_sub(w_hmd, e_hmd), side)

        if hmd_raw is not None:
            self._last_hmd_hand_ms[side] = ts_ms
            # Gentle depth anchor from external stereo cameras when both agree within 24cm (reduces mono depth breathing)
            if ext_wrist_hmd is not None and hmd_pose_valid:
                if v_dist(hmd_raw[0], ext_wrist_hmd) < 0.24:
                    dz_pull = (ext_wrist_hmd[2] - hmd_raw[0][2]) * 0.16
                    hmd_raw = [(p[0], p[1], p[2] + dz_pull) for p in hmd_raw]
            self._last_hmd_joints[side] = hmd_raw

            # Smoothly blend back from proxy (if returning to FOV) over 150ms
            alpha = max(0.0, self._handoff_alpha[side] - dt_s / 0.15)
            self._handoff_alpha[side] = alpha
            blended = (
                [v_lerp(hmd_raw[i], ext_proxy[i], alpha) for i in range(21)]
                if (alpha > 0.01 and ext_proxy is not None)
                else hmd_raw
            )
            filtered = [
                filters[i].filter(blended[i], ts_ms, cfg.filter_min_cutoff, cfg.filter_beta * (1.3 if i in (4, 8, 12) else 1.0), cfg.prediction_ms)
                for i in range(21)
            ]
            src_tag = "融合" if (ext_wrist_hmd is not None and hmd_pose_valid) else "HMD"
            return filtered, hmd_cams + (1 if ext_wrist_hmd is not None else 0), False, src_tag

        # Hand not seen by S20 FE HMD camera -> check seamless out-of-FOV handoff!
        missed_ms = ts_ms - self._last_hmd_hand_ms[side]
        if cfg.enable_out_of_fov_handoff and ext_proxy is not None and missed_ms >= 90.0:
            alpha = min(1.0, self._handoff_alpha[side] + dt_s / 0.16)
            self._handoff_alpha[side] = alpha
            prev_hmd = self._last_hmd_joints[side]
            blended = (
                [v_lerp(prev_hmd[i], ext_proxy[i], alpha) for i in range(21)]
                if (prev_hmd is not None and alpha < 0.99)
                else ext_proxy
            )
            filtered = [
                filters[i].filter(blended[i], ts_ms, cfg.filter_min_cutoff * 0.85, cfg.filter_beta * 0.8, cfg.prediction_ms * 0.5)
                for i in range(21)
            ]
            return filtered, 1, True, "外置接管"

        # Short <90ms dropout grace hold to avoid 1-frame flicker
        if missed_ms < 90.0 and self._last_hmd_joints[side] is not None:
            return self._last_hmd_joints[side], 1, False, "HMD"

        return None, 0, False, "無"

    def _solve_raw_headset_hand(
        self, side: str, observations: Dict[str, CameraObservation], cfg: StudioConfig
    ) -> Tuple[Optional[List[Vec3]], int]:
        roles = []
        for r in ("phone_ultrawide", "phone_main"):
            obs = observations.get(r)
            if not obs or obs.mount == "desk":
                continue
            h2d = obs.left_hand_2d if side == "left" else obs.right_hand_2d
            if h2d and len(h2d) == 21:
                roles.append(r)
        if not roles:
            return None, 0

        rel = np.zeros((21, 3), dtype=np.float64)
        w3d_sum = 0.0
        for r in roles:
            obs = observations[r]
            w3d = obs.left_hand_world_3d if side == "left" else obs.right_hand_world_3d
            if not w3d or len(w3d) < 21:
                continue
            w = cfg.phone_main_focal_weight if r == "phone_main" else 1.0
            arr = np.array(w3d, dtype=np.float64)
            rel += (arr - arr[0]) * w
            w3d_sum += w
        has_w3d = w3d_sum > 0.0
        if has_w3d:
            rel /= w3d_sum

        solved_wrist: Optional[Vec3] = None
        if has_w3d:
            ATA = np.zeros((3, 3), dtype=np.float64)
            ATb = np.zeros(3, dtype=np.float64)
            for r in roles:
                obs = observations[r]
                h2d = obs.left_hand_2d if side == "left" else obs.right_hand_2d
                fx, fy = _focal_norm(obs.fov_diag_deg or (78.0 if r == "phone_main" else 120.0), obs.aspect)
                cam_off_x = 0.018 if r == "phone_main" else 0.0
                cam_w = cfg.phone_main_focal_weight if r == "phone_main" else 1.0
                for i in range(21):
                    nx = (h2d[i].u - 0.5) / fx
                    ny = (0.5 - h2d[i].v) / fy
                    dx, dy, dz_hmd = rel[i]
                    dz_cam = -dz_hmd
                    w = cam_w * (2.0 if i in (0, 5, 9, 13, 17) else 0.8)
                    row_x = np.array([1.0, 0.0, -nx])
                    rhs_x = nx * dz_cam - dx + cam_off_x
                    row_y = np.array([0.0, 1.0, -ny])
                    rhs_y = ny * dz_cam - dy
                    ATA += w * (np.outer(row_x, row_x) + np.outer(row_y, row_y))
                    ATb += w * (row_x * rhs_x + row_y * rhs_y)
            if abs(np.linalg.det(ATA)) > 1e-8:
                sol = np.linalg.solve(ATA, ATb)
                if np.all(np.isfinite(sol)):
                    zc = max(0.14, min(1.05, float(sol[2])))
                    solved_wrist = (float(sol[0]), float(sol[1]), -0.04 - zc)

        first_obs = observations[roles[0]]
        first_2d = first_obs.left_hand_2d if side == "left" else first_obs.right_hand_2d
        fx, fy = _focal_norm(first_obs.fov_diag_deg or (78.0 if roles[0] == "phone_main" else 120.0), first_obs.aspect)
        if solved_wrist is None:
            palm_span = max(0.03, math.hypot(first_2d[5].u - first_2d[17].u, first_2d[5].v - first_2d[17].v))
            zc = max(0.16, min(0.95, (0.084 * fx) / palm_span))
            solved_wrist = (((first_2d[0].u - 0.5) / fx) * zc, ((0.5 - first_2d[0].v) / fy) * zc, -0.04 - zc)

        wrist_zc = -solved_wrist[2] - 0.04
        joints: List[Vec3] = []
        for i in range(21):
            if has_w3d:
                pt = (
                    solved_wrist[0] + float(rel[i, 0]),
                    solved_wrist[1] + float(rel[i, 1]),
                    solved_wrist[2] + float(rel[i, 2]),
                )
            else:
                nx = (first_2d[i].u - 0.5) / fx
                ny = (0.5 - first_2d[i].v) / fy
                zc = max(0.12, wrist_zc + first_2d[i].z_rel * 0.14)
                pt = (nx * zc, ny * zc, -0.04 - zc)
            joints.append(pt)
        return joints, len(roles)

    def _fuse_external_hand(
        self, side: str, observations: Dict[str, CameraObservation], bases, body_wrist: Vec3,
        filters: List[Vec3OneEuroFilter], cfg: StudioConfig, ts_ms: float
    ) -> Tuple[Optional[List[Vec3]], int]:
        valid = []
        for role, obs in observations.items():
            if role not in bases:
                continue
            h2d = obs.left_hand_2d if side == "left" else obs.right_hand_2d
            if h2d and len(h2d) == 21:
                valid.append(role)
        if not valid:
            return None, 0

        f_role = valid[0]
        f_obs = observations[f_role]
        f_2d = f_obs.left_hand_2d if side == "left" else f_obs.right_hand_2d
        f_w3d = f_obs.left_hand_world_3d if side == "left" else f_obs.right_hand_world_3d
        f_base = bases[f_role]

        palm_span = max(0.025, math.hypot(f_2d[5].u - f_2d[17].u, f_2d[5].v - f_2d[17].v))
        palm_d = max(0.35, min(2.6, (0.084 * f_base[4]) / palm_span))
        anchor_d = v_dist(body_wrist, f_base[0])
        mono_d = anchor_d * 0.65 + palm_d * 0.35

        joints: List[Vec3] = []
        for i in range(21):
            rays = []
            for role in valid:
                obs = observations[role]
                h2d = obs.left_hand_2d if side == "left" else obs.right_hand_2d
                if h2d[i].visibility > 0.15:
                    rays.append(_unproject_ray(h2d[i], bases[role]))
            pt = _triangulate_rays(rays)
            if pt is None:
                o, d, _ = _unproject_ray(f_2d[i], f_base)
                rel_z = (f_w3d[i][2] - f_w3d[0][2]) if (f_w3d and len(f_w3d) == 21) else f_2d[i].z_rel * 0.12
                pt = v_add(o, v_scale(d, mono_d + rel_z))
            else:
                pt = (pt[0], pt[1] + cfg.origin_offset_y, pt[2])
            beta = cfg.filter_beta * (1.25 if i in (4, 8, 12) else 1.0)
            joints.append(filters[i].filter(pt, ts_ms, cfg.filter_min_cutoff, beta, cfg.prediction_ms))
        return joints, len(valid)


# -------------------- Valve OpenVR 31-Bone Hand Solver --------------------

class SteamVRHand31Solver:
    def __init__(self, side: str) -> None:
        self.side = side
        self.rot_filters = [QuatOneEuroFilter() for _ in range(31)]
        self.prev_pinch = {"index": False, "middle": False, "ring": False, "pinky": False}
        self.click_cand_ms: Optional[float] = None
        self.click_pressed = False
        self.ring_down_ms: Optional[float] = None
        self.ring_anchor: Optional[Vec3] = None
        self.ring_max_travel = 0.0
        self.btn_a_until_ms = 0.0

    def reset(self) -> None:
        for f in self.rot_filters:
            f.reset()
        self.click_cand_ms = None
        self.click_pressed = False
        self.ring_down_ms = None
        self.ring_anchor = None
        self.ring_max_travel = 0.0
        self.btn_a_until_ms = 0.0

    def _untracked(self) -> SolvedHand:
        default_pos = (-0.22, -0.18, -0.36) if self.side == "left" else (0.22, -0.18, -0.36)
        return SolvedHand(
            tracked=False,
            base_pos=default_pos,
            base_quat=q_identity(),
            bones_local=[((0.0, 0.0, 0.0), q_identity()) for _ in range(31)],
            pinch=PinchState(),
            active_cameras=0,
            source_tag="無",
        )

    def solve(
        self,
        joints21: Optional[List[Vec3]],
        active_cams: int,
        cfg: StudioConfig,
        ts_ms: float,
        suppress_buttons: bool = False,
        source_tag: str = "HMD",
    ) -> SolvedHand:
        if not joints21 or len(joints21) < 21:
            self.click_cand_ms = None
            self.click_pressed = False
            self.ring_down_ms = None
            self.ring_anchor = None
            return self._untracked()

        j = joints21
        wrist, idx_mcp, mid_mcp, pnk_mcp = j[0], j[5], j[9], j[17]
        palm_fwd = v_norm(v_sub(mid_mcp, wrist), (0.0, 0.0, -1.0))
        across = v_sub(pnk_mcp, idx_mcp)
        raw_n = (
            v_norm(v_cross(palm_fwd, across), (-1.0, 0.0, 0.0))
            if self.side == "right"
            else v_norm(v_cross(across, palm_fwd), (1.0, 0.0, 0.0))
        )
        z_wrist = v_norm(v_scale(palm_fwd, -1.0), (0.0, 0.0, 1.0))
        target_x = v_scale(raw_n, -1.0) if self.side == "right" else raw_n
        y_wrist = v_norm(v_cross(z_wrist, target_x), (0.0, 1.0, 0.0))
        x_wrist = v_norm(v_cross(y_wrist, z_wrist), (1.0, 0.0, 0.0))

        wrist_rot = q_from_basis(x_wrist, y_wrist, z_wrist)
        if abs(cfg.wrist_pitch_offset_deg) > 0.01:
            wrist_rot = q_mul(wrist_rot, q_from_axis_angle((1.0, 0.0, 0.0), math.radians(cfg.wrist_pitch_offset_deg)))

        w_pos: List[Vec3] = [(0.0, 0.0, 0.0)] * 31
        w_rot: List[Quat] = [q_identity()] * 31
        w_pos[0] = wrist
        w_rot[0] = wrist_rot
        w_pos[1] = wrist
        w_rot[1] = wrist_rot

        def solve_bone(p0: Vec3, p1: Vec3, p2: Optional[Vec3], is_thumb: bool) -> Quat:
            bfwd = v_norm(v_sub(p1, p0), palm_fwd)
            z_ax = v_scale(bfwd, -1.0)
            ref_x = x_wrist
            if is_thumb:
                tilt = q_from_axis_angle(palm_fwd, math.radians(-42.0 if self.side == "right" else 42.0))
                ref_x = q_rotate_vec(tilt, x_wrist)
            if p2 is not None and cfg.anti_twist_strength < 0.99:
                nd = v_norm(v_sub(p2, p1), bfwd)
                bc = v_cross(bfwd, nd)
                if math.sqrt(v_dot(bc, bc)) > 0.12:
                    hu = v_norm(bc) if v_dot(bc, y_wrist) >= 0.0 else v_norm(v_scale(bc, -1.0))
                    dyn_x = v_norm(v_cross(hu, z_ax), ref_x)
                    ref_x = v_norm(v_lerp(dyn_x, ref_x, cfg.anti_twist_strength), ref_x)
            y_ax = v_norm(v_cross(z_ax, ref_x), y_wrist)
            o_x = v_norm(v_cross(y_ax, z_ax), ref_x)
            return q_from_basis(o_x, y_ax, z_ax)

        w_pos[2], w_rot[2] = j[1], solve_bone(j[1], j[2], j[3], True)
        w_pos[3], w_rot[3] = j[2], solve_bone(j[2], j[3], j[4], True)
        w_pos[4], w_rot[4] = j[3], solve_bone(j[3], j[4], None, True)
        w_pos[5], w_rot[5] = j[4], w_rot[4]

        meta_r = max(0.05, min(0.55, cfg.metacarpal_ratio))
        for mp_base, bone_base in ((5, 6), (9, 11), (13, 16), (17, 21)):
            mcp, pip, dip, tip = j[mp_base], j[mp_base + 1], j[mp_base + 2], j[mp_base + 3]
            meta = v_lerp(wrist, mcp, meta_r)
            w_pos[bone_base], w_rot[bone_base] = meta, solve_bone(meta, mcp, pip, False)
            w_pos[bone_base + 1], w_rot[bone_base + 1] = mcp, solve_bone(mcp, pip, dip, False)
            w_pos[bone_base + 2], w_rot[bone_base + 2] = pip, solve_bone(pip, dip, tip, False)
            w_pos[bone_base + 3], w_rot[bone_base + 3] = dip, solve_bone(dip, tip, None, False)
            w_pos[bone_base + 4], w_rot[bone_base + 4] = tip, w_rot[bone_base + 3]

        for idx, src in enumerate((4, 9, 14, 19, 24)):
            w_pos[26 + idx] = w_pos[src]
            w_rot[26 + idx] = w_rot[src]

        for b in range(31):
            w_rot[b] = self.rot_filters[b].filter(w_rot[b], ts_ms, cfg.filter_min_cutoff * 1.15, cfg.filter_beta)

        tip_bones = {5, 10, 15, 20, 25}
        bones_local: List[Tuple[Vec3, Quat]] = []
        for b in range(31):
            p_idx = STEAMVR_BONE_PARENTS[b]
            if p_idx < 0:
                bones_local.append(((0.0, 0.0, 0.0), q_identity()))
            else:
                inv_p = q_invert(w_rot[p_idx])
                lpos = q_rotate_vec(inv_p, v_sub(w_pos[b], w_pos[p_idx]))
                lrot = q_identity() if b in tip_bones else q_mul(inv_p, w_rot[b])
                bones_local.append((lpos, lrot))

        if suppress_buttons:
            self.click_cand_ms = None
            self.click_pressed = False
            self.ring_down_ms = None
            self.ring_anchor = None
            pinch = PinchState()
        else:
            pinch = self._compute_pinch(j, palm_fwd, cfg, ts_ms)

        return SolvedHand(
            tracked=True,
            base_pos=wrist,
            base_quat=w_rot[0],
            bones_local=bones_local,
            pinch=pinch,
            active_cameras=active_cams,
            source_tag=source_tag,
        )

    def _compute_pinch(self, j: List[Vec3], palm_fwd: Vec3, cfg: StudioConfig, now_ms: float) -> PinchState:
        t_tip = j[4]
        index_mm = v_dist(t_tip, j[8]) * 1000.0
        middle_mm = v_dist(t_tip, j[12]) * 1000.0
        ring_mm = v_dist(t_tip, j[16]) * 1000.0
        pinky_mm = v_dist(t_tip, j[20]) * 1000.0

        def hyst(prev: bool, d: float) -> bool:
            if not prev and d <= cfg.pinch_activate_mm:
                return True
            if prev and d >= cfg.pinch_release_mm:
                return False
            return prev

        self.prev_pinch["index"] = hyst(self.prev_pinch["index"], index_mm)
        self.prev_pinch["middle"] = hyst(self.prev_pinch["middle"], middle_mm)
        self.prev_pinch["ring"] = hyst(self.prev_pinch["ring"], ring_mm)
        self.prev_pinch["pinky"] = hyst(self.prev_pinch["pinky"], pinky_mm)

        use_mid = cfg.click_pinch_finger != "index"
        click_mm = middle_mm if use_mid else index_mm
        other_mm = index_mm if use_mid else middle_mm
        click_hyst = self.prev_pinch["middle"] if use_mid else self.prev_pinch["index"]
        exclusive = (other_mm - click_mm) >= cfg.click_exclusive_margin_mm

        if not self.click_pressed:
            if click_hyst and exclusive:
                if self.click_cand_ms is None:
                    self.click_cand_ms = now_ms
                if (now_ms - self.click_cand_ms) >= cfg.click_hold_ms:
                    self.click_pressed = True
            else:
                self.click_cand_ms = None
        elif not click_hyst:
            self.click_pressed = False
            self.click_cand_ms = None

        joy = (0.0, 0.0)
        if self.prev_pinch["ring"] and not self.click_pressed:
            if self.ring_down_ms is None or self.ring_anchor is None:
                self.ring_down_ms = now_ms
                self.ring_max_travel = 0.0
                self.ring_anchor = j[0]
            else:
                dx = (j[0][0] - self.ring_anchor[0]) / 0.12
                dz = -(j[0][2] - self.ring_anchor[2]) / 0.12
                mag = math.hypot(dx, dz)
                self.ring_max_travel = max(self.ring_max_travel, mag)
                if mag > 0.15:
                    joy = (max(-1.0, min(1.0, dx)), max(-1.0, min(1.0, dz)))
        else:
            if self.ring_down_ms is not None:
                if (now_ms - self.ring_down_ms) < 350.0 and self.ring_max_travel < 0.15:
                    self.btn_a_until_ms = now_ms + 120.0
            self.ring_down_ms = None
            self.ring_anchor = None

        def curl(mcp: Vec3, pip: Vec3, tip: Vec3) -> float:
            d1 = v_norm(v_sub(pip, mcp), palm_fwd)
            d2 = v_norm(v_sub(tip, pip), palm_fwd)
            return max(0.0, min(1.0, (1.0 - max(-1.0, min(1.0, v_dot(d1, d2)))) * 0.75))

        curls = (
            curl(j[1], j[2], j[4]),
            curl(j[5], j[6], j[8]),
            curl(j[9], j[10], j[12]),
            curl(j[13], j[14], j[16]),
            curl(j[17], j[18], j[20]),
        )
        return PinchState(
            index_mm=index_mm,
            middle_mm=middle_mm,
            ring_mm=ring_mm,
            pinky_mm=pinky_mm,
            click_pressed=self.click_pressed,
            button_a=now_ms < self.btn_a_until_ms,
            button_b=self.prev_pinch["pinky"] and not self.click_pressed,
            joystick_xy=joy,
            curl=curls,
        )


# -------------------- Blind In-VR Recenter Gesture Detector --------------------

class BlindRecenterDetector:
    """
    Detects holding Ring + Pinky pinched to Thumb on BOTH hands simultaneously for 2.5 seconds
    (while Index & Middle are relaxed) so a user wearing the headset can recenter Head 6DoF without a keyboard.
    """

    def __init__(self, hold_ms: float = 2500.0, cooldown_ms: float = 5000.0) -> None:
        self.hold_ms = hold_ms
        self.cooldown_ms = cooldown_ms
        self._start_ms: Optional[float] = None
        self._cooldown_until_ms: float = 0.0

    def update(self, left: SolvedHand, right: SolvedHand, now_ms: float) -> Tuple[bool, float]:
        if now_ms < self._cooldown_until_ms:
            self._start_ms = None
            return False, 0.0

        def is_recenter_pose(h: SolvedHand) -> bool:
            if not h.tracked or h.source_tag == "外置接管":
                return False
            p = h.pinch
            return (p.ring_mm < 30.0) and (p.pinky_mm < 32.0) and (p.middle_mm > 36.0) and (p.index_mm > 36.0)

        if is_recenter_pose(left) and is_recenter_pose(right):
            if self._start_ms is None:
                self._start_ms = now_ms
            elapsed = now_ms - self._start_ms
            prog = min(1.0, elapsed / self.hold_ms)
            if elapsed >= self.hold_ms:
                self._start_ms = None
                self._cooldown_until_ms = now_ms + self.cooldown_ms
                return True, 1.0
            return False, prog
        self._start_ms = None
        return False, 0.0


# -------------------- 7-Point FBT Solver --------------------

class FullBodyTrackerSolver:
    def __init__(self) -> None:
        self.rot_filters: Dict[str, QuatOneEuroFilter] = {}

    def reset(self) -> None:
        for f in self.rot_filters.values():
            f.reset()

    def _smooth(self, name: str, q: Quat, ts_ms: float, cfg: StudioConfig) -> Quat:
        if name not in self.rot_filters:
            self.rot_filters[name] = QuatOneEuroFilter()
        return self.rot_filters[name].filter(q, ts_ms, cfg.filter_min_cutoff, cfg.filter_beta)

    def solve(self, body33: List[Vec3], body_tracked: bool, cfg: StudioConfig, ts_ms: float) -> Tuple[List[TrackerPose], Vec3]:
        if not body_tracked or cfg.fbt_mode == "off":
            off = [TrackerPose(False, (0.0, 0.0, 0.0), q_identity()) for _ in range(7)]
            return off, (0.0, 1.55, 0.0)

        ear_mid = v_lerp(body33[7], body33[8], 0.5)
        head_6dof = v_lerp(ear_mid, body33[0], 0.35)

        l_hip, r_hip = body33[23], body33[24]
        waist_pos = v_lerp(l_hip, r_hip, 0.5)
        sh_mid = v_lerp(body33[11], body33[12], 0.5)
        hip_r = v_norm(v_sub(r_hip, l_hip), (1.0, 0.0, 0.0))
        spine_u = v_norm(v_sub(sh_mid, waist_pos), (0.0, 1.0, 0.0))
        pelvis_b = v_norm(v_cross(hip_r, spine_u), (0.0, 0.0, 1.0))
        o_hip_r = v_norm(v_cross(spine_u, pelvis_b), (1.0, 0.0, 0.0))
        waist_q = self._smooth("waist", q_from_basis(o_hip_r, spine_u, pelvis_b), ts_ms, cfg)

        def foot_q(ankle: Vec3, heel: Vec3, toe: Vec3, knee: Vec3, role: str) -> Quat:
            ff = v_norm(v_sub(toe, heel), (0.0, 0.0, -1.0))
            fb = v_scale(ff, -1.0)
            su = v_norm(v_sub(knee, ankle), (0.0, 1.0, 0.0))
            fr = v_norm(v_cross(su, fb), (1.0, 0.0, 0.0))
            fu = v_norm(v_cross(fb, fr), (0.0, 1.0, 0.0))
            return self._smooth(role, q_from_basis(fr, fu, fb), ts_ms, cfg)

        def limb_q(prox: Vec3, joint: Vec3, dist: Vec3, fb_r: Vec3, role: str) -> Quat:
            lu = v_norm(v_sub(prox, dist), (0.0, 1.0, 0.0))
            bc = v_cross(v_sub(prox, joint), v_sub(dist, joint))
            ra = v_norm(bc, fb_r) if math.sqrt(v_dot(bc, bc)) > 0.03 else fb_r
            ba = v_norm(v_cross(ra, lu), (0.0, 0.0, 1.0))
            orr = v_norm(v_cross(lu, ba), fb_r)
            return self._smooth(role, q_from_basis(orr, lu, ba), ts_ms, cfg)

        en_elbows = cfg.fbt_mode in ("5_point", "7_point")
        en_knees = cfg.fbt_mode == "7_point"

        trackers = [
            TrackerPose(True, waist_pos, waist_q),
            TrackerPose(True, body33[27], foot_q(body33[27], body33[29], body33[31], body33[25], "lfoot")),
            TrackerPose(True, body33[28], foot_q(body33[28], body33[30], body33[32], body33[26], "rfoot")),
            TrackerPose(en_elbows, body33[13], limb_q(body33[11], body33[13], body33[15], (1.0, 0.0, 0.0), "lelbow")),
            TrackerPose(en_elbows, body33[14], limb_q(body33[12], body33[14], body33[16], (1.0, 0.0, 0.0), "relbow")),
            TrackerPose(en_knees, body33[25], limb_q(l_hip, body33[25], body33[27], o_hip_r, "lknee")),
            TrackerPose(en_knees, body33[26], limb_q(r_hip, body33[26], body33[28], o_hip_r, "rknee")),
        ]
        return trackers, head_6dof


# -------------------- SteamVR Verification Simulator --------------------

def generate_simulator_hands(ts_ms: float, pinch_middle: bool = True) -> Tuple[List[Vec3], List[Vec3]]:
    """Procedural animated hands in HMD space so user can verify SteamVR connection without cameras."""
    t = ts_ms * 0.001

    def make_hand(side: str, phase_off: float) -> List[Vec3]:
        sign = 1.0 if side == "right" else -1.0
        wrist = (
            0.20 * sign + math.sin(t * 1.4 + phase_off) * 0.04,
            -0.14 + math.cos(t * 1.7 + phase_off) * 0.03,
            -0.42 + math.sin(t * 1.1 + phase_off) * 0.03,
        )
        pinch_curl = max(0.0, math.sin(t * 2.2 + phase_off)) ** 3
        pts: List[Vec3] = [(0.0, 0.0, 0.0)] * 21
        pts[0] = wrist

        def to_w(lx: float, ly: float, lz: float) -> Vec3:
            return (wrist[0] + lx, wrist[1] + ly, wrist[2] + lz)

        inward = 0.018 + pinch_curl * 0.024
        pts[1] = to_w(-0.026 * sign, 0.024, -0.010)
        pts[2] = to_w((-0.040 + pinch_curl * 0.012) * sign, 0.048, -0.022 - pinch_curl * 0.012)
        pts[3] = to_w((-0.042 + inward * 0.7) * sign, 0.068 - pinch_curl * 0.006, -0.036 - pinch_curl * 0.018)
        pts[4] = to_w((-0.036 + inward * 1.05) * sign, 0.084 - pinch_curl * 0.014, -0.048 - pinch_curl * 0.024)

        specs = [
            (-0.024 * sign, (0.036, 0.024, 0.017), 0.072, 0.0, not pinch_middle),
            (-0.007 * sign, (0.041, 0.027, 0.018), 0.078, 0.6, pinch_middle),
            (0.010 * sign, (0.038, 0.025, 0.017), 0.074, 1.2, False),
            (0.026 * sign, (0.031, 0.020, 0.015), 0.066, 1.8, False),
        ]
        for fi, (x_off, lens, mcp_y, ph, is_click) in enumerate(specs):
            base = 5 + fi * 4
            wave = (math.sin(t * 1.6 - ph) * 0.5 + 0.5) * 0.3
            c = max(wave * 0.3, pinch_curl * 0.88) if is_click else wave
            cx, cy, cz = x_off, mcp_y, -0.015
            pts[base] = to_w(cx, cy, cz)
            pitch = 0.22 + c * 0.85
            for seg in range(3):
                l = lens[seg]
                cy += math.cos(pitch) * l
                cz -= math.sin(pitch) * l
                pts[base + 1 + seg] = to_w(cx, cy, cz)
                pitch += 0.16 + c * 0.65

        tip_i = 12 if pinch_middle else 8
        if pinch_curl > 0.65:
            bl = (pinch_curl - 0.65) / 0.35
            mid = v_lerp(pts[4], pts[tip_i], 0.5)
            pts[4] = v_lerp(pts[4], (mid[0] - 0.004 * sign, mid[1] - 0.003, mid[2]), bl)
            pts[tip_i] = v_lerp(pts[tip_i], (mid[0] + 0.004 * sign, mid[1] + 0.003, mid[2]), bl)
        return pts

    return make_hand("left", 0.0), make_hand("right", 1.4)


# -------------------- 2092-Byte SharedVRPacket Packing --------------------

def pack_shared_vr_packet(
    sequence: int,
    left: SolvedHand,
    right: SolvedHand,
    trackers: List[TrackerPose],
    head_6dof: Vec3,
    hands_head_relative: bool,
    cfg: StudioConfig,
) -> bytes:
    flags = 0
    if left.tracked:
        flags |= FLAG_LEFT_TRACKED
    if right.tracked:
        flags |= FLAG_RIGHT_TRACKED
    if cfg.legacy_controller_emulation:
        flags |= FLAG_LEGACY_EMULATION
    if cfg.enable_trinus_head_6dof:
        flags |= FLAG_TRINUS_HEAD_6DOF
    if hands_head_relative:
        flags |= FLAG_HANDS_HEAD_RELATIVE
    if cfg.pinch_buttons_in_skeletal:
        flags |= FLAG_PINCH_BUTTONS
    if cfg.show_controller_model:
        flags |= FLAG_SHOW_CONTROLLER_MODEL

    floats: List[float] = [head_6dof[0], head_6dof[1], head_6dof[2]]

    def append_hand(h: SolvedHand) -> None:
        floats.extend(h.base_pos)
        floats.extend(h.base_quat)
        for pos, quat in h.bones_local:
            floats.extend(pos)
            floats.extend(quat)
        trig = 1.0 if h.pinch.click_pressed else 0.0
        grip = sum(h.pinch.curl[2:5]) / 3.0 if cfg.legacy_controller_emulation else 0.0
        floats.extend([
            trig,
            grip,
            1.0 if h.pinch.button_a else 0.0,
            1.0 if h.pinch.button_b else 0.0,
            h.pinch.joystick_xy[0],
            h.pinch.joystick_xy[1],
        ])

    append_hand(left)
    append_hand(right)

    for i in range(7):
        tr = trackers[i] if i < len(trackers) else TrackerPose(False, (0.0, 0.0, 0.0), q_identity())
        floats.append(1.0 if tr.active else 0.0)
        floats.extend(tr.pos)
        floats.extend(tr.quat)

    raw = struct.pack(f"<4I{len(floats)}f", PACKET_MAGIC, PACKET_VERSION, sequence & 0xFFFFFFFF, flags, *floats)
    assert len(raw) == PACKET_BYTE_LEN, f"Expected {PACKET_BYTE_LEN} bytes, got {len(raw)}"
    return raw
