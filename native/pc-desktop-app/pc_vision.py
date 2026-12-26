"""
Native PC MediaPipe Tasks Vision engine + OpenCV webcam (Anker PowerConf C300) capture.
v2.0 upgrades:
  - Supports Hand-only, Pose-only, or Hand+Pose detectors per stream (saves 50% PC CPU on Desk A54 & 60fps C300).
  - Keeps a 300ms temporal ring buffer for C300 so 60fps USB C300 aligns cleanly with 30fps Wi-Fi A54.
  - Uses `model_asset_buffer` (loaded via Python Unicode I/O) so Chinese Windows paths NEVER fail.
"""

from collections import deque
from pathlib import Path
import sys
import threading
import time
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from math_kinematics import CameraObservation, Landmark2D, Vec3


def find_models_dir() -> Optional[Path]:
    candidates = []
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", "")
        if meipass:
            candidates.append(Path(meipass) / "models")
        candidates.append(Path(sys.executable).resolve().parent / "models")
    here = Path(__file__).resolve()
    candidates.append(here.parent / "models")
    if len(here.parents) > 2:
        candidates.append(here.parents[2] / "native" / "android-dualcam-sender" / "app" / "src" / "main" / "assets")
    for c in candidates:
        if (c / "hand_landmarker.task").exists():
            return c
    return None


class MediaPipeStreamDetector:
    """Dedicated Hand and/or Pose Landmarker for a single video stream."""

    def __init__(self, hand_model_bytes: Optional[bytes] = None, pose_model_bytes: Optional[bytes] = None) -> None:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        self._mp = mp
        self._last_ts = 0
        self._lock = threading.Lock()

        self.hand_detector = None
        if hand_model_bytes:
            h_opts = mp_vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_buffer=hand_model_bytes),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.45,
                min_hand_presence_confidence=0.45,
                min_tracking_confidence=0.45,
            )
            self.hand_detector = mp_vision.HandLandmarker.create_from_options(h_opts)

        self.pose_detector = None
        if pose_model_bytes:
            p_opts = mp_vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_buffer=pose_model_bytes),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=0.48,
                min_pose_presence_confidence=0.48,
                min_tracking_confidence=0.48,
            )
            self.pose_detector = mp_vision.PoseLandmarker.create_from_options(p_opts)

    def detect_rgb(
        self,
        rgb: np.ndarray,
        role: str,
        mount: str,
        fov_diag_deg: float,
        fps: int,
        run_hands: bool = True,
        run_pose: bool = False,
        swap_handedness: bool = False,
        node_id: str = "",
        aligned_ts_ms: Optional[float] = None,
    ) -> CameraObservation:
        with self._lock:
            now_mono_ms = time.monotonic() * 1000.0
            ts = int(now_mono_ms)
            if ts <= self._last_ts:
                ts = self._last_ts + 1
            self._last_ts = ts

            h_px, w_px = rgb.shape[0], rgb.shape[1]
            aspect = float(w_px) / max(1.0, float(h_px))

            mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))

            pose_2d: Optional[List[Landmark2D]] = None
            pose_w3d: Optional[List[Vec3]] = None
            if run_pose and self.pose_detector is not None:
                p_res = self.pose_detector.detect_for_video(mp_img, ts)
                if p_res.pose_landmarks:
                    pose_2d = [
                        Landmark2D(lm.x, lm.y, lm.z, getattr(lm, "visibility", 0.9) or 0.9)
                        for lm in p_res.pose_landmarks[0]
                    ]
                if p_res.pose_world_landmarks:
                    pose_w3d = [(-lm.x, -lm.y, lm.z) for lm in p_res.pose_world_landmarks[0]]

            left_2d: Optional[List[Landmark2D]] = None
            left_w3d: Optional[List[Vec3]] = None
            right_2d: Optional[List[Landmark2D]] = None
            right_w3d: Optional[List[Vec3]] = None

            if run_hands and self.hand_detector is not None:
                h_res = self.hand_detector.detect_for_video(mp_img, ts)
                if h_res.hand_landmarks:
                    for i, lms in enumerate(h_res.hand_landmarks):
                        cat = "Right"
                        if h_res.handedness and i < len(h_res.handedness) and h_res.handedness[i]:
                            cat = h_res.handedness[i][0].category_name or "Right"
                        # Unmirrored camera (proper SO(3) rotation) swaps MediaPipe's selfie handedness
                        is_left = cat.lower() == "right"
                        if swap_handedness:
                            is_left = not is_left

                        arr2d = [Landmark2D(lm.x, lm.y, lm.z, 0.96) for lm in lms]
                        arr3d: Optional[List[Vec3]] = None
                        if h_res.hand_world_landmarks and i < len(h_res.hand_world_landmarks):
                            if mount == "headset":
                                arr3d = [(lm.x, -lm.y, -lm.z) for lm in h_res.hand_world_landmarks[i]]
                            else:
                                arr3d = [(-lm.x, -lm.y, lm.z) for lm in h_res.hand_world_landmarks[i]]

                        if is_left:
                            left_2d, left_w3d = arr2d, arr3d
                        else:
                            right_2d, right_w3d = arr2d, arr3d

            return CameraObservation(
                role=role,
                timestamp_ms=aligned_ts_ms if aligned_ts_ms is not None else now_mono_ms,
                fps=fps,
                mount=mount,
                fov_diag_deg=fov_diag_deg,
                aspect=aspect,
                node_id=node_id,
                pose_2d=pose_2d,
                pose_world_3d=pose_w3d,
                left_hand_2d=left_2d,
                left_hand_world_3d=left_w3d,
                right_hand_2d=right_2d,
                right_hand_world_3d=right_w3d,
            )

    def close(self) -> None:
        if self.hand_detector:
            try:
                self.hand_detector.close()
            except Exception:
                pass
        if self.pose_detector:
            try:
                self.pose_detector.close()
            except Exception:
                pass


class PCVisionHub:
    """Manages bundled MediaPipe model bytes, local C300 60fps capture + ring buffer, and PC-offload phone detectors."""

    def __init__(self) -> None:
        self.hand_bytes: Optional[bytes] = None
        self.pose_bytes: Optional[bytes] = None
        self.models_error: Optional[str] = None
        self._detectors: Dict[str, MediaPipeStreamDetector] = {}
        self._det_lock = threading.Lock()

        # Local C300 webcam worker state
        self._cam_thread: Optional[threading.Thread] = None
        self._cam_stop = threading.Event()
        self._cam_lock = threading.Lock()
        self.latest_c300_obs: Optional[CameraObservation] = None
        self.c300_ring: Deque[CameraObservation] = deque(maxlen=20)
        self.latest_c300_rgb: Optional[np.ndarray] = None
        self.c300_status: str = "未開啟"
        self.c300_fps: int = 0
        self.flip_c300_h: bool = False
        self.swap_hands: bool = False
        self.c300_run_hands: bool = False  # False when S20 FE handles HMD hands -> unlocks full 60fps Pose on C300!

        self._load_models()

    def _load_models(self) -> None:
        mdir = find_models_dir()
        if not mdir:
            self.models_error = "找不到 MediaPipe 模型檔 (models/hand_landmarker.task)"
            return
        try:
            self.hand_bytes = (mdir / "hand_landmarker.task").read_bytes()
            pose_p = mdir / "pose_landmarker_lite.task"
            if pose_p.exists():
                self.pose_bytes = pose_p.read_bytes()
        except Exception as exc:
            self.models_error = f"讀取模型失敗: {exc}"

    def get_detector(self, key: str, with_hands: bool = True, with_pose: bool = False) -> Optional[MediaPipeStreamDetector]:
        if with_hands and not self.hand_bytes:
            return None
        if with_pose and not self.pose_bytes and not with_hands:
            return None
        cache_key = f"{key}:h{int(with_hands)}p{int(with_pose)}"
        with self._det_lock:
            det = self._detectors.get(cache_key)
            if det is None:
                det = MediaPipeStreamDetector(
                    hand_model_bytes=self.hand_bytes if with_hands else None,
                    pose_model_bytes=self.pose_bytes if with_pose else None,
                )
                self._detectors[cache_key] = det
            return det

    def start_pc_camera(self, cam_index: int) -> None:
        self.stop_pc_camera()
        self._cam_stop.clear()
        self._cam_thread = threading.Thread(
            target=self._c300_loop, args=(cam_index,), daemon=True, name="C300Capture"
        )
        self._cam_thread.start()

    def stop_pc_camera(self) -> None:
        self._cam_stop.set()
        if self._cam_thread and self._cam_thread.is_alive():
            self._cam_thread.join(timeout=1.5)
        self._cam_thread = None
        with self._cam_lock:
            self.latest_c300_obs = None
            self.c300_ring.clear()
            self.latest_c300_rgb = None
            self.c300_fps = 0
        self.c300_status = "未開啟"

    def _c300_loop(self, cam_index: int) -> None:
        self.c300_status = f"開啟攝影機 #{cam_index}..."
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        cap = cv2.VideoCapture(cam_index, backend)
        if not cap.isOpened():
            self.c300_status = f"無法開啟攝影機 #{cam_index}"
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 60)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        det = self.get_detector("c300_wide", with_hands=True, with_pose=True)
        if not det:
            self.c300_status = self.models_error or "模型未載入"
            cap.release()
            return

        frames = 0
        t0 = time.monotonic()
        fps = 60
        self.c300_status = f"運行中 (#{cam_index})"

        while not self._cam_stop.is_set():
            ok, bgr = cap.read()
            if not ok or bgr is None:
                time.sleep(0.008)
                continue
            capture_ts_ms = time.monotonic() * 1000.0 - 8.0  # ~8ms USB UVC pipeline offset
            if self.flip_c300_h:
                bgr = cv2.flip(bgr, 1)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            obs = det.detect_rgb(
                rgb,
                role="c300_wide",
                mount="desk",
                fov_diag_deg=115.0,
                fps=fps,
                run_hands=self.c300_run_hands,
                run_pose=True,
                swap_handedness=self.swap_hands,
                node_id="PC-C300",
                aligned_ts_ms=capture_ts_ms,
            )
            frames += 1
            now = time.monotonic()
            if now - t0 >= 1.0:
                fps = max(1, int(frames / (now - t0)))
                frames = 0
                t0 = now
                mode_tag = "全身+手" if self.c300_run_hands else "全身60Hz"
                self.c300_fps = fps
                self.c300_status = f"C300 #{cam_index} · {fps} FPS ({mode_tag})"
            with self._cam_lock:
                self.latest_c300_obs = obs
                self.c300_ring.append(obs)
                self.latest_c300_rgb = rgb

        cap.release()
        self.c300_fps = 0
        self.c300_status = "已關閉"

    def get_latest_c300(self) -> Tuple[Optional[CameraObservation], Optional[np.ndarray]]:
        with self._cam_lock:
            return self.latest_c300_obs, self.latest_c300_rgb

    def get_c300_ring_snapshot(self) -> List[CameraObservation]:
        with self._cam_lock:
            return list(self.c300_ring)

    def close(self) -> None:
        self.stop_pc_camera()
        with self._det_lock:
            for d in self._detectors.values():
                d.close()
            self._detectors.clear()
