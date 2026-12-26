"""
Native Windows Desktop GUI for MediaPipe VR Studio v2.0 (Zero web browser required).
Features:
  - Multi-Node Hub UI: Galaxy S20 FE (HMD 60fps Hands) + Galaxy A54 (Desk 5GHz Hotspot & 30fps Pose) + Anker C300 (60fps USB)
  - Zero-Firewall Reverse-Connect auto-discovery + manual outbound phone IP connect + one-click firewall helper
  - 10-second blind boardless standing calibration for AG32C high/low diagonal stereo baseline with Phone TTS + Vibration feedback (for speakerless PCs!)
  - Seamless Inside-Out <-> Outside-In hand handoff & 2.5s blind in-VR recenter gesture
"""

from dataclasses import asdict
import json
import os
from pathlib import Path
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageTk

from math_kinematics import (
    BlindRecenterDetector,
    CameraObservation,
    FullBodyTrackerSolver,
    MultiCameraFusionEngine,
    SolvedHand,
    SteamVRHand31Solver,
    StudioConfig,
    calibrate_external_camera_from_standing_samples,
    generate_simulator_hands,
    pack_shared_vr_packet,
)
from pc_vision import PCVisionHub
from phone_receiver import PhoneMultiNodeHub, PhoneNodeSnapshot
from steamvr_manager import (
    DriverLiveStatus,
    SteamVRDiagnostics,
    SteamVRSharedMemoryBridge,
    check_windows_firewall_opened,
    get_steamvr_diagnostics,
    install_or_repair_steamvr_driver,
    open_windows_firewall_ports,
    uninstall_steamvr_driver,
)
from version import APP_VERSION, DISPLAY_VERSION

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]

POSE_CONNECTIONS = [
    (11, 12), (11, 23), (12, 24), (23, 24),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (0, 11), (0, 12),
]

BG = "#0b1120"
CARD = "#151f32"
CARD2 = "#1e293b"
FG = "#f1f5f9"
MUTED = "#94a3b8"
TEAL = "#14b8a6"
SKY = "#38bdf8"
AMBER = "#f59e0b"
GREEN = "#10b981"
RED = "#ef4444"
PURPLE = "#a855f7"


def _config_path() -> Path:
    base = Path(os.environ.get("APPDATA", Path.home() / ".config"))
    p = base / "MediaPipeVRStudio"
    p.mkdir(parents=True, exist_ok=True)
    return p / "config.json"


def load_config() -> StudioConfig:
    cfg = StudioConfig()
    p = _config_path()
    if p.exists():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            for k, v in raw.items():
                if hasattr(cfg, k):
                    setattr(cfg, k, v)
        except Exception:
            pass
    return cfg


def save_config(cfg: StudioConfig) -> None:
    try:
        _config_path().write_text(json.dumps(asdict(cfg), indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


class MediaPipeVRDesktopApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title(f"MediaPipe VR Studio {DISPLAY_VERSION} — 多機混合動捕原生控制台")
        self.root.geometry("1240x780")
        self.root.minsize(1080, 700)
        self.root.configure(bg=BG)

        self.cfg = load_config()
        self.cfg_lock = threading.Lock()

        self.bridge = SteamVRSharedMemoryBridge()
        self.vision_hub = PCVisionHub()
        self.phone_hub = PhoneMultiNodeHub(self.vision_hub)
        self.fusion = MultiCameraFusionEngine()
        self.left_solver = SteamVRHand31Solver("left")
        self.right_solver = SteamVRHand31Solver("right")
        self.fbt_solver = FullBodyTrackerSolver()
        self.recenter_detector = BlindRecenterDetector()

        self._sync_hub_flags()
        self.phone_hub.start()
        for raw_ip in self.cfg.manual_phone_ips.split(","):
            if raw_ip.strip():
                self.phone_hub.connect_manual_phone(raw_ip.strip())
        if self.cfg.enable_pc_camera:
            self.vision_hub.start_pc_camera(self.cfg.pc_camera_index)

        # Shared telemetry read by UI timer
        self._stop = threading.Event()
        self._state_lock = threading.Lock()
        self._latest_left: Optional[SolvedHand] = None
        self._latest_right: Optional[SolvedHand] = None
        self._latest_obs: Dict[str, CameraObservation] = {}
        self._latest_stereo_fbt: bool = False
        self._latest_body_tracked: bool = False
        self._latest_recenter_prog: float = 0.0
        self._latest_driver_status = DriverLiveStatus()
        self._latest_diag = get_steamvr_diagnostics()
        self._fw_opened = check_windows_firewall_opened()
        self._pipeline_fps = 0
        self._head_origin: Optional[Tuple[float, float, float]] = None
        self._latest_freepie_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._preview_photo: Optional[ImageTk.PhotoImage] = None

        # Calibration session state
        self._calib_lock = threading.Lock()
        self._calib_active = False
        self._calib_capturing = False
        self._calib_c300_samples: List[CameraObservation] = []
        self._calib_desk_samples: List[CameraObservation] = []
        self._calib_status_text = self._format_calib_summary()

        self._build_styles()
        self._build_layout()

        self._worker = threading.Thread(target=self._tracking_loop, daemon=True, name="Tracking60Hz")
        self._worker.start()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._ui_tick()
        self._diag_tick()

    def _sync_hub_flags(self) -> None:
        self.phone_hub.flip_hmd_h = self.cfg.flip_phone_h
        self.phone_hub.flip_desk_h = self.cfg.flip_desk_h
        self.phone_hub.swap_hands = self.cfg.swap_hands
        self.vision_hub.flip_c300_h = self.cfg.flip_c300_h
        self.vision_hub.swap_hands = self.cfg.swap_hands

    def _format_calib_summary(self) -> str:
        c = self.cfg
        if c.calibrated:
            return (
                f"已校正 (身高 {c.player_height_meters:.2f}m)\n"
                f"C300: X{c.c300_pos[0]:+.2f}m 高{c.c300_pos[1]:.2f}m Z{c.c300_pos[2]:+.2f}m\n"
                f"A54 : X{c.desk_pos[0]:+.2f}m 高{c.desk_pos[1]:.2f}m Z{c.desk_pos[2]:+.2f}m"
            )
        side_txt = "AG32C 左側" if c.desk_phone_side == "left" else "AG32C 右側"
        return f"尚未執行自動校正（使用 AG32C 預設：C300 高 1.32m + A54 {side_txt} 高 0.86m）"

    def _build_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", background=CARD, foreground=MUTED, padding=(10, 6), font=("Microsoft JhengHei UI", 9, "bold"))
        style.map("TNotebook.Tab", background=[("selected", CARD2)], foreground=[("selected", SKY)])

    def _build_layout(self) -> None:
        # ---------- Top Status Header ----------
        header = tk.Frame(self.root, bg=CARD, height=56, padx=14, pady=8)
        header.pack(fill=tk.X)

        title_box = tk.Frame(header, bg=CARD)
        title_box.pack(side=tk.LEFT)
        tk.Label(
            title_box,
            text=f"MediaPipe VR Studio  {DISPLAY_VERSION}",
            bg=CARD, fg=FG, font=("Microsoft JhengHei UI", 13, "bold"),
        ).pack(anchor=tk.W)
        tk.Label(
            title_box,
            text="v2.0 三機混合動捕 · S20 FE 頭顯 60fps 手追 + A54 桌面熱點雙目全身 + AG32C 無喇叭手機語音震動回饋",
            bg=CARD, fg=MUTED, font=("Microsoft JhengHei UI", 8),
        ).pack(anchor=tk.W)

        badges = tk.Frame(header, bg=CARD)
        badges.pack(side=tk.RIGHT)
        self.lbl_steamvr_badge = self._make_badge(badges, "● SteamVR 檢查中", AMBER)
        self.lbl_hmd_node_badge = self._make_badge(badges, "● 頭顯HMD: 等待", MUTED)
        self.lbl_desk_node_badge = self._make_badge(badges, "● 桌面A54: 等待", MUTED)
        self.lbl_fbt_badge = self._make_badge(badges, "● 全身: 無", MUTED)
        self.lbl_fps_badge = self._make_badge(badges, "0 Hz", SKY)

        # ---------- Main Two-Column Body ----------
        body = tk.Frame(self.root, bg=BG, padx=12, pady=10)
        body.pack(fill=tk.BOTH, expand=True)

        # Left column: Live Video / Skeleton Canvas + Pinch Bars + Quick Actions
        left = tk.Frame(body, bg=BG)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))

        preview_card = tk.Frame(left, bg=CARD, padx=10, pady=10)
        preview_card.pack(fill=tk.BOTH, expand=True)

        p_hdr = tk.Frame(preview_card, bg=CARD)
        p_hdr.pack(fill=tk.X, pady=(0, 6))
        self.lbl_preview_title = tk.Label(
            p_hdr, text="即時鏡頭與骨架預覽", bg=CARD, fg=SKY, font=("Microsoft JhengHei UI", 10, "bold")
        )
        self.lbl_preview_title.pack(side=tk.LEFT)
        self.preview_src_var = tk.StringVar(value="auto")
        for val, txt in (("auto", "自動"), ("hmd", "頭顯 S20FE"), ("desk", "桌面 A54"), ("c300", "電腦 C300")):
            tk.Radiobutton(
                p_hdr, text=txt, value=val, variable=self.preview_src_var,
                bg=CARD, fg=FG, selectcolor=CARD2, activebackground=CARD, activeforeground=SKY,
                font=("Microsoft JhengHei UI", 8),
            ).pack(side=tk.RIGHT, padx=3)

        self.preview_label = tk.Label(preview_card, bg="#050914", text="等待手機節點自動連入（免設防火牆）或開啟測試模擬器...", fg=MUTED)
        self.preview_label.pack(fill=tk.BOTH, expand=True)

        # Pinch + Hybrid Handoff telemetry card
        pinch_card = tk.Frame(left, bg=CARD, padx=12, pady=8)
        pinch_card.pack(fill=tk.X, pady=(8, 0))
        self.lbl_left_pinch = tk.Label(pinch_card, text="左手：未偵測", bg=CARD, fg=TEAL, font=("Consolas", 10, "bold"), anchor=tk.W)
        self.lbl_left_pinch.pack(fill=tk.X)
        self.lbl_right_pinch = tk.Label(pinch_card, text="右手：未偵測", bg=CARD, fg=SKY, font=("Consolas", 10, "bold"), anchor=tk.W)
        self.lbl_right_pinch.pack(fill=tk.X, pady=(2, 0))

        # Quick Actions Bar
        qbar = tk.Frame(left, bg=BG, pady=8)
        qbar.pack(fill=tk.X)
        self._btn(qbar, "安裝／修復 SteamVR 驅動", "#2563eb", self._cmd_install_driver).pack(side=tk.LEFT, padx=(0, 6))
        self.btn_calib_quick = self._btn(qbar, "10秒戴頭顯自動校正（手機報時震動）", "#0284c7", self._cmd_start_calibration)
        self.btn_calib_quick.pack(side=tk.LEFT, padx=(0, 6))
        self.btn_sim = self._btn(qbar, "開啟測試模擬器", "#0d9488", self._cmd_toggle_sim)
        self.btn_sim.pack(side=tk.LEFT, padx=(0, 6))
        self._btn(qbar, "放行防火牆", "#7c3aed", self._cmd_open_firewall).pack(side=tk.LEFT)

        # Right column: Tabbed Inspector
        right = tk.Frame(body, bg=BG, width=460)
        right.pack(side=tk.RIGHT, fill=tk.Y)
        right.pack_propagate(False)

        nb = ttk.Notebook(right)
        nb.pack(fill=tk.BOTH, expand=True)

        self._build_tab_multinode(nb)
        self._build_tab_calibration_fbt(nb)
        self._build_tab_steamvr(nb)
        self._build_tab_tuning(nb)

        self._sync_quick_buttons()

    def _make_badge(self, parent: tk.Widget, text: str, color: str) -> tk.Label:
        lbl = tk.Label(parent, text=text, bg=CARD2, fg=color, padx=7, pady=4, font=("Microsoft JhengHei UI", 8, "bold"))
        lbl.pack(side=tk.LEFT, padx=3)
        return lbl

    def _btn(self, parent: tk.Widget, text: str, bg: str, cmd) -> tk.Button:
        return tk.Button(
            parent, text=text, bg=bg, fg="#ffffff", activebackground=bg, activeforeground="#ffffff",
            relief=tk.FLAT, padx=9, pady=6, cursor="hand2", font=("Microsoft JhengHei UI", 9, "bold"),
            command=cmd,
        )

    # -------------------- Tab 1: Multi-Node Zero-Firewall Hub --------------------

    def _build_tab_multinode(self, nb: ttk.Notebook) -> None:
        tab = tk.Frame(nb, bg=CARD, padx=12, pady=10)
        nb.add(tab, text="多機連線與熱點")

        tk.Label(tab, text="1. 電腦網路與免防火牆自動掃描（A54 熱點閘道 + S20 FE）", bg=CARD, fg=SKY, font=("Microsoft JhengHei UI", 9, "bold")).pack(anchor=tk.W)
        self.lbl_net_info = tk.Label(
            tab, text="正在偵測本機 IPv4 與熱點閘道...", bg="#0b1324", fg=FG,
            padx=8, pady=6, font=("Consolas", 8), justify=tk.LEFT, anchor=tk.W,
        )
        self.lbl_net_info.pack(fill=tk.X, pady=(4, 6))

        fw_row = tk.Frame(tab, bg=CARD)
        fw_row.pack(fill=tk.X, pady=(0, 8))
        self._btn(fw_row, "一鍵放行 Windows 防火牆（備用）", "#7c3aed", self._cmd_open_firewall).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        self._btn(fw_row, "測試頭顯語音／震動", "#0284c7", self._cmd_test_phone_feedback).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0))

        tk.Label(tab, text="2. 已連線手機節點（S20 FE 頭顯 ＋ A54 桌面可同時連線）", bg=CARD, fg=SKY, font=("Microsoft JhengHei UI", 9, "bold")).pack(anchor=tk.W)
        self.nodes_box = tk.Text(
            tab, height=7, bg="#0b1324", fg=FG, relief=tk.FLAT, padx=8, pady=6,
            font=("Consolas", 8), wrap=tk.WORD, state=tk.DISABLED,
        )
        self.nodes_box.pack(fill=tk.X, pady=(4, 8))

        # Manual outbound IP connect (still bypasses Windows firewall!)
        m_row = tk.Frame(tab, bg=CARD)
        m_row.pack(fill=tk.X, pady=(0, 10))
        tk.Label(m_row, text="手動直連手機 IP:", bg=CARD, fg=MUTED, font=("Microsoft JhengHei UI", 8)).pack(side=tk.LEFT)
        self.manual_ip_var = tk.StringVar(value=self.cfg.manual_phone_ips)
        tk.Entry(
            m_row, textvariable=self.manual_ip_var, bg="#0b1324", fg=FG, insertbackground=FG,
            relief=tk.FLAT, font=("Consolas", 9),
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)
        self._btn(m_row, "主動連過去", "#0d9488", self._cmd_connect_manual_ip).pack(side=tk.RIGHT)

        tk.Label(tab, text="3. 各手機獨立算力切換（即時同步到對應手機）", bg=CARD, fg=SKY, font=("Microsoft JhengHei UI", 9, "bold")).pack(anchor=tk.W)

        hmd_row = tk.Frame(tab, bg=CARD2, padx=8, pady=5)
        hmd_row.pack(fill=tk.X, pady=(4, 4))
        tk.Label(hmd_row, text="頭顯 HMD (S20 FE):", bg=CARD2, fg=TEAL, font=("Microsoft JhengHei UI", 8, "bold")).pack(side=tk.LEFT)
        self.hmd_compute_var = tk.StringVar(value=self.cfg.hmd_compute_mode)
        for val, txt in (("phone_edge", "手機算 (推薦60fps)"), ("pc_offload", "電腦算 (傳影像)")):
            tk.Radiobutton(
                hmd_row, text=txt, value=val, variable=self.hmd_compute_var,
                bg=CARD2, fg=FG, selectcolor=CARD, activebackground=CARD2, activeforeground=SKY,
                font=("Microsoft JhengHei UI", 8), command=self._on_hmd_compute_change,
            ).pack(side=tk.LEFT, padx=4)

        desk_row = tk.Frame(tab, bg=CARD2, padx=8, pady=5)
        desk_row.pack(fill=tk.X, pady=(0, 8))
        tk.Label(desk_row, text="桌面 Desk (A54):  ", bg=CARD2, fg=SKY, font=("Microsoft JhengHei UI", 8, "bold")).pack(side=tk.LEFT)
        self.desk_compute_var = tk.StringVar(value=self.cfg.desk_compute_mode)
        for val, txt in (("pc_offload", "電腦算 (推薦低溫)"), ("phone_edge", "手機算 (省頻寬)")):
            tk.Radiobutton(
                desk_row, text=txt, value=val, variable=self.desk_compute_var,
                bg=CARD2, fg=FG, selectcolor=CARD, activebackground=CARD2, activeforeground=SKY,
                font=("Microsoft JhengHei UI", 8), command=self._on_desk_compute_change,
            ).pack(side=tk.LEFT, padx=4)

        tip = (
            "三星 A54 + S20 FE 黃金熱點接法（必讀）：\n"
            "• A54 插充電器，開 5GHz 熱點，App 選「桌面全身基地台」放 AG32C 側邊。\n"
            "• 電腦與 S20 FE 都用 Wi-Fi 連 A54 熱點（A54 勿同時開 USB 共用以免切網段）。\n"
            "• S20 FE App 選「頭顯手追節點」，開追蹤後切 Trinus VR 裝進頭顯即可！\n"
            "• 本程式會自動主動連往兩支手機的 :8770 埠，完全繞過公用網路防火牆。"
        )
        tk.Label(tab, text=tip, bg=CARD2, fg="#cbd5e1", justify=tk.LEFT, padx=10, pady=8, font=("Microsoft JhengHei UI", 8)).pack(fill=tk.BOTH, expand=True)

    # -------------------- Tab 2: AG32C Diagonal Calibration, C300 & FBT --------------------

    def _build_tab_calibration_fbt(self, nb: ttk.Notebook) -> None:
        tab = tk.Frame(nb, bg=CARD, padx=12, pady=10)
        nb.add(tab, text="空間校正與 FBT")

        tk.Label(tab, text="1. 電腦攝影機（Anker C300 夾於 AG32C 頂端）", bg=CARD, fg=SKY, font=("Microsoft JhengHei UI", 9, "bold")).pack(anchor=tk.W)
        c_row = tk.Frame(tab, bg=CARD)
        c_row.pack(fill=tk.X, pady=(2, 4))
        self.c300_enable_var = tk.BooleanVar(value=self.cfg.enable_pc_camera)
        tk.Checkbutton(
            c_row, text="啟用 C300  編號:", variable=self.c300_enable_var,
            bg=CARD, fg=FG, selectcolor=CARD2, activebackground=CARD, activeforeground=FG,
            font=("Microsoft JhengHei UI", 9), command=self._on_c300_toggle,
        ).pack(side=tk.LEFT)
        self.c300_idx_var = tk.IntVar(value=self.cfg.pc_camera_index)
        tk.Spinbox(c_row, from_=0, to=6, width=4, textvariable=self.c300_idx_var, command=self._on_c300_toggle).pack(side=tk.LEFT, padx=4)
        self.lbl_c300_status = tk.Label(c_row, text="未開啟", bg=CARD, fg=MUTED, font=("Microsoft JhengHei UI", 8))
        self.lbl_c300_status.pack(side=tk.RIGHT)

        flip_row1 = tk.Frame(tab, bg=CARD)
        flip_row1.pack(fill=tk.X)
        self.flip_phone_h_var = tk.BooleanVar(value=self.cfg.flip_phone_h)
        tk.Checkbutton(
            flip_row1, text="頭顯左右反轉", variable=self.flip_phone_h_var,
            bg=CARD, fg=AMBER, selectcolor=CARD2, activebackground=CARD, activeforeground=AMBER,
            font=("Microsoft JhengHei UI", 8, "bold"), command=self._apply_ui_cfg,
        ).pack(side=tk.LEFT)
        self.flip_desk_h_var = tk.BooleanVar(value=self.cfg.flip_desk_h)
        tk.Checkbutton(
            flip_row1, text="A54 左右反轉", variable=self.flip_desk_h_var,
            bg=CARD, fg=AMBER, selectcolor=CARD2, activebackground=CARD, activeforeground=AMBER,
            font=("Microsoft JhengHei UI", 8, "bold"), command=self._apply_ui_cfg,
        ).pack(side=tk.LEFT, padx=4)
        self.flip_c300_h_var = tk.BooleanVar(value=self.cfg.flip_c300_h)
        tk.Checkbutton(
            flip_row1, text="C300 反轉", variable=self.flip_c300_h_var,
            bg=CARD, fg=AMBER, selectcolor=CARD2, activebackground=CARD, activeforeground=AMBER,
            font=("Microsoft JhengHei UI", 8, "bold"), command=self._apply_ui_cfg,
        ).pack(side=tk.LEFT, padx=2)
        self.swap_hands_var = tk.BooleanVar(value=self.cfg.swap_hands)
        tk.Checkbutton(
            flip_row1, text="換左右手", variable=self.swap_hands_var,
            bg=CARD, fg=FG, selectcolor=CARD2, activebackground=CARD, activeforeground=FG,
            font=("Microsoft JhengHei UI", 8), command=self._apply_ui_cfg,
        ).pack(side=tk.RIGHT)

        # Boardless 3-second diagonal stereo calibration
        tk.Label(tab, text="2. AG32C 高低雙目 3 秒免棋盤格自動校正", bg=CARD, fg=SKY, font=("Microsoft JhengHei UI", 9, "bold")).pack(anchor=tk.W, pady=(10, 2))
        cal_opt = tk.Frame(tab, bg=CARD)
        cal_opt.pack(fill=tk.X)
        tk.Label(cal_opt, text="A54 擺在螢幕:", bg=CARD, fg=MUTED, font=("Microsoft JhengHei UI", 8)).pack(side=tk.LEFT)
        self.desk_side_var = tk.StringVar(value=self.cfg.desk_phone_side)
        for val, txt in (("left", "左側桌面"), ("right", "右側桌面")):
            tk.Radiobutton(
                cal_opt, text=txt, value=val, variable=self.desk_side_var,
                bg=CARD, fg=FG, selectcolor=CARD2, activebackground=CARD, activeforeground=SKY,
                font=("Microsoft JhengHei UI", 8), command=self._apply_ui_cfg,
            ).pack(side=tk.LEFT, padx=3)
        tk.Label(cal_opt, text="身高(m):", bg=CARD, fg=MUTED, font=("Microsoft JhengHei UI", 8)).pack(side=tk.LEFT, padx=(6, 2))
        self.height_var = tk.DoubleVar(value=float(self.cfg.player_height_meters))
        tk.Spinbox(
            cal_opt, from_=1.40, to=2.10, increment=0.02, width=5,
            textvariable=self.height_var, command=self._apply_ui_cfg,
        ).pack(side=tk.LEFT)

        cal_btns = tk.Frame(tab, bg=CARD)
        cal_btns.pack(fill=tk.X, pady=(6, 4))
        self.btn_calib_tab = self._btn(cal_btns, "開始 10 秒倒數校正（手機語音＋震動）", "#0284c7", self._cmd_start_calibration)
        self.btn_calib_tab.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        self._btn(cal_btns, "清除校正", "#475569", self._cmd_clear_calibration).pack(side=tk.RIGHT)

        self.lbl_calib_info = tk.Label(
            tab, text=self._calib_status_text, bg="#0b1324", fg=TEAL if self.cfg.calibrated else MUTED,
            padx=8, pady=6, font=("Consolas", 8), justify=tk.LEFT, anchor=tk.W,
        )
        self.lbl_calib_info.pack(fill=tk.X, pady=(0, 8))

        # FBT & Trinus FreePIE IO
        tk.Label(tab, text="3. 全身追蹤（FBT）與 Trinus FreePIE IO 頭部 6DoF", bg=CARD, fg=SKY, font=("Microsoft JhengHei UI", 9, "bold")).pack(anchor=tk.W)
        f_row = tk.Frame(tab, bg=CARD)
        f_row.pack(fill=tk.X, pady=(2, 2))
        self.fbt_var = tk.StringVar(value=self.cfg.fbt_mode)
        for val, txt in (("off", "關閉"), ("3_point", "3點"), ("5_point", "5點"), ("7_point", "7點")):
            tk.Radiobutton(
                f_row, text=txt, value=val, variable=self.fbt_var,
                bg=CARD, fg=FG, selectcolor=CARD2, activebackground=CARD, activeforeground=SKY,
                font=("Microsoft JhengHei UI", 9), command=self._apply_ui_cfg,
            ).pack(side=tk.LEFT, padx=4)

        self.trinus_6dof_var = tk.BooleanVar(value=self.cfg.enable_trinus_head_6dof)
        tk.Checkbutton(
            tab, text="輸出頭部 6DoF 至 Trinus FreePIE IO (FPGeneric)", variable=self.trinus_6dof_var,
            bg=CARD, fg=FG, selectcolor=CARD2, activebackground=CARD, activeforeground=FG,
            font=("Microsoft JhengHei UI", 9), command=self._apply_ui_cfg,
        ).pack(anchor=tk.W, pady=(2, 2))

        fp_slot_row = tk.Frame(tab, bg=CARD)
        fp_slot_row.pack(fill=tk.X)
        tk.Label(fp_slot_row, text="槽位:", bg=CARD, fg=MUTED, font=("Microsoft JhengHei UI", 8)).pack(side=tk.LEFT)
        self.freepie_slot_var = tk.StringVar(value=self.cfg.trinus_freepie_slot)
        for val, txt in (("both", "0+1"), ("slot0", "Slot0"), ("slot1", "Slot1")):
            tk.Radiobutton(
                fp_slot_row, text=txt, value=val, variable=self.freepie_slot_var,
                bg=CARD, fg=FG, selectcolor=CARD2, activebackground=CARD, activeforeground=SKY,
                font=("Microsoft JhengHei UI", 8), command=self._apply_ui_cfg,
            ).pack(side=tk.LEFT, padx=2)
        tk.Label(fp_slot_row, text=" 倍率:", bg=CARD, fg=MUTED, font=("Microsoft JhengHei UI", 8)).pack(side=tk.LEFT)
        self.freepie_scale_var = tk.DoubleVar(value=float(self.cfg.trinus_pos_scale))
        for val, txt in ((1.0, "1x"), (10.0, "10x"), (100.0, "100x")):
            tk.Radiobutton(
                fp_slot_row, text=txt, value=val, variable=self.freepie_scale_var,
                bg=CARD, fg=FG, selectcolor=CARD2, activebackground=CARD, activeforeground=SKY,
                font=("Microsoft JhengHei UI", 8), command=self._apply_ui_cfg,
            ).pack(side=tk.LEFT, padx=1)
        self.freepie_invz_var = tk.BooleanVar(value=self.cfg.trinus_invert_z)
        tk.Checkbutton(
            fp_slot_row, text="反Z", variable=self.freepie_invz_var,
            bg=CARD, fg=FG, selectcolor=CARD2, activebackground=CARD, activeforeground=FG,
            font=("Microsoft JhengHei UI", 8), command=self._apply_ui_cfg,
        ).pack(side=tk.RIGHT)

        fp_act_row = tk.Frame(tab, bg=CARD)
        fp_act_row.pack(fill=tk.X, pady=(6, 0))
        self._btn(fp_act_row, "立即歸零頭部原點", "#0284c7", self._cmd_recenter_head).pack(side=tk.LEFT)
        self.lbl_freepie_xyz = tk.Label(fp_act_row, text="FPGeneric: X+0.00 Y+0.00 Z+0.00", bg=CARD, fg=MUTED, font=("Consolas", 8))
        self.lbl_freepie_xyz.pack(side=tk.RIGHT)

    # -------------------- Tab 3: SteamVR Connection & Diagnostics --------------------

    def _build_tab_steamvr(self, nb: ttk.Notebook) -> None:
        tab = tk.Frame(nb, bg=CARD, padx=12, pady=10)
        nb.add(tab, text="SteamVR 連線")

        tk.Label(tab, text="SteamVR 驅動即時診斷（雙向 90Hz 共享記憶體心跳）", bg=CARD, fg=SKY, font=("Microsoft JhengHei UI", 9, "bold")).pack(anchor=tk.W)

        self.diag_box = tk.Text(
            tab, height=12, bg="#0b1324", fg=FG, relief=tk.FLAT, padx=8, pady=8,
            font=("Consolas", 9), wrap=tk.WORD, state=tk.DISABLED,
        )
        self.diag_box.pack(fill=tk.X, pady=(6, 8))

        row1 = tk.Frame(tab, bg=CARD)
        row1.pack(fill=tk.X, pady=(0, 6))
        self._btn(row1, "安裝／修復驅動", "#2563eb", self._cmd_install_driver).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        self._btn(row1, "重新檢查", "#334155", self._cmd_refresh_diag).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0))

        row2 = tk.Frame(tab, bg=CARD)
        row2.pack(fill=tk.X, pady=(0, 8))
        self._btn(row2, "開啟驅動日誌", "#475569", self._cmd_open_log).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        self._btn(row2, "移除驅動", "#991b1b", self._cmd_uninstall_driver).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0))

        guide = (
            "SteamVR + Trinus VR 快速啟動清單：\n"
            "1. 關閉 SteamVR → 按「安裝／修復驅動」→ 重開 SteamVR。\n"
            "2. Trinus VR 主畫面：Sensor Mode 選 SteamVR；外部頭部位置選 FreePIE IO。\n"
            "3. 本驅動預設「純裸手（隱藏 Index 手把外殼）」＋ 31 指骨 ＋ 7 顆 Vive Tracker。\n"
            "4. 戴頭顯遊玩中途，雙手同時用【無名指＋小指捏大拇指】維持 2.5 秒，\n"
            "   頭顯震動兩下即自動歸零中心，完全不用脫頭顯碰鍵盤滑鼠！"
        )
        tk.Label(tab, text=guide, bg=CARD2, fg="#cbd5e1", justify=tk.LEFT, padx=10, pady=8, font=("Microsoft JhengHei UI", 8)).pack(fill=tk.BOTH, expand=True)

    # -------------------- Tab 4: Hybrid Handoff, Gesture Buttons & Smoothing --------------------

    def _build_tab_tuning(self, nb: ttk.Notebook) -> None:
        tab = tk.Frame(nb, bg=CARD, padx=12, pady=10)
        nb.add(tab, text="手勢與混合接管")

        tk.Label(tab, text="手部追蹤來源與視野外接管", bg=CARD, fg=SKY, font=("Microsoft JhengHei UI", 9, "bold")).pack(anchor=tk.W)
        hs_row = tk.Frame(tab, bg=CARD)
        hs_row.pack(fill=tk.X)
        self.hand_src_var = tk.StringVar(value=self.cfg.hand_source)
        for val, txt in (("auto", "自動混合"), ("hmd_phone", "強制頭顯"), ("external_cameras", "強制外部")):
            tk.Radiobutton(
                hs_row, text=txt, value=val, variable=self.hand_src_var,
                bg=CARD, fg=FG, selectcolor=CARD2, activebackground=CARD, activeforeground=SKY,
                font=("Microsoft JhengHei UI", 8), command=self._apply_ui_cfg,
            ).pack(side=tk.LEFT, padx=3)

        self.handoff_var = tk.BooleanVar(value=self.cfg.enable_out_of_fov_handoff)
        tk.Checkbutton(
            tab, text="手離開 S20 FE 鏡頭視野時，自動由 C300＋A54 雙目手臂接管（防掉手）",
            variable=self.handoff_var, wraplength=415, justify=tk.LEFT,
            bg=CARD, fg=TEAL, selectcolor=CARD2, activebackground=CARD, activeforeground=TEAL,
            font=("Microsoft JhengHei UI", 8, "bold"), command=self._apply_ui_cfg,
        ).pack(anchor=tk.W)

        self.gest_recenter_var = tk.BooleanVar(value=self.cfg.enable_gesture_recenter)
        tk.Checkbutton(
            tab, text="雙手「無名指＋小指捏合」維持 2.5 秒自動盲歸零（頭顯震動提示）",
            variable=self.gest_recenter_var, wraplength=415, justify=tk.LEFT,
            bg=CARD, fg=FG, selectcolor=CARD2, activebackground=CARD, activeforeground=FG,
            font=("Microsoft JhengHei UI", 8), command=self._apply_ui_cfg,
        ).pack(anchor=tk.W, pady=(0, 4))

        tk.Label(tab, text="主按鍵捏合手指（預設中指＋拇指防誤觸）", bg=CARD, fg=SKY, font=("Microsoft JhengHei UI", 9, "bold")).pack(anchor=tk.W)
        p_row = tk.Frame(tab, bg=CARD)
        p_row.pack(fill=tk.X)
        self.click_finger_var = tk.StringVar(value=self.cfg.click_pinch_finger)
        for val, txt in (("middle", "中指＋拇指（推薦防誤觸）"), ("index", "食指＋拇指 (VP)")):
            tk.Radiobutton(
                p_row, text=txt, value=val, variable=self.click_finger_var,
                bg=CARD, fg=FG, selectcolor=CARD2, activebackground=CARD, activeforeground=SKY,
                font=("Microsoft JhengHei UI", 8), command=self._apply_ui_cfg,
            ).pack(side=tk.LEFT, padx=(0, 8))

        self.pinch_btns_var = tk.BooleanVar(value=self.cfg.pinch_buttons_in_skeletal)
        tk.Checkbutton(
            tab, text="純骨架模式送出捏合按鍵（中指主鍵 / 無名指A+搖桿 / 小指B）",
            variable=self.pinch_btns_var, bg=CARD, fg=FG, selectcolor=CARD2,
            activebackground=CARD, activeforeground=FG, font=("Microsoft JhengHei UI", 8),
            command=self._apply_ui_cfg,
        ).pack(anchor=tk.W)

        row_misc = tk.Frame(tab, bg=CARD)
        row_misc.pack(fill=tk.X, pady=(0, 4))
        self.legacy_var = tk.BooleanVar(value=self.cfg.legacy_controller_emulation)
        tk.Checkbutton(
            row_misc, text="握拳 Grip (舊遊戲)", variable=self.legacy_var, bg=CARD, fg=FG, selectcolor=CARD2,
            activebackground=CARD, activeforeground=FG, font=("Microsoft JhengHei UI", 8), command=self._apply_ui_cfg,
        ).pack(side=tk.LEFT)
        self.show_ctrl_var = tk.BooleanVar(value=self.cfg.show_controller_model)
        tk.Checkbutton(
            row_misc, text="顯示手把 3D 外殼（不勾＝純裸手）", variable=self.show_ctrl_var, bg=CARD, fg=MUTED,
            selectcolor=CARD2, activebackground=CARD, activeforeground=FG, font=("Microsoft JhengHei UI", 8),
            command=self._apply_ui_cfg,
        ).pack(side=tk.RIGHT)

        self.sliders = {}
        slider_specs = [
            ("pinch_activate_mm", "捏合觸發距離 (mm)", 12.0, 40.0, 1.0),
            ("click_exclusive_margin_mm", "防誤觸：主指須比另指更近 (mm)", 0.0, 25.0, 1.0),
            ("click_hold_ms", "防誤觸：按住去抖時間 (ms)", 0.0, 200.0, 5.0),
            ("filter_min_cutoff", "1€ 防抖靜止穩定度 (Hz)", 0.3, 4.0, 0.05),
            ("filter_beta", "1€ 動態跟隨速度 (Beta)", 0.0, 0.15, 0.005),
            ("prediction_ms", "低延遲預測補償 (ms)", 0.0, 25.0, 1.0),
            ("wrist_pitch_offset_deg", "手腕俯仰角微調 (°)", -35.0, 35.0, 1.0),
        ]
        for attr, label, mn, mx, res in slider_specs:
            var = tk.DoubleVar(value=float(getattr(self.cfg, attr)))
            self.sliders[attr] = var
            row = tk.Frame(tab, bg=CARD)
            row.pack(fill=tk.X, pady=1)
            tk.Label(row, text=label, bg=CARD, fg="#cbd5e1", font=("Microsoft JhengHei UI", 8)).pack(side=tk.LEFT)
            val_lbl = tk.Label(row, text=f"{var.get():.2f}", bg=CARD, fg=SKY, font=("Consolas", 8, "bold"))
            val_lbl.pack(side=tk.RIGHT)
            sc = tk.Scale(
                tab, from_=mn, to=mx, resolution=res, orient=tk.HORIZONTAL, variable=var,
                showvalue=False, bg=CARD, fg=FG, troughcolor=CARD2, highlightthickness=0,
                command=lambda v, l=val_lbl: (l.config(text=f"{float(v):.2f}"), self._apply_ui_cfg()),
            )
            sc.pack(fill=tk.X)

        self._btn(tab, "恢復預設參數", "#475569", self._cmd_reset_defaults).pack(fill=tk.X, pady=(6, 0))

    # -------------------- Commands --------------------

    def _apply_ui_cfg(self) -> None:
        with self.cfg_lock:
            self.cfg.hmd_compute_mode = self.hmd_compute_var.get()
            self.cfg.phone_compute_mode = self.cfg.hmd_compute_mode
            self.cfg.desk_compute_mode = self.desk_compute_var.get()
            self.cfg.hand_source = self.hand_src_var.get()
            self.cfg.enable_out_of_fov_handoff = self.handoff_var.get()
            self.cfg.enable_gesture_recenter = self.gest_recenter_var.get()
            self.cfg.fbt_mode = self.fbt_var.get()
            self.cfg.enable_trinus_head_6dof = self.trinus_6dof_var.get()
            self.cfg.trinus_freepie_slot = self.freepie_slot_var.get()
            self.cfg.trinus_pos_scale = float(self.freepie_scale_var.get())
            self.cfg.trinus_invert_z = self.freepie_invz_var.get()
            self.cfg.flip_phone_h = self.flip_phone_h_var.get()
            self.cfg.flip_desk_h = self.flip_desk_h_var.get()
            self.cfg.flip_c300_h = self.flip_c300_h_var.get()
            self.cfg.swap_hands = self.swap_hands_var.get()
            self.cfg.desk_phone_side = self.desk_side_var.get()
            try:
                self.cfg.player_height_meters = max(1.30, min(2.15, float(self.height_var.get())))
            except Exception:
                pass
            self.cfg.click_pinch_finger = self.click_finger_var.get()
            self.cfg.pinch_buttons_in_skeletal = self.pinch_btns_var.get()
            self.cfg.legacy_controller_emulation = self.legacy_var.get()
            self.cfg.show_controller_model = self.show_ctrl_var.get()
            for attr, var in self.sliders.items():
                setattr(self.cfg, attr, float(var.get()))
            self.cfg.pinch_release_mm = self.cfg.pinch_activate_mm + 10.0
            self._sync_hub_flags()
            save_config(self.cfg)
        if not self._calib_active:
            self._calib_status_text = self._format_calib_summary()
        self._sync_quick_buttons()

    def _on_hmd_compute_change(self) -> None:
        self._apply_ui_cfg()
        self.phone_hub.push_compute_mode_for_mount("headset", self.hmd_compute_var.get())

    def _on_desk_compute_change(self) -> None:
        self._apply_ui_cfg()
        self.phone_hub.push_compute_mode_for_mount("desk", self.desk_compute_var.get())

    def _cmd_connect_manual_ip(self) -> None:
        raw = self.manual_ip_var.get().strip()
        with self.cfg_lock:
            self.cfg.manual_phone_ips = raw
            save_config(self.cfg)
        for part in raw.split(","):
            ip = part.strip()
            if ip:
                self.phone_hub.connect_manual_phone(ip)

    def _cmd_open_firewall(self) -> None:
        ok, msg = open_windows_firewall_ports()
        self._fw_opened = check_windows_firewall_opened()
        if ok:
            messagebox.showinfo("防火牆放行成功", msg)
        else:
            messagebox.showwarning("防火牆提示", msg)

    def _cmd_test_phone_feedback(self) -> None:
        n = self.phone_hub.push_feedback(
            tone="done",
            tts="手機語音與頭顯震動回饋連線正常",
            vibrate_pattern=[0, 100, 70, 150],
            flash_color="#06B6D4",
            target="all",
        )
        if n == 0:
            messagebox.showinfo("尚未連線手機", "目前尚無已連線的手機節點，請先在 S20 FE 或 A54 開啟本 App 並按「啟動節點追蹤」。")

    def _cmd_start_calibration(self) -> None:
        with self._calib_lock:
            if self._calib_active:
                return
            self._calib_active = True
            self._calib_capturing = False
            self._calib_c300_samples.clear()
            self._calib_desk_samples.clear()
        threading.Thread(target=self._calibration_worker, daemon=True, name="AutoCalib10s").start()

    def _calibration_worker(self) -> None:
        try:
            self._calib_status_text = "倒數 10 秒：請戴上頭顯站到遊玩區中間，面向 AG32C 站直..."
            self.phone_hub.push_feedback(
                tone="tick",
                tts="十秒後開始空間校正，請站到中間面向螢幕",
                vibrate_ms=110,
                flash_color="#06B6D4",
                target="all",
            )
            for rem in range(10, 0, -1):
                if self._stop.is_set():
                    return
                self._calib_status_text = f"準備校正倒數：{rem} 秒（請面向 AG32C 站直，雙手自然垂放）"
                if rem == 5:
                    self.phone_hub.push_feedback(tone="tick", tts="五秒", vibrate_ms=70, flash_color="#06B6D4", target="all")
                elif rem in (3, 2, 1):
                    cn = {3: "三", 2: "二", 1: "一"}[rem]
                    self.phone_hub.push_feedback(tone="tick", tts=cn, vibrate_ms=80, flash_color="#06B6D4", target="all")
                time.sleep(1.0)

            self._calib_status_text = "正在擷取雙目站姿（2.5 秒，請站直不要動）..."
            self.phone_hub.push_feedback(tone="tick", tts="請站直不要動", vibrate_ms=130, flash_color="#38BDF8", target="all")
            with self._calib_lock:
                self._calib_c300_samples.clear()
                self._calib_desk_samples.clear()
                self._calib_capturing = True
            time.sleep(2.6)
            with self._calib_lock:
                self._calib_capturing = False
                c300_s = list(self._calib_c300_samples)
                desk_s = list(self._calib_desk_samples)

            with self.cfg_lock:
                h_m = self.cfg.player_height_meters
                dist = self.cfg.camera_distance_meters
                side_sign = -1.0 if self.cfg.desk_phone_side == "left" else 1.0
                base_m = max(0.55, self.cfg.baseline_meters)

            msgs: List[str] = []
            any_ok = False
            new_c300_p = None
            new_c300_l = None
            new_desk_p = None
            new_desk_l = None

            if c300_s:
                ok_c, cp, cl, _rms_c, desc_c = calibrate_external_camera_from_standing_samples(
                    c300_s, h_m, prior_pos=(0.0, 1.32, -dist), prior_look_at=(0.0, 1.00, 0.0)
                )
                if ok_c:
                    new_c300_p, new_c300_l = list(cp), list(cl)
                    any_ok = True
                    msgs.append(f"C300: {desc_c}")
                else:
                    msgs.append(f"C300 失敗: {desc_c}")

            if desk_s:
                ok_d, dp, dl, _rms_d, desc_d = calibrate_external_camera_from_standing_samples(
                    desk_s, h_m, prior_pos=(side_sign * base_m, 0.86, -max(1.0, dist - 0.18)), prior_look_at=(0.0, 0.98, 0.0)
                )
                if ok_d:
                    new_desk_p, new_desk_l = list(dp), list(dl)
                    any_ok = True
                    msgs.append(f"A54 : {desc_d}")
                else:
                    msgs.append(f"A54 失敗: {desc_d}")

            if any_ok:
                with self.cfg_lock:
                    if new_c300_p and new_c300_l:
                        self.cfg.c300_pos = new_c300_p
                        self.cfg.c300_look_at = new_c300_l
                    if new_desk_p and new_desk_l:
                        self.cfg.desk_pos = new_desk_p
                        self.cfg.desk_look_at = new_desk_l
                    self.cfg.calibrated = True
                    save_config(self.cfg)
                self.fusion.reset()
                self._cmd_recenter_head(silent=True)
                self._calib_status_text = "校正完成！\n" + "\n".join(msgs)
                self.phone_hub.push_feedback(
                    tone="done",
                    tts="空間校正完成，頭部中心已歸零",
                    vibrate_pattern=[0, 110, 80, 180],
                    flash_color="#10B981",
                    target="all",
                )
            else:
                self._calib_status_text = "校正未取得足夠全身畫面（請確認 C300 或桌面 A54 已啟用且拍到上半身／全身）"
                self.phone_hub.push_feedback(
                    tone="warn",
                    tts="未拍到全身畫面，請調整鏡頭角度後再試",
                    vibrate_pattern=[0, 220, 100, 220],
                    flash_color="#EF4444",
                    target="all",
                )
        finally:
            with self._calib_lock:
                self._calib_capturing = False
                self._calib_active = False

    def _cmd_clear_calibration(self) -> None:
        with self.cfg_lock:
            self.cfg.calibrated = False
            save_config(self.cfg)
        self.fusion.reset()
        self._calib_status_text = self._format_calib_summary()

    def _on_c300_toggle(self) -> None:
        with self.cfg_lock:
            self.cfg.enable_pc_camera = self.c300_enable_var.get()
            self.cfg.pc_camera_index = int(self.c300_idx_var.get())
            save_config(self.cfg)
        if self.cfg.enable_pc_camera:
            self.vision_hub.start_pc_camera(self.cfg.pc_camera_index)
        else:
            self.vision_hub.stop_pc_camera()

    def _cmd_toggle_sim(self) -> None:
        with self.cfg_lock:
            self.cfg.simulator_mode = not self.cfg.simulator_mode
            save_config(self.cfg)
        self._sync_quick_buttons()

    def _sync_quick_buttons(self) -> None:
        if self.cfg.simulator_mode:
            self.btn_sim.config(text="關閉測試模擬器（運行中）", bg="#d97706")
        else:
            self.btn_sim.config(text="開啟測試模擬器", bg="#0d9488")

    def _cmd_install_driver(self) -> None:
        ok, msg = install_or_repair_steamvr_driver()
        self._cmd_refresh_diag()
        if ok:
            messagebox.showinfo("SteamVR 驅動安裝成功", msg)
        else:
            messagebox.showerror("SteamVR 驅動安裝失敗", msg)

    def _cmd_uninstall_driver(self) -> None:
        ok, msg = uninstall_steamvr_driver()
        self._cmd_refresh_diag()
        messagebox.showinfo("SteamVR 驅動移除", msg if ok else f"失敗: {msg}")

    def _cmd_open_log(self) -> None:
        p = Path(self._latest_diag.log_path)
        if p.exists() and os.name == "nt":
            os.startfile(str(p))  # type: ignore[attr-defined]
        else:
            messagebox.showinfo("驅動日誌", f"尚無日誌檔（SteamVR 載入驅動後會建立於）：\n{p}")

    def _cmd_recenter_head(self, silent: bool = False) -> None:
        with self._state_lock:
            self._head_origin = None
            self._latest_freepie_xyz = (0.0, 0.0, 0.0)
        self.bridge.write_freepie_head_pos(0.0, 0.0, 0.0, self.cfg.trinus_freepie_slot)
        if not silent:
            self.phone_hub.push_feedback(
                tone="recenter", tts="中心已歸零", vibrate_pattern=[0, 90, 60, 120], flash_color="#10B981", target="headset"
            )

    def _cmd_refresh_diag(self) -> None:
        self._latest_diag = get_steamvr_diagnostics()
        self._fw_opened = check_windows_firewall_opened()
        self._render_diag_text()

    def _cmd_reset_defaults(self) -> None:
        fresh = StudioConfig()
        with self.cfg_lock:
            self.cfg = fresh
            save_config(self.cfg)
        self.hmd_compute_var.set(fresh.hmd_compute_mode)
        self.desk_compute_var.set(fresh.desk_compute_mode)
        self.hand_src_var.set(fresh.hand_source)
        self.handoff_var.set(fresh.enable_out_of_fov_handoff)
        self.gest_recenter_var.set(fresh.enable_gesture_recenter)
        self.fbt_var.set(fresh.fbt_mode)
        self.desk_side_var.set(fresh.desk_phone_side)
        self.height_var.set(fresh.player_height_meters)
        self.freepie_slot_var.set(fresh.trinus_freepie_slot)
        self.freepie_scale_var.set(fresh.trinus_pos_scale)
        self.freepie_invz_var.set(fresh.trinus_invert_z)
        self.flip_phone_h_var.set(fresh.flip_phone_h)
        self.flip_desk_h_var.set(fresh.flip_desk_h)
        self.flip_c300_h_var.set(fresh.flip_c300_h)
        self.swap_hands_var.set(fresh.swap_hands)
        self._sync_hub_flags()
        self.click_finger_var.set(fresh.click_pinch_finger)
        self.pinch_btns_var.set(fresh.pinch_buttons_in_skeletal)
        self.legacy_var.set(fresh.legacy_controller_emulation)
        self.show_ctrl_var.set(fresh.show_controller_model)
        for attr, var in self.sliders.items():
            var.set(float(getattr(fresh, attr)))
        self.fusion.reset()
        self.left_solver.reset()
        self.right_solver.reset()
        self._calib_status_text = self._format_calib_summary()
        self._sync_quick_buttons()

    # -------------------- 60Hz Tracking & SteamVR IPC Loop --------------------

    def _tracking_loop(self) -> None:
        seq = 0
        frames = 0
        t0 = time.monotonic()

        while not self._stop.is_set():
            loop_t0 = time.monotonic()
            now_ms = loop_t0 * 1000.0
            with self.cfg_lock:
                cfg = StudioConfig(**asdict(self.cfg))

            drv_st = self.bridge.read_driver_status()

            # Optimize C300 CPU: only run HandLandmarker on C300 if user forces external hands (otherwise C300 runs pure 60fps Pose!)
            hmd_online = self.phone_hub.has_connected_mount("headset")
            self.vision_hub.c300_run_hands = (cfg.hand_source == "external_cameras") or (cfg.hand_source == "auto" and not hmd_online)

            obs_map: Dict[str, CameraObservation] = {}
            stereo_fbt = False
            recenter_prog = 0.0

            if cfg.simulator_mode:
                lh_pts, rh_pts = generate_simulator_hands(now_ms, pinch_middle=(cfg.click_pinch_finger != "index"))
                left_h = self.left_solver.solve(lh_pts, 2, cfg, now_ms, source_tag="模擬")
                right_h = self.right_solver.solve(rh_pts, 2, cfg, now_ms, source_tag="模擬")
                trackers = self.fbt_solver.solve([(0.0, 1.0, 0.0)] * 33, False, cfg, now_ms)[0]
                head_6dof = (0.0, 1.55, 0.0)
                body_tracked = False
                hands_head_rel = True
            else:
                c300_ring: List[CameraObservation] = []
                if cfg.enable_pc_camera:
                    c_obs, _ = self.vision_hub.get_latest_c300()
                    if c_obs and (now_ms - c_obs.timestamp_ms) < 350.0:
                        obs_map["c300_wide"] = c_obs
                        c300_ring = self.vision_hub.get_c300_ring_snapshot()

                for role, p_obs in self.phone_hub.get_fresh_observations().items():
                    obs_map[role] = p_obs
                desk_ring = self.phone_hub.get_desk_ring_snapshot()

                # Capture samples if 3-second standing calibration is active
                if self._calib_capturing:
                    with self._calib_lock:
                        if self._calib_capturing:
                            if "c300_wide" in obs_map and obs_map["c300_wide"].pose_2d:
                                self._calib_c300_samples.append(obs_map["c300_wide"])
                            if "desk_phone" in obs_map and obs_map["desk_phone"].pose_2d:
                                self._calib_desk_samples.append(obs_map["desk_phone"])

                fused = self.fusion.fuse(
                    obs_map,
                    cfg,
                    now_ms,
                    c300_ring=c300_ring,
                    desk_ring=desk_ring,
                    hmd_quat=drv_st.hmd_quat,
                    hmd_pose_valid=drv_st.hmd_pose_valid,
                )
                body_tracked = bool(fused["body_tracked"])
                stereo_fbt = bool(fused["stereo_fbt"])
                left_h = self.left_solver.solve(
                    fused["left_hand_21"],
                    fused["left_cams"],
                    cfg,
                    now_ms,
                    suppress_buttons=bool(fused["left_is_proxy"]),
                    source_tag=str(fused["left_source"]),
                )
                right_h = self.right_solver.solve(
                    fused["right_hand_21"],
                    fused["right_cams"],
                    cfg,
                    now_ms,
                    suppress_buttons=bool(fused["right_is_proxy"]),
                    source_tag=str(fused["right_source"]),
                )
                trackers, head_6dof = self.fbt_solver.solve(fused["body33"], body_tracked, cfg, now_ms)
                hands_head_rel = bool(fused["hands_head_relative"])

                # Blind in-VR recenter gesture (both hands Ring+Pinky pinch for 2.5s)
                if cfg.enable_gesture_recenter and not self._calib_active:
                    triggered, recenter_prog = self.recenter_detector.update(left_h, right_h, now_ms)
                    if triggered:
                        self._cmd_recenter_head(silent=False)

            seq += 1
            raw = pack_shared_vr_packet(seq, left_h, right_h, trackers, head_6dof, hands_head_rel, cfg)
            self.bridge.write_packet(raw)

            if cfg.enable_trinus_head_6dof and body_tracked:
                with self._state_lock:
                    if self._head_origin is None:
                        self._head_origin = head_6dof
                    ox, oy, oz = self._head_origin
                scale = cfg.trinus_pos_scale
                dx = (head_6dof[0] - ox) * scale
                dy = (head_6dof[1] - oy) * scale
                dz = (head_6dof[2] - oz) * (-scale if cfg.trinus_invert_z else scale)
                self.bridge.write_freepie_head_pos(dx, dy, dz, cfg.trinus_freepie_slot)
                with self._state_lock:
                    self._latest_freepie_xyz = (dx, dy, dz)

            frames += 1
            if loop_t0 - t0 >= 1.0:
                fps = int(frames / max(0.01, loop_t0 - t0))
                frames = 0
                t0 = loop_t0
                with self._state_lock:
                    self._pipeline_fps = fps

            with self._state_lock:
                self._latest_left = left_h
                self._latest_right = right_h
                self._latest_obs = obs_map
                self._latest_stereo_fbt = stereo_fbt
                self._latest_body_tracked = body_tracked
                self._latest_recenter_prog = recenter_prog
                self._latest_driver_status = drv_st

            elapsed = time.monotonic() - loop_t0
            sleep_s = max(0.002, (1.0 / 60.0) - elapsed)
            time.sleep(sleep_s)

    # -------------------- UI Refresh Timers --------------------

    def _diag_tick(self) -> None:
        if self._stop.is_set():
            return
        self._latest_diag = get_steamvr_diagnostics()
        self._render_diag_text()
        self.root.after(2500, self._diag_tick)

    def _render_diag_text(self) -> None:
        d: SteamVRDiagnostics = self._latest_diag
        with self._state_lock:
            st = self._latest_driver_status

        def mark(ok: bool) -> str:
            return "[OK]" if ok else "[!!]"

        lines = [
            f"版本：{DISPLAY_VERSION} | 模型：{'已載入' if self.vision_hub.hand_bytes else self.vision_hub.models_error}",
            f"{mark(bool(d.steamvr_dir))} SteamVR 路徑：{d.steamvr_dir or '未找到（請先安裝 SteamVR）'}",
            f"{mark(d.driver_dll_exists)} 驅動註冊：{d.driver_registered_path or '尚未安裝（請按安裝／修復驅動）'}",
            f"{mark(d.multi_driver_enabled)} 多驅動共存 (activateMultipleDrivers)：{'已開啟' if d.multi_driver_enabled else '未開啟'}",
            f"{mark(not d.blocked_by_safe_mode)} 安全模式狀態：{'正常' if not d.blocked_by_safe_mode else '被安全模式封鎖！請按修復'}",
            f"{mark(d.vrserver_running)} SteamVR 進程 (vrserver.exe)：{'運行中' if d.vrserver_running else '未啟動'}",
            f"{mark(st.connected)} 驅動即時心跳：{'已連線 ' + st.driver_version_str + f' (已收 {st.packets_applied} 幀)' if st.connected else '尚未連線（安裝後請重開 SteamVR）'}",
            f"{mark(st.hmd_pose_valid)} HMD 頭顯姿態：{'已抓到 Trinus/HMD 姿態（支援視野外手臂接管）' if st.hmd_pose_valid else '尚無 HMD（暫以預設頭高顯示）'}",
        ]
        self.diag_box.config(state=tk.NORMAL)
        self.diag_box.delete("1.0", tk.END)
        self.diag_box.insert("1.0", "\n".join(lines))
        self.diag_box.config(state=tk.DISABLED)

    def _ui_tick(self) -> None:
        if self._stop.is_set():
            return

        with self._state_lock:
            lh = self._latest_left
            rh = self._latest_right
            obs = dict(self._latest_obs)
            st = self._latest_driver_status
            fps = self._pipeline_fps
            stereo_fbt = self._latest_stereo_fbt
            body_tracked = self._latest_body_tracked
            rec_prog = self._latest_recenter_prog
            fx, fy, fz = self._latest_freepie_xyz

        nodes: List[PhoneNodeSnapshot] = self.phone_hub.get_nodes_snapshot()
        hmd_node = next((n for n in nodes if n.mount == "headset" and n.connected), None)
        desk_node = next((n for n in nodes if n.mount == "desk" and n.connected), None)

        # Header badges
        if st.connected:
            self.lbl_steamvr_badge.config(text=f"● SteamVR ({st.packets_applied}幀)", fg=GREEN)
        else:
            self.lbl_steamvr_badge.config(text="● SteamVR 未載入", fg=AMBER)

        if hmd_node:
            self.lbl_hmd_node_badge.config(text=f"● HMD: {hmd_node.fps}fps·{hmd_node.rtt_ms:.0f}ms", fg=GREEN)
        else:
            self.lbl_hmd_node_badge.config(text="● 頭顯HMD: 等待", fg=MUTED)

        if desk_node:
            self.lbl_desk_node_badge.config(text=f"● A54桌面: {desk_node.fps}fps·{desk_node.rtt_ms:.0f}ms", fg=GREEN)
        else:
            self.lbl_desk_node_badge.config(text="● 桌面A54: 等待", fg=MUTED)

        if stereo_fbt:
            self.lbl_fbt_badge.config(text="● FBT: 雙目立體", fg=GREEN)
        elif body_tracked:
            self.lbl_fbt_badge.config(text="● FBT: 單目", fg=SKY)
        else:
            self.lbl_fbt_badge.config(text="● FBT: 無", fg=MUTED)

        self.lbl_fps_badge.config(text=f"{fps} Hz")
        self.lbl_c300_status.config(text=self.vision_hub.c300_status)
        self.lbl_freepie_xyz.config(text=f"FPGeneric: X{fx:+.2f} Y{fy:+.2f} Z{fz:+.2f}")
        self.lbl_calib_info.config(
            text=self._calib_status_text,
            fg=AMBER if self._calib_active else (TEAL if self.cfg.calibrated else MUTED),
        )

        # Network & Multi-node box
        net = self.phone_hub.local_net
        ips_s = ", ".join(net.local_ips) if net.local_ips else "無區網 IP"
        gws_s = ", ".join(net.gateways) if net.gateways else "無"
        fw_s = "已放行" if self._fw_opened else "預設(免開也能反向直連)"
        err_s = f"\n⚠ {' ; '.join(self.phone_hub.bind_errors)}" if self.phone_hub.bind_errors else ""
        self.lbl_net_info.config(text=f"本機 IPv4: {ips_s}\n熱點閘道 : {gws_s} | 防火牆: {fw_s}{err_s}")

        node_lines: List[str] = []
        for n in nodes:
            tag = "[頭顯 HMD]" if n.mount == "headset" else "[桌面 Desk]"
            conn_t = "反向直連" if n.is_reverse else "主動連入"
            mode_t = "電腦算" if n.compute_mode == "pc_offload" else "手機算"
            st_dot = "●" if n.connected else "○"
            node_lines.append(
                f"{st_dot} {tag} {n.node_id} ({n.model}) @ {n.ip}\n"
                f"   {conn_t} | {mode_t} | {n.lens_desc} | {n.fps}fps {n.kbps:.0f}KB/s {n.rtt_ms:.0f}ms | {n.detected_summary}"
            )
        if not node_lines:
            node_lines.append("尚無已連線手機。\n請在 S20 FE / A54 開啟 App 按「啟動節點追蹤」，電腦會每秒自動掃描並反向連入 :8770！")

        self.nodes_box.config(state=tk.NORMAL)
        self.nodes_box.delete("1.0", tk.END)
        self.nodes_box.insert("1.0", "\n".join(node_lines))
        self.nodes_box.config(state=tk.DISABLED)

        # Pinch + Hybrid Handoff HUD
        use_mid = self.cfg.click_pinch_finger != "index"
        clabel = "中指按鍵" if use_mid else "食指按鍵"
        rec_hint = f"  [盲歸零按住中 {int(rec_prog*100)}%]" if rec_prog > 0.05 else ""

        def fmt_hand(name: str, h: Optional[SolvedHand]) -> Tuple[str, str]:
            if not h or not h.tracked:
                return f"{name}：未偵測{rec_hint}", MUTED
            if h.source_tag == "外置接管":
                return f"{name}[外置雙目接管] | 手已離開頭顯視野，由 C300+A54 平滑維持手臂位置（按鍵安全鎖定）", PURPLE
            mm = h.pinch.middle_mm if use_mid else h.pinch.index_mm
            trig = " [按下!]" if h.pinch.click_pressed else ""
            a = " [A]" if h.pinch.button_a else ""
            b = " [B]" if h.pinch.button_b else ""
            jx, jy = h.pinch.joystick_xy
            joy = f" 搖桿({jx:+.1f},{jy:+.1f})" if abs(jx) + abs(jy) > 0.05 else ""
            txt = f"{name}[{h.source_tag}·{h.active_cameras}鏡] | {clabel}: {mm:4.0f}mm{trig}{a}{b}{joy}{rec_hint}"
            return txt, AMBER if h.pinch.click_pressed else (TEAL if name == "左手" else SKY)

        lt, lc = fmt_hand("左手", lh)
        rt, rc = fmt_hand("右手", rh)
        self.lbl_left_pinch.config(text=lt, fg=lc)
        self.lbl_right_pinch.config(text=rt, fg=rc)

        self._render_preview(obs)
        self.root.after(40, self._ui_tick)

    def _render_preview(self, obs: Dict[str, CameraObservation]) -> None:
        src_pref = self.preview_src_var.get()
        hmd_rgb, _ = self.phone_hub.get_latest_rgb_for_mount("headset")
        desk_rgb, _ = self.phone_hub.get_latest_rgb_for_mount("desk")
        _, c300_rgb = self.vision_hub.get_latest_c300()

        rgb: Optional[np.ndarray] = None
        overlay_obs: Optional[CameraObservation] = None
        title = "即時鏡頭與骨架預覽"

        if src_pref == "c300":
            rgb = c300_rgb
            overlay_obs = obs.get("c300_wide")
            title = "電腦 Anker C300 畫面（AG32C 頂端 60fps）"
        elif src_pref == "desk":
            rgb = desk_rgb
            overlay_obs = obs.get("desk_phone")
            title = "桌面 A54 畫面（斜側雙目全身）" if rgb is not None else "桌面 A54（手機端算 2D 骨架預覽）"
        elif src_pref == "hmd":
            rgb = hmd_rgb
            overlay_obs = obs.get("phone_ultrawide") or obs.get("phone_main")
            title = "頭顯 S20 FE 畫面（電腦端算）" if rgb is not None else "頭顯 S20 FE（手機端算 2D 手骨預覽）"
        else:
            if hmd_rgb is not None:
                rgb = hmd_rgb
                overlay_obs = obs.get("phone_ultrawide") or obs.get("phone_main")
                title = "頭顯 S20 FE 即時畫面（電腦端算）"
            elif c300_rgb is not None:
                rgb = c300_rgb
                overlay_obs = obs.get("c300_wide")
                title = "電腦 Anker C300 畫面（AG32C 頂端 60fps）"
            elif desk_rgb is not None:
                rgb = desk_rgb
                overlay_obs = obs.get("desk_phone")
                title = "桌面 A54 畫面（電腦端算全身）"
            else:
                overlay_obs = obs.get("phone_ultrawide") or obs.get("phone_main") or obs.get("desk_phone")
                title = "手機端算模式（即時 2D 骨架預覽）" if overlay_obs else (
                    "SteamVR 測試模擬器運行中（已送出雙手 31 骨至 SteamVR）" if self.cfg.simulator_mode else "等待手機節點自動連線或開啟 C300..."
                )

        self.lbl_preview_title.config(text=title)
        w = max(320, self.preview_label.winfo_width() - 4)
        h = max(200, self.preview_label.winfo_height() - 4)

        if rgb is not None:
            img = Image.fromarray(rgb)
            img.thumbnail((w, h))
        else:
            img = Image.new("RGB", (min(w, 640), min(h, 380)), (8, 13, 28))

        draw = ImageDraw.Draw(img)
        iw, ih = img.size

        if overlay_obs is not None:
            # Draw 33-point full body skeleton if present
            if overlay_obs.pose_2d and len(overlay_obs.pose_2d) == 33:
                plms = overlay_obs.pose_2d
                for a, b in POSE_CONNECTIONS:
                    if plms[a].visibility > 0.35 and plms[b].visibility > 0.35:
                        draw.line(
                            [(plms[a].u * iw, plms[a].v * ih), (plms[b].u * iw, plms[b].v * ih)],
                            fill="#38bdf8", width=2,
                        )
                for lm in plms:
                    if lm.visibility > 0.35:
                        x, y = lm.u * iw, lm.v * ih
                        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill="#f8fafc")

            # Draw 21-point hands if present
            for lms, color in ((overlay_obs.left_hand_2d, "#14b8a6"), (overlay_obs.right_hand_2d, "#a855f7")):
                if not lms or len(lms) < 21:
                    continue
                for a, b in HAND_CONNECTIONS:
                    draw.line([(lms[a].u * iw, lms[a].v * ih), (lms[b].u * iw, lms[b].v * ih)], fill=color, width=2)
                for i, lm in enumerate(lms):
                    x, y = lm.u * iw, lm.v * ih
                    r = 4 if i in (4, 8, 12) else 2
                    dot_c = "#f59e0b" if i in (4, 12) else color
                    draw.ellipse((x - r, y - r, x + r, y + r), fill=dot_c)

        self._preview_photo = ImageTk.PhotoImage(img)
        self.preview_label.config(image=self._preview_photo, text="")

    def _on_close(self) -> None:
        self._stop.set()
        self.phone_hub.stop()
        self.vision_hub.close()
        self.bridge.close()
        self.root.destroy()


def run_gui() -> None:
    root = tk.Tk()
    MediaPipeVRDesktopApp(root)
    root.mainloop()
