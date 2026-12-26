"""
Native Windows Desktop GUI for MediaPipe VR Studio (Zero web browser required).
Runs a 60Hz tracking & SteamVR SharedMemory loop alongside a dark-themed tkinter UI.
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
    CameraObservation,
    FullBodyTrackerSolver,
    MultiCameraFusionEngine,
    SolvedHand,
    SteamVRHand31Solver,
    StudioConfig,
    generate_simulator_hands,
    pack_shared_vr_packet,
)
from pc_vision import PCVisionHub
from phone_receiver import PhoneDualModeReceiver
from steamvr_manager import (
    DriverLiveStatus,
    SteamVRDiagnostics,
    SteamVRSharedMemoryBridge,
    get_steamvr_diagnostics,
    install_or_repair_steamvr_driver,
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
        self.root.title(f"MediaPipe VR Studio {DISPLAY_VERSION} — 原生桌面控制台")
        self.root.geometry("1160x740")
        self.root.minsize(1020, 660)
        self.root.configure(bg=BG)

        self.cfg = load_config()
        self.cfg_lock = threading.Lock()

        self.bridge = SteamVRSharedMemoryBridge()
        self.vision_hub = PCVisionHub()
        self.phone_rx = PhoneDualModeReceiver(self.vision_hub)
        self.fusion = MultiCameraFusionEngine()
        self.left_solver = SteamVRHand31Solver("left")
        self.right_solver = SteamVRHand31Solver("right")
        self.fbt_solver = FullBodyTrackerSolver()

        self.phone_rx.flip_phone_h = self.cfg.flip_phone_h
        self.phone_rx.swap_hands = self.cfg.swap_hands
        self.vision_hub.flip_c300_h = self.cfg.flip_c300_h
        self.vision_hub.swap_hands = self.cfg.swap_hands
        self.phone_rx.start()
        if self.cfg.enable_pc_camera:
            self.vision_hub.start_pc_camera(self.cfg.pc_camera_index)

        # Shared telemetry read by UI timer
        self._stop = threading.Event()
        self._state_lock = threading.Lock()
        self._latest_left: Optional[SolvedHand] = None
        self._latest_right: Optional[SolvedHand] = None
        self._latest_obs: Dict[str, CameraObservation] = {}
        self._latest_driver_status = DriverLiveStatus()
        self._latest_diag = get_steamvr_diagnostics()
        self._pipeline_fps = 0
        self._head_origin: Optional[Tuple[float, float, float]] = None
        self._latest_freepie_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._preview_photo: Optional[ImageTk.PhotoImage] = None

        self._build_styles()
        self._build_layout()

        self._worker = threading.Thread(target=self._tracking_loop, daemon=True, name="Tracking60Hz")
        self._worker.start()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._ui_tick()
        self._diag_tick()

    def _build_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", background=CARD, foreground=MUTED, padding=(12, 6), font=("Microsoft JhengHei UI", 10, "bold"))
        style.map("TNotebook.Tab", background=[("selected", CARD2)], foreground=[("selected", SKY)])
        style.configure("Dark.TFrame", background=CARD)
        style.configure("Dark.TLabel", background=CARD, foreground=FG, font=("Microsoft JhengHei UI", 9))
        style.configure("Muted.TLabel", background=CARD, foreground=MUTED, font=("Microsoft JhengHei UI", 8))

    def _build_layout(self) -> None:
        # ---------- Top Status Header ----------
        header = tk.Frame(self.root, bg=CARD, height=54, padx=14, pady=8)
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
            text="原生 Windows 桌面版（免瀏覽器）· 頭顯手追 31 指骨 + Anker C300 全身 FBT + 中指防誤觸按鍵",
            bg=CARD, fg=MUTED, font=("Microsoft JhengHei UI", 8),
        ).pack(anchor=tk.W)

        badges = tk.Frame(header, bg=CARD)
        badges.pack(side=tk.RIGHT)
        self.lbl_steamvr_badge = self._make_badge(badges, "● SteamVR 驅動檢查中...", AMBER)
        self.lbl_hmd_badge = self._make_badge(badges, "● HMD: 等待中", MUTED)
        self.lbl_phone_badge = self._make_badge(badges, "● 手機: 未連線", MUTED)
        self.lbl_fps_badge = self._make_badge(badges, "0 FPS", SKY)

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
            p_hdr, text="即時鏡頭與手部骨架預覽", bg=CARD, fg=SKY, font=("Microsoft JhengHei UI", 10, "bold")
        )
        self.lbl_preview_title.pack(side=tk.LEFT)
        self.preview_src_var = tk.StringVar(value="auto")
        for val, txt in (("auto", "自動"), ("phone", "手機畫面"), ("c300", "C300 畫面")):
            tk.Radiobutton(
                p_hdr, text=txt, value=val, variable=self.preview_src_var,
                bg=CARD, fg=FG, selectcolor=CARD2, activebackground=CARD, activeforeground=SKY,
                font=("Microsoft JhengHei UI", 8),
            ).pack(side=tk.RIGHT, padx=4)

        self.preview_label = tk.Label(preview_card, bg="#050914", text="等待手機連線或開啟測試模擬器...", fg=MUTED)
        self.preview_label.pack(fill=tk.BOTH, expand=True)

        # Pinch telemetry bar card
        pinch_card = tk.Frame(left, bg=CARD, padx=12, pady=10)
        pinch_card.pack(fill=tk.X, pady=(8, 0))

        self.lbl_left_pinch = tk.Label(pinch_card, text="左手：未偵測", bg=CARD, fg=TEAL, font=("Consolas", 10, "bold"), anchor=tk.W)
        self.lbl_left_pinch.pack(fill=tk.X)
        self.lbl_right_pinch = tk.Label(pinch_card, text="右手：未偵測", bg=CARD, fg=SKY, font=("Consolas", 10, "bold"), anchor=tk.W)
        self.lbl_right_pinch.pack(fill=tk.X, pady=(2, 0))

        # Quick Actions Bar
        qbar = tk.Frame(left, bg=BG, pady=8)
        qbar.pack(fill=tk.X)
        self._btn(qbar, "一鍵安裝／修復 SteamVR 驅動", "#2563eb", self._cmd_install_driver).pack(side=tk.LEFT, padx=(0, 6))
        self.btn_sim = self._btn(qbar, "開啟 SteamVR 測試模擬器", "#0d9488", self._cmd_toggle_sim)
        self.btn_sim.pack(side=tk.LEFT, padx=(0, 6))
        self.btn_flip_compute = self._btn(qbar, "切換手機算力：電腦算", "#7c3aed", self._cmd_flip_compute)
        self.btn_flip_compute.pack(side=tk.LEFT)

        # Right column: Tabbed Inspector (fixed width)
        right = tk.Frame(body, bg=BG, width=420)
        right.pack(side=tk.RIGHT, fill=tk.Y)
        right.pack_propagate(False)

        nb = ttk.Notebook(right)
        nb.pack(fill=tk.BOTH, expand=True)

        self._build_tab_steamvr(nb)
        self._build_tab_cameras(nb)
        self._build_tab_tuning(nb)

        self._sync_quick_buttons()

    def _make_badge(self, parent: tk.Widget, text: str, color: str) -> tk.Label:
        lbl = tk.Label(parent, text=text, bg=CARD2, fg=color, padx=8, pady=4, font=("Microsoft JhengHei UI", 8, "bold"))
        lbl.pack(side=tk.LEFT, padx=4)
        return lbl

    def _btn(self, parent: tk.Widget, text: str, bg: str, cmd) -> tk.Button:
        return tk.Button(
            parent, text=text, bg=bg, fg="#ffffff", activebackground=bg, activeforeground="#ffffff",
            relief=tk.FLAT, padx=10, pady=6, cursor="hand2", font=("Microsoft JhengHei UI", 9, "bold"),
            command=cmd,
        )

    # -------------------- Tab 1: SteamVR Connection & Diagnostics --------------------

    def _build_tab_steamvr(self, nb: ttk.Notebook) -> None:
        tab = tk.Frame(nb, bg=CARD, padx=12, pady=10)
        nb.add(tab, text="SteamVR 連線")

        tk.Label(tab, text="SteamVR 連線即時診斷（雙向共享記憶體心跳）", bg=CARD, fg=SKY, font=("Microsoft JhengHei UI", 10, "bold")).pack(anchor=tk.W)

        self.diag_box = tk.Text(
            tab, height=13, bg="#0b1324", fg=FG, relief=tk.FLAT, padx=8, pady=8,
            font=("Consolas", 9), wrap=tk.WORD, state=tk.DISABLED,
        )
        self.diag_box.pack(fill=tk.X, pady=(6, 8))

        row1 = tk.Frame(tab, bg=CARD)
        row1.pack(fill=tk.X, pady=(0, 6))
        self._btn(row1, "安裝／修復驅動", "#2563eb", self._cmd_install_driver).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        self._btn(row1, "重新檢查", "#334155", self._cmd_refresh_diag).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0))

        row2 = tk.Frame(tab, bg=CARD)
        row2.pack(fill=tk.X, pady=(0, 10))
        self._btn(row2, "開啟驅動日誌", "#475569", self._cmd_open_log).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        self._btn(row2, "移除驅動", "#991b1b", self._cmd_uninstall_driver).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0))

        guide = (
            "正確連接 SteamVR 步驟：\n"
            "1. 先完全關閉 SteamVR，按上方「安裝／修復驅動」。\n"
            "   （會自動複製到純英文路徑 C:\\ProgramData\\MediaPipeVR，\n"
            "    註冊 vrpathreg 並開啟多驅動共存 + 解除安全模式封鎖）\n"
            "2. 重新啟動 SteamVR（與 Trinus VR 頭顯串流）。\n"
            "3. 看上方「SteamVR 驅動」變綠燈（90Hz 心跳）即代表連線成功！\n"
            "   SteamVR 狀態列會出現兩隻 Index 手把圖示。\n"
            "4. 想先驗證免鏡頭？按左下「開啟 SteamVR 測試模擬器」，\n"
            "   頭顯內應立刻看到左右手揮動與中指捏合。\n"
            "5. 支援 SteamVR Dashboard 雷射點擊與 VRChat 31 指骨。"
        )
        tk.Label(tab, text=guide, bg=CARD2, fg="#cbd5e1", justify=tk.LEFT, padx=10, pady=8, font=("Microsoft JhengHei UI", 8)).pack(fill=tk.BOTH, expand=True)

    # -------------------- Tab 2: Camera & Phone Compute Switch --------------------

    def _build_tab_cameras(self, nb: ttk.Notebook) -> None:
        tab = tk.Frame(nb, bg=CARD, padx=12, pady=10)
        nb.add(tab, text="鏡頭與算力切換")

        tk.Label(tab, text="1. 手機鏡頭運算模式（點選即時同步至手機）", bg=CARD, fg=SKY, font=("Microsoft JhengHei UI", 10, "bold")).pack(anchor=tk.W)
        self.compute_var = tk.StringVar(value=self.cfg.phone_compute_mode)
        for val, txt in (
            ("pc_offload", "電腦算（手機傳 JPEG 畫面 → 電腦跑 MediaPipe，手機省電不燙）"),
            ("phone_edge", "手機算（手機跑 MediaPipe → 傳 21 點座標，最省頻寬）"),
        ):
            tk.Radiobutton(
                tab, text=txt, value=val, variable=self.compute_var, wraplength=370, justify=tk.LEFT,
                bg=CARD, fg=FG, selectcolor=CARD2, activebackground=CARD, activeforeground=SKY,
                font=("Microsoft JhengHei UI", 9), command=self._on_compute_mode_change,
            ).pack(anchor=tk.W, pady=2)

        self.lbl_phone_info = tk.Label(tab, text="手機連線埠：UDP 8767（座標/搜尋）｜ TCP 8768（畫面串流）", bg=CARD2, fg=MUTED, padx=8, pady=6, font=("Consolas", 8), anchor=tk.W)
        self.lbl_phone_info.pack(fill=tk.X, pady=(4, 10))

        tk.Label(tab, text="2. 手部追蹤來源", bg=CARD, fg=SKY, font=("Microsoft JhengHei UI", 10, "bold")).pack(anchor=tk.W)
        self.hand_src_var = tk.StringVar(value=self.cfg.hand_source)
        for val, txt in (
            ("auto", "自動（優先使用頭顯內手機鏡頭，C300 負責全身）"),
            ("hmd_phone", "強制使用手機頭顯第一人稱（自動跟隨 Trinus 轉頭）"),
            ("external_cameras", "強制使用桌上外部鏡頭（手機放桌上或僅用 C300）"),
        ):
            tk.Radiobutton(
                tab, text=txt, value=val, variable=self.hand_src_var,
                bg=CARD, fg=FG, selectcolor=CARD2, activebackground=CARD, activeforeground=SKY,
                font=("Microsoft JhengHei UI", 8), command=self._apply_ui_cfg,
            ).pack(anchor=tk.W)

        tk.Label(tab, text="3. 電腦鏡頭（Anker PowerConf C300 全身追蹤）", bg=CARD, fg=SKY, font=("Microsoft JhengHei UI", 10, "bold")).pack(anchor=tk.W, pady=(10, 2))
        c_row = tk.Frame(tab, bg=CARD)
        c_row.pack(fill=tk.X)
        self.c300_enable_var = tk.BooleanVar(value=self.cfg.enable_pc_camera)
        tk.Checkbutton(
            c_row, text="啟用電腦攝影機  編號:", variable=self.c300_enable_var,
            bg=CARD, fg=FG, selectcolor=CARD2, activebackground=CARD, activeforeground=FG,
            font=("Microsoft JhengHei UI", 9), command=self._on_c300_toggle,
        ).pack(side=tk.LEFT)
        self.c300_idx_var = tk.IntVar(value=self.cfg.pc_camera_index)
        tk.Spinbox(c_row, from_=0, to=6, width=4, textvariable=self.c300_idx_var, command=self._on_c300_toggle).pack(side=tk.LEFT, padx=4)
        self.lbl_c300_status = tk.Label(c_row, text="未開啟", bg=CARD, fg=MUTED, font=("Microsoft JhengHei UI", 8))
        self.lbl_c300_status.pack(side=tk.RIGHT)

        flip_row = tk.Frame(tab, bg=CARD)
        flip_row.pack(fill=tk.X, pady=(4, 0))
        self.flip_phone_h_var = tk.BooleanVar(value=self.cfg.flip_phone_h)
        tk.Checkbutton(
            flip_row, text="手機鏡頭左右反轉", variable=self.flip_phone_h_var,
            bg=CARD, fg=AMBER, selectcolor=CARD2, activebackground=CARD, activeforeground=AMBER,
            font=("Microsoft JhengHei UI", 8, "bold"), command=self._apply_ui_cfg,
        ).pack(side=tk.LEFT)
        self.flip_c300_h_var = tk.BooleanVar(value=self.cfg.flip_c300_h)
        tk.Checkbutton(
            flip_row, text="C300 左右反轉", variable=self.flip_c300_h_var,
            bg=CARD, fg=AMBER, selectcolor=CARD2, activebackground=CARD, activeforeground=AMBER,
            font=("Microsoft JhengHei UI", 8, "bold"), command=self._apply_ui_cfg,
        ).pack(side=tk.LEFT, padx=(6, 0))
        self.swap_hands_var = tk.BooleanVar(value=self.cfg.swap_hands)
        tk.Checkbutton(
            flip_row, text="左右手互換", variable=self.swap_hands_var,
            bg=CARD, fg=FG, selectcolor=CARD2, activebackground=CARD, activeforeground=FG,
            font=("Microsoft JhengHei UI", 8), command=self._apply_ui_cfg,
        ).pack(side=tk.RIGHT)

        tk.Label(tab, text="4. 全身追蹤（FBT）與 Trinus 6DoF", bg=CARD, fg=SKY, font=("Microsoft JhengHei UI", 10, "bold")).pack(anchor=tk.W, pady=(10, 2))
        f_row = tk.Frame(tab, bg=CARD)
        f_row.pack(fill=tk.X)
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
        ).pack(anchor=tk.W, pady=(4, 2))

        fp_slot_row = tk.Frame(tab, bg=CARD)
        fp_slot_row.pack(fill=tk.X)
        tk.Label(fp_slot_row, text="FreePIE 槽位:", bg=CARD, fg=MUTED, font=("Microsoft JhengHei UI", 8)).pack(side=tk.LEFT)
        self.freepie_slot_var = tk.StringVar(value=self.cfg.trinus_freepie_slot)
        for val, txt in (("both", "0+1同時"), ("slot0", "Slot0(CBVR)"), ("slot1", "Slot1(新版)")):
            tk.Radiobutton(
                fp_slot_row, text=txt, value=val, variable=self.freepie_slot_var,
                bg=CARD, fg=FG, selectcolor=CARD2, activebackground=CARD, activeforeground=SKY,
                font=("Microsoft JhengHei UI", 8), command=self._apply_ui_cfg,
            ).pack(side=tk.LEFT, padx=2)

        fp_scale_row = tk.Frame(tab, bg=CARD)
        fp_scale_row.pack(fill=tk.X, pady=(2, 2))
        tk.Label(fp_scale_row, text="倍率:", bg=CARD, fg=MUTED, font=("Microsoft JhengHei UI", 8)).pack(side=tk.LEFT)
        self.freepie_scale_var = tk.DoubleVar(value=float(self.cfg.trinus_pos_scale))
        for val, txt in ((1.0, "1x(公尺)"), (10.0, "10x"), (100.0, "100x(公分)")):
            tk.Radiobutton(
                fp_scale_row, text=txt, value=val, variable=self.freepie_scale_var,
                bg=CARD, fg=FG, selectcolor=CARD2, activebackground=CARD, activeforeground=SKY,
                font=("Microsoft JhengHei UI", 8), command=self._apply_ui_cfg,
            ).pack(side=tk.LEFT, padx=2)
        self.freepie_invz_var = tk.BooleanVar(value=self.cfg.trinus_invert_z)
        tk.Checkbutton(
            fp_scale_row, text="反轉Z", variable=self.freepie_invz_var,
            bg=CARD, fg=FG, selectcolor=CARD2, activebackground=CARD, activeforeground=FG,
            font=("Microsoft JhengHei UI", 8), command=self._apply_ui_cfg,
        ).pack(side=tk.RIGHT)

        fp_act_row = tk.Frame(tab, bg=CARD)
        fp_act_row.pack(fill=tk.X, pady=(2, 0))
        self._btn(fp_act_row, "歸零頭部 6DoF 原點", "#0284c7", self._cmd_recenter_head).pack(side=tk.LEFT)
        self.lbl_freepie_xyz = tk.Label(fp_act_row, text="FPGeneric: X+0.00 Y+0.00 Z+0.00", bg=CARD, fg=MUTED, font=("Consolas", 8))
        self.lbl_freepie_xyz.pack(side=tk.RIGHT)

    # -------------------- Tab 3: Gesture Buttons & Smoothing --------------------

    def _build_tab_tuning(self, nb: ttk.Notebook) -> None:
        tab = tk.Frame(nb, bg=CARD, padx=12, pady=10)
        nb.add(tab, text="手勢按鍵與防抖")

        tk.Label(tab, text="主按鍵捏合手指（預設中指＋拇指，避免食指誤觸）", bg=CARD, fg=SKY, font=("Microsoft JhengHei UI", 9, "bold")).pack(anchor=tk.W)
        p_row = tk.Frame(tab, bg=CARD)
        p_row.pack(fill=tk.X, pady=(2, 4))
        self.click_finger_var = tk.StringVar(value=self.cfg.click_pinch_finger)
        for val, txt in (("middle", "中指＋拇指（推薦防誤觸）"), ("index", "食指＋拇指 (VP)")):
            tk.Radiobutton(
                p_row, text=txt, value=val, variable=self.click_finger_var,
                bg=CARD, fg=FG, selectcolor=CARD2, activebackground=CARD, activeforeground=SKY,
                font=("Microsoft JhengHei UI", 9), command=self._apply_ui_cfg,
            ).pack(side=tk.LEFT, padx=(0, 8))

        self.pinch_btns_var = tk.BooleanVar(value=self.cfg.pinch_buttons_in_skeletal)
        tk.Checkbutton(
            tab, text="純骨架模式送出捏合按鍵（中指主鍵 / 無名指短按A / 捏拖搖桿 / 小指B）",
            variable=self.pinch_btns_var, wraplength=370, justify=tk.LEFT,
            bg=CARD, fg=FG, selectcolor=CARD2, activebackground=CARD, activeforeground=FG,
            font=("Microsoft JhengHei UI", 8), command=self._apply_ui_cfg,
        ).pack(anchor=tk.W)

        self.legacy_var = tk.BooleanVar(value=self.cfg.legacy_controller_emulation)
        tk.Checkbutton(
            tab, text="額外輸出手掌握拳 Grip（舊遊戲相容）",
            variable=self.legacy_var, bg=CARD, fg=FG, selectcolor=CARD2,
            activebackground=CARD, activeforeground=FG, font=("Microsoft JhengHei UI", 8),
            command=self._apply_ui_cfg,
        ).pack(anchor=tk.W)

        self.show_ctrl_var = tk.BooleanVar(value=self.cfg.show_controller_model)
        tk.Checkbutton(
            tab, text="顯示手把 3D 模型（除錯用；不勾＝純裸手隱藏手把）",
            variable=self.show_ctrl_var, bg=CARD, fg=MUTED, selectcolor=CARD2,
            activebackground=CARD, activeforeground=FG, font=("Microsoft JhengHei UI", 8),
            command=self._apply_ui_cfg,
        ).pack(anchor=tk.W, pady=(0, 6))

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
            row.pack(fill=tk.X, pady=2)
            tk.Label(row, text=label, bg=CARD, fg="#cbd5e1", font=("Microsoft JhengHei UI", 8)).pack(side=tk.LEFT)
            val_lbl = tk.Label(row, text=f"{var.get():.2f}", bg=CARD, fg=SKY, font=("Consolas", 8, "bold"))
            val_lbl.pack(side=tk.RIGHT)
            sc = tk.Scale(
                tab, from_=mn, to=mx, resolution=res, orient=tk.HORIZONTAL, variable=var,
                showvalue=False, bg=CARD, fg=FG, troughcolor=CARD2, highlightthickness=0,
                command=lambda v, l=val_lbl: (l.config(text=f"{float(v):.2f}"), self._apply_ui_cfg()),
            )
            sc.pack(fill=tk.X)

        self._btn(tab, "恢復預設參數", "#475569", self._cmd_reset_defaults).pack(fill=tk.X, pady=(8, 0))

    # -------------------- Commands --------------------

    def _apply_ui_cfg(self) -> None:
        with self.cfg_lock:
            self.cfg.phone_compute_mode = self.compute_var.get()
            self.cfg.hand_source = self.hand_src_var.get()
            self.cfg.fbt_mode = self.fbt_var.get()
            self.cfg.enable_trinus_head_6dof = self.trinus_6dof_var.get()
            self.cfg.trinus_freepie_slot = self.freepie_slot_var.get()
            self.cfg.trinus_pos_scale = float(self.freepie_scale_var.get())
            self.cfg.trinus_invert_z = self.freepie_invz_var.get()
            self.cfg.flip_phone_h = self.flip_phone_h_var.get()
            self.cfg.flip_c300_h = self.flip_c300_h_var.get()
            self.cfg.swap_hands = self.swap_hands_var.get()
            self.phone_rx.flip_phone_h = self.cfg.flip_phone_h
            self.phone_rx.swap_hands = self.cfg.swap_hands
            self.vision_hub.flip_c300_h = self.cfg.flip_c300_h
            self.vision_hub.swap_hands = self.cfg.swap_hands
            self.cfg.click_pinch_finger = self.click_finger_var.get()
            self.cfg.pinch_buttons_in_skeletal = self.pinch_btns_var.get()
            self.cfg.legacy_controller_emulation = self.legacy_var.get()
            self.cfg.show_controller_model = self.show_ctrl_var.get()
            for attr, var in self.sliders.items():
                setattr(self.cfg, attr, float(var.get()))
            self.cfg.pinch_release_mm = self.cfg.pinch_activate_mm + 10.0
            save_config(self.cfg)
        self._sync_quick_buttons()

    def _on_compute_mode_change(self) -> None:
        self._apply_ui_cfg()
        mode = self.compute_var.get()
        pushed = self.phone_rx.push_compute_mode_to_phone(mode)
        if pushed:
            label = "電腦算（手機傳畫面）" if mode == "pc_offload" else "手機算（手機傳座標）"
            self.lbl_phone_info.config(text=f"已通知手機即時切換為：{label}", fg=GREEN)

    def _cmd_flip_compute(self) -> None:
        nxt = "phone_edge" if self.compute_var.get() == "pc_offload" else "pc_offload"
        self.compute_var.set(nxt)
        self._on_compute_mode_change()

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
            self.btn_sim.config(text="關閉 SteamVR 測試模擬器（運行中）", bg="#d97706")
        else:
            self.btn_sim.config(text="開啟 SteamVR 測試模擬器", bg="#0d9488")
        mode_txt = "電腦算（傳畫面）" if self.cfg.phone_compute_mode == "pc_offload" else "手機算（傳座標）"
        self.btn_flip_compute.config(text=f"算力切換：{mode_txt}")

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

    def _cmd_recenter_head(self) -> None:
        with self._state_lock:
            self._head_origin = None
            self._latest_freepie_xyz = (0.0, 0.0, 0.0)
        self.bridge.write_freepie_head_pos(0.0, 0.0, 0.0, self.cfg.trinus_freepie_slot)

    def _cmd_refresh_diag(self) -> None:
        self._latest_diag = get_steamvr_diagnostics()
        self._render_diag_text()

    def _cmd_reset_defaults(self) -> None:
        fresh = StudioConfig()
        with self.cfg_lock:
            self.cfg = fresh
            save_config(self.cfg)
        self.compute_var.set(fresh.phone_compute_mode)
        self.hand_src_var.set(fresh.hand_source)
        self.fbt_var.set(fresh.fbt_mode)
        self.freepie_slot_var.set(fresh.trinus_freepie_slot)
        self.freepie_scale_var.set(fresh.trinus_pos_scale)
        self.freepie_invz_var.set(fresh.trinus_invert_z)
        self.flip_phone_h_var.set(fresh.flip_phone_h)
        self.flip_c300_h_var.set(fresh.flip_c300_h)
        self.swap_hands_var.set(fresh.swap_hands)
        self.phone_rx.flip_phone_h = fresh.flip_phone_h
        self.phone_rx.swap_hands = fresh.swap_hands
        self.vision_hub.flip_c300_h = fresh.flip_c300_h
        self.vision_hub.swap_hands = fresh.swap_hands
        self.click_finger_var.set(fresh.click_pinch_finger)
        self.pinch_btns_var.set(fresh.pinch_buttons_in_skeletal)
        self.legacy_var.set(fresh.legacy_controller_emulation)
        self.show_ctrl_var.set(fresh.show_controller_model)
        for attr, var in self.sliders.items():
            var.set(float(getattr(fresh, attr)))
        self.fusion.reset()
        self.left_solver.reset()
        self.right_solver.reset()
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

            obs_map: Dict[str, CameraObservation] = {}
            if cfg.simulator_mode:
                lh_pts, rh_pts = generate_simulator_hands(now_ms, pinch_middle=(cfg.click_pinch_finger != "index"))
                left_h = self.left_solver.solve(lh_pts, 2, cfg, now_ms)
                right_h = self.right_solver.solve(rh_pts, 2, cfg, now_ms)
                trackers = self.fbt_solver.solve([(0.0, 1.0, 0.0)] * 33, False, cfg, now_ms)[0]
                head_6dof = (0.0, 1.55, 0.0)
                body_tracked = False
                hands_head_rel = True
            else:
                if cfg.enable_pc_camera:
                    c_obs, _ = self.vision_hub.get_latest_c300()
                    if c_obs and (now_ms - c_obs.timestamp_ms) < 350.0:
                        obs_map["c300_wide"] = c_obs
                for role, p_obs in self.phone_rx.get_fresh_observations().items():
                    obs_map[role] = p_obs

                fused = self.fusion.fuse(obs_map, cfg, now_ms)
                body_tracked = bool(fused["body_tracked"])
                left_h = self.left_solver.solve(fused["left_hand_21"], fused["left_cams"], cfg, now_ms)
                right_h = self.right_solver.solve(fused["right_hand_21"], fused["right_cams"], cfg, now_ms)
                trackers, head_6dof = self.fbt_solver.solve(fused["body33"], body_tracked, cfg, now_ms)
                hands_head_rel = fused["hands_head_relative"]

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
            drv_st = self.bridge.read_driver_status()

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
            f"{mark(d.multi_driver_enabled)} 多驅動共存 (activateMultipleDrivers)：{'已開啟' if d.multi_driver_enabled else '未開啟（與 Trinus 衝突）'}",
            f"{mark(not d.blocked_by_safe_mode)} 安全模式狀態：{'正常' if not d.blocked_by_safe_mode else '被 SteamVR 安全模式封鎖！請按修復'}",
            f"{mark(d.vrserver_running)} SteamVR 進程 (vrserver.exe)：{'運行中' if d.vrserver_running else '未啟動'}",
            f"{mark(st.connected)} 驅動即時心跳：{'已連線 ' + st.driver_version_str + f' (已收 {st.packets_applied} 幀)' if st.connected else '尚未連線（安裝後請重開 SteamVR）'}",
            f"{mark(st.hmd_pose_valid)} HMD 頭顯姿態：{'已抓到 Trinus/HMD 姿態' if st.hmd_pose_valid else '尚無 HMD（暫以預設頭高顯示手部）'}",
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

        # Update top badges
        if st.connected:
            self.lbl_steamvr_badge.config(text=f"● SteamVR 驅動已連線 ({st.packets_applied}幀)", fg=GREEN)
        else:
            self.lbl_steamvr_badge.config(text="● SteamVR 驅動未載入", fg=AMBER)

        if st.hmd_pose_valid:
            self.lbl_hmd_badge.config(text="● HMD 姿態正常", fg=GREEN)
        else:
            self.lbl_hmd_badge.config(text="● 無 HMD (預設頭高)", fg=MUTED)

        if self.phone_rx.active_phone_mode != "未連線":
            self.lbl_phone_badge.config(
                text=f"● 手機: {self.phone_rx.active_phone_mode} · {self.phone_rx.phone_fps}fps · {self.phone_rx.phone_kbps:.0f}KB/s",
                fg=GREEN,
            )
            self.lbl_phone_info.config(
                text=f"已連線手機 {self.phone_rx.phone_ip} | {self.phone_rx.active_phone_mode} ({self.phone_rx.phone_kbps:.0f} KB/s)",
                fg=TEAL,
            )
        else:
            self.lbl_phone_badge.config(text="● 手機: 等待連線 (UDP 8767 / TCP 8768)", fg=MUTED)

        self.lbl_fps_badge.config(text=f"{fps} Hz")
        self.lbl_c300_status.config(text=self.vision_hub.c300_status)
        with self._state_lock:
            fx, fy, fz = self._latest_freepie_xyz
        self.lbl_freepie_xyz.config(text=f"FPGeneric: X{fx:+.2f} Y{fy:+.2f} Z{fz:+.2f}")

        # Update pinch bars
        use_mid = self.cfg.click_pinch_finger != "index"
        clabel = "中指按鍵" if use_mid else "食指按鍵"

        def fmt_hand(name: str, h: Optional[SolvedHand]) -> Tuple[str, str]:
            if not h or not h.tracked:
                return f"{name}：未偵測", MUTED
            mm = h.pinch.middle_mm if use_mid else h.pinch.index_mm
            trig = " [按下!]" if h.pinch.click_pressed else ""
            a = " [A]" if h.pinch.button_a else ""
            b = " [B]" if h.pinch.button_b else ""
            jx, jy = h.pinch.joystick_xy
            joy = f" 搖桿({jx:+.1f},{jy:+.1f})" if abs(jx) + abs(jy) > 0.05 else ""
            txt = f"{name}({h.active_cameras}鏡) | {clabel}: {mm:4.0f}mm{trig}{a}{b}{joy}"
            return txt, AMBER if h.pinch.click_pressed else (TEAL if name == "左手" else SKY)

        lt, lc = fmt_hand("左手", lh)
        rt, rc = fmt_hand("右手", rh)
        self.lbl_left_pinch.config(text=lt, fg=lc)
        self.lbl_right_pinch.config(text=rt, fg=rc)

        # Render live preview image
        self._render_preview(obs)
        self.root.after(40, self._ui_tick)  # ~25 FPS UI refresh

    def _render_preview(self, obs: Dict[str, CameraObservation]) -> None:
        src_pref = self.preview_src_var.get()
        phone_rgb = self.phone_rx.get_latest_phone_rgb()
        _, c300_rgb = self.vision_hub.get_latest_c300()

        rgb: Optional[np.ndarray] = None
        overlay_obs: Optional[CameraObservation] = None
        title = "即時鏡頭與手部骨架預覽"

        if src_pref == "c300" and c300_rgb is not None:
            rgb = c300_rgb
            overlay_obs = obs.get("c300_wide")
            title = "電腦 Anker C300 畫面"
        elif src_pref == "phone" and phone_rgb is not None:
            rgb = phone_rgb
            overlay_obs = obs.get(self.phone_rx.latest_phone_role) or obs.get("phone_ultrawide")
            title = "手機頭顯鏡頭畫面（電腦端算）"
        else:
            if phone_rgb is not None and self.phone_rx.active_phone_mode.startswith("電腦端算"):
                rgb = phone_rgb
                overlay_obs = obs.get(self.phone_rx.latest_phone_role) or obs.get("phone_ultrawide")
                title = "手機頭顯即時鏡頭畫面（電腦端算 MediaPipe）"
            elif c300_rgb is not None:
                rgb = c300_rgb
                overlay_obs = obs.get("c300_wide")
                title = "電腦 Anker C300 畫面"
            else:
                overlay_obs = obs.get("phone_ultrawide") or obs.get("phone_main")
                title = "手機端算模式（2D 座標預覽）" if overlay_obs else (
                    "SteamVR 測試模擬器運行中（已送出雙手骨架至 SteamVR）" if self.cfg.simulator_mode else "等待手機或攝影機連線..."
                )

        self.lbl_preview_title.config(text=title)
        w = max(360, min(720, self.preview_label.winfo_width() or 640))
        h = max(240, min(440, self.preview_label.winfo_height() or 360))

        if rgb is not None:
            pil = Image.fromarray(rgb).resize((w, h), Image.Resampling.BILINEAR)
        else:
            pil = Image.new("RGB", (w, h), (7, 13, 28))

        draw = ImageDraw.Draw(pil)
        if overlay_obs:
            for hand_2d, color in ((overlay_obs.left_hand_2d, (20, 184, 166)), (overlay_obs.right_hand_2d, (56, 189, 248))):
                if not hand_2d or len(hand_2d) < 21:
                    continue
                pts = [(int(lm.u * w), int(lm.v * h)) for lm in hand_2d]
                for a, b in HAND_CONNECTIONS:
                    draw.line([pts[a], pts[b]], fill=color, width=2)
                for px, py in pts:
                    draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=color)
                # Highlight thumb (4) <-> middle (12) click line
                tip_idx = 8 if self.cfg.click_pinch_finger == "index" else 12
                draw.line([pts[4], pts[tip_idx]], fill=(245, 158, 11), width=2)

        self._preview_photo = ImageTk.PhotoImage(pil)
        self.preview_label.config(image=self._preview_photo, text="")

    def _on_close(self) -> None:
        self._stop.set()
        self.phone_rx.stop()
        self.vision_hub.close()
        self.bridge.close()
        self.root.destroy()


def run_gui() -> None:
    root = tk.Tk()
    MediaPipeVRDesktopApp(root)
    root.mainloop()
