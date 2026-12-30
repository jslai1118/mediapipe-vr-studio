"""
Native Windows Desktop GUI for MediaPipe VR Studio v2.2 (Zero web browser required).
Liquid Glass & Precision Hardware Studio Edition:
  - Deep obsidian canvas (#0E1015) + molten amber-orange glass (#FF8636) + smoked glass capsules
  - Zero-reflow floating Liquid Glass sidebar: smoothly glides over the left edge with real-time
    Gaussian frost, edge refraction, vibrancy boost & prismatic rim light — NEVER resizes or redraws main content!
  - Camera Views (`視角`): 4 glossy top glass capsule tabs (`電腦視角`, `手機主鏡`, `手機廣角`, `固定第三人稱`)
    + smooth rounded-corner viewport with frosted glass HUD badges & Fixed 3rd-Person 3D Stage
  - Dashboard (`儀錶板`): elevated glass KPI cards, live pinch proximity meters, glossy quick actions & diagnostics
  - Settings (`設定`): 100% custom glass controls (SegmentedGlassControl, GlassToggleSwitch, GlassSlider, GlassStepper)
"""

from dataclasses import asdict
import json
import os
from pathlib import Path
import threading
import time
import tkinter as tk
from tkinter import messagebox
from typing import Dict, List, Optional, Tuple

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
from ui_widgets import (
    AMBER,
    BG_DARK,
    BLACK_PILL,
    BLACK_PILL_HOVER,
    CARD_BORDER,
    GREEN,
    MONO_FONT,
    ORANGE,
    ORANGE_HOVER,
    ORANGE_MUTED,
    PILL_GRAY,
    PILL_GRAY_HOVER,
    PURPLE,
    RED,
    SKY,
    SURFACE_CARD,
    SURFACE_INSET,
    TEXT_DIM,
    TEXT_LIGHT,
    TEXT_MUTED,
    TEXT_WHITE,
    UI_FONT,
    CircleMenuButton,
    GlassSlider,
    GlassStepper,
    GlassToggleSwitch,
    LiquidGlassSidebar,
    PillButton,
    PinchMeterBar,
    RoundedMaskCache,
    RoundedPanelFrame,
    SegmentedGlassControl,
    render_glass_capsule_image,
    render_placeholder_stage,
    render_third_person_3d_stage,
    stamp_frosted_hud_pill,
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

VIEW_TABS = [
    ("pc", "電腦視角"),
    ("phone_main", "手機主鏡"),
    ("phone_uw", "手機廣角"),
    ("third_person", "固定第三人稱"),
]

DRAWER_W = 236
DRAWER_OPEN_X = 10
DRAWER_CLOSED_X = -240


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
        self.root.title(f"MediaPipe VR Studio {DISPLAY_VERSION}")
        self.root.geometry("1280x760")
        self.root.minsize(1060, 660)
        self.root.configure(bg=BG_DARK)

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
        self._mask_cache = RoundedMaskCache()

        self._sync_hub_flags()
        self.phone_hub.start()
        for raw_ip in self.cfg.manual_phone_ips.split(","):
            if raw_ip.strip():
                self.phone_hub.connect_manual_phone(raw_ip.strip())
        if self.cfg.enable_pc_camera:
            self.vision_hub.start_pc_camera(self.cfg.pc_camera_index)

        # Navigation & zero-reflow Liquid Glass drawer state
        self._sidebar_open = False
        self._sidebar_anim_id: Optional[str] = None
        self._sidebar_cur_x: float = float(DRAWER_CLOSED_X)
        self._sidebar_last_glass_ts: float = 0.0
        self._current_page = "views"  # 'views' | 'dashboard' | 'settings'
        self._current_view = "pc"     # 'pc' | 'phone_main' | 'phone_uw' | 'third_person'
        self._third_person_prefer_3d = False
        self._last_viewport_img: Optional[Image.Image] = None

        # Shared telemetry read by UI timer
        self._stop = threading.Event()
        self._state_lock = threading.Lock()
        self._latest_left: Optional[SolvedHand] = None
        self._latest_right: Optional[SolvedHand] = None
        self._latest_body33: Optional[List[Tuple[float, float, float]]] = None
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

        self._view_tab_buttons: Dict[str, PillButton] = {}
        self._kpi_dots: Dict[str, tk.Canvas] = {}

        self._build_root_shell()
        self._switch_page("views")

        self._worker = threading.Thread(target=self._tracking_loop, daemon=True, name="Tracking60Hz")
        self._worker.start()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.bind("<Escape>", lambda _e: self._set_sidebar_open(False) if self._sidebar_open else None)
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
                f"已校正 (身高 {c.player_height_meters:.2f}m) · "
                f"C300({c.c300_pos[0]:+.2f}, 高{c.c300_pos[1]:.2f}, Z{c.c300_pos[2]:+.2f}) · "
                f"A54({c.desk_pos[0]:+.2f}, 高{c.desk_pos[1]:.2f}, Z{c.desk_pos[2]:+.2f})"
            )
        side_txt = "AG32C 左側" if c.desk_phone_side == "left" else "AG32C 右側"
        return f"尚未執行自動校正（預設：C300 高 1.32m + A54 {side_txt} 高 0.86m）"

    # -------------------- Root Shell Layout (Zero-Reflow Floating Liquid Glass) --------------------

    def _build_root_shell(self) -> None:
        self.shell = tk.Frame(self.root, bg=BG_DARK)
        self.shell.pack(fill=tk.BOTH, expand=True)

        # Main Content Area is FIXED ONCE — NEVER resized, unpacked, or reflowed when toggling menu!
        self.main_area = tk.Frame(self.shell, bg=BG_DARK)
        self.main_area.pack(fill=tk.BOTH, expand=True, padx=(88, 36), pady=(10, 14))

        # Three full pages inside fixed main_area
        self.page_views = tk.Frame(self.main_area, bg=BG_DARK)
        self.page_dashboard = tk.Frame(self.main_area, bg=BG_DARK)
        self.page_settings = tk.Frame(self.main_area, bg=BG_DARK)

        self._build_page_views()
        self._build_page_dashboard()
        self._build_page_settings()

        # Top-left Liquid Glass circular menu button (sits cleanly in the 88px left rail)
        self.collapsed_menu_btn = CircleMenuButton(
            self.shell, size=60, parent_bg=BG_DARK, command=self._toggle_sidebar
        )
        self.collapsed_menu_btn.place(x=14, y=10)
        tk.Misc.lift(self.collapsed_menu_btn)

        # Floating Liquid Glass Sidebar Overlay (placed OVER shell, zero reflow!)
        self.sidebar_drawer = LiquidGlassSidebar(
            self.shell,
            width=DRAWER_W,
            version_text=DISPLAY_VERSION,
            on_toggle=self._toggle_sidebar,
            on_select_page=self._on_sidebar_select_page,
        )

        # Close floating drawer gently when clicking on main viewport / background
        self.viewport_canvas.bind("<Button-1>", self._on_outside_click, add="+")
        self.shell.bind("<Configure>", self._on_shell_resize)

    def _on_shell_resize(self, _ev=None) -> None:
        if self._sidebar_open or self._sidebar_cur_x > DRAWER_CLOSED_X + 4:
            self._place_sidebar_at(int(round(self._sidebar_cur_x)), force_glass=True)

    def _on_outside_click(self, _ev=None) -> None:
        if self._sidebar_open:
            self._set_sidebar_open(False)

    def _on_sidebar_select_page(self, page: str) -> None:
        self._switch_page(page)
        # Keep sidebar responsive and re-composite glass over the newly selected page
        if self._sidebar_open:
            self.root.after(20, lambda: self._refresh_sidebar_glass(force=True))

    def _toggle_sidebar(self) -> None:
        self._set_sidebar_open(not self._sidebar_open)

    def _set_sidebar_open(self, target_open: bool, instant: bool = False) -> None:
        self._sidebar_open = target_open
        if self._sidebar_anim_id is not None:
            try:
                self.root.after_cancel(self._sidebar_anim_id)
            except Exception:
                pass
            self._sidebar_anim_id = None

        if instant:
            if target_open:
                self._sidebar_cur_x = float(DRAWER_OPEN_X)
                self._place_sidebar_at(DRAWER_OPEN_X, force_glass=True)
            else:
                self._sidebar_cur_x = float(DRAWER_CLOSED_X)
                self.sidebar_drawer.place_forget()
                tk.Misc.lift(self.collapsed_menu_btn)
            return

        # Smooth 135ms ease-out cubic glide — main content NEVER moves or redraws!
        start_x = self._sidebar_cur_x
        end_x = float(DRAWER_OPEN_X if target_open else DRAWER_CLOSED_X)
        t_start = time.monotonic()
        duration = 0.14

        def step() -> None:
            if self._stop.is_set():
                return
            u = min(1.0, (time.monotonic() - t_start) / duration)
            ease = 1.0 - (1.0 - u) ** 3
            cx = start_x + (end_x - start_x) * ease
            self._sidebar_cur_x = cx
            if not target_open and u >= 1.0:
                self.sidebar_drawer.place_forget()
                tk.Misc.lift(self.collapsed_menu_btn)
                self._sidebar_anim_id = None
                return
            self._place_sidebar_at(int(round(cx)), force_glass=True)
            if u < 1.0:
                self._sidebar_anim_id = self.root.after(14, step)
            else:
                self._sidebar_anim_id = None

        step()

    def _place_sidebar_at(self, drawer_x: int, force_glass: bool = False) -> None:
        sh = max(320, self.shell.winfo_height())
        drawer_y = 6
        drawer_h = max(300, sh - 12)
        self._refresh_sidebar_glass(drawer_x=drawer_x, drawer_y=drawer_y, drawer_h=drawer_h, force=force_glass)
        self.sidebar_drawer.place(x=drawer_x, y=drawer_y, width=DRAWER_W, height=drawer_h)
        tk.Misc.lift(self.sidebar_drawer)

    def _compose_sidebar_backdrop(self, drawer_x: int, drawer_y: int, drawer_w: int, drawer_h: int) -> Image.Image:
        """
        Builds a pixel-aligned snapshot of what lies literally behind the floating Liquid Glass drawer:
          - On `視角` page: live glowing `電腦視角` pill + actual live camera/3D viewport pixels!
          - On `儀錶板` / `設定` pages: aligned elevated card geometry + ambient warm studio glow!
        Result: true seamless rounded corners AND real live refraction through frosted Liquid Glass!
        """
        r0, g0, b0 = 14, 16, 21  # BG_DARK
        bg = Image.new("RGB", (drawer_w, drawer_h), (r0, g0, b0))

        shell_rx = self.shell.winfo_rootx()
        shell_ry = self.shell.winfo_rooty()

        if self._current_page == "views":
            # 1. Paste exact pixel-aligned slice of the first top tab (`電腦視角`) behind the drawer
            pc_btn = self._view_tab_buttons.get("pc")
            if pc_btn is not None and pc_btn.winfo_width() > 20:
                tx = (pc_btn.winfo_rootx() - shell_rx) - drawer_x
                ty = (pc_btn.winfo_rooty() - shell_ry) - drawer_y
                tw, th = pc_btn.winfo_width(), pc_btn.winfo_height()
                is_act = (self._current_view == "pc")
                tab_img = render_glass_capsule_image(
                    tw, th,
                    fill=ORANGE if is_act else PILL_GRAY,
                    parent_bg=BG_DARK,
                    gloss=True,
                    luminous=is_act,
                )
                bg.paste(tab_img, (tx, ty))

            # 2. Paste exact pixel-aligned live slice of the rounded camera/3D viewport behind the drawer
            if self._last_viewport_img is not None and self.viewport_canvas.winfo_width() > 40:
                vx = (self.viewport_canvas.winfo_rootx() - shell_rx) - drawer_x
                vy = (self.viewport_canvas.winfo_rooty() - shell_ry) - drawer_y
                bg.paste(self._last_viewport_img, (vx, vy))
        else:
            # Dashboard / Settings: composite subtle pixel-aligned glass card reflections + warm header glow
            draw = ImageDraw.Draw(bg)
            mx = 88 - drawer_x
            if mx < drawer_w:
                # Warm orange glow bleeding from the page title ("儀錶板" / "設定")
                yy = np.linspace(0, drawer_h - 1, drawer_h, dtype=np.float32)[:, None]
                xx = np.linspace(0, drawer_w - 1, drawer_w, dtype=np.float32)[None, :]
                g_hdr = np.exp(-(((xx - (mx + 56)) / 95.0) ** 2 + ((yy - 26.0) / 34.0) ** 2))
                g_btn = np.exp(-(((xx - (mx + 70)) / 90.0) ** 2 + ((yy - 275.0) / 55.0) ** 2)) if self._current_page == "dashboard" else 0.0
                arr = np.asarray(bg, dtype=np.float32)
                arr[:, :, 0] = np.clip(arr[:, :, 0] + g_hdr * 135.0 + g_btn * 145.0, 0, 255)
                arr[:, :, 1] = np.clip(arr[:, :, 1] + g_hdr * 66.0 + g_btn * 68.0, 0, 255)
                arr[:, :, 2] = np.clip(arr[:, :, 2] + g_hdr * 24.0 + g_btn * 26.0, 0, 255)
                bg = Image.fromarray(arr.astype(np.uint8), mode="RGB")
                draw = ImageDraw.Draw(bg)
                # Subtle card silhouettes at exact Y ranges so frosted glass shows realistic depth bands
                if self._current_page == "dashboard":
                    for y0, y1 in ((56, 148), (158, 244), (306, drawer_h - 18)):
                        draw.rounded_rectangle((mx, y0, drawer_w + 40, y1), radius=20, fill=(26, 31, 42))
                else:
                    for y0, y1 in ((56, 286), (296, drawer_h - 18)):
                        draw.rounded_rectangle((mx, y0, drawer_w + 40, y1), radius=22, fill=(26, 31, 42))

        return bg

    def _refresh_sidebar_glass(
        self,
        drawer_x: Optional[int] = None,
        drawer_y: int = 6,
        drawer_h: Optional[int] = None,
        force: bool = False,
    ) -> None:
        now = time.monotonic()
        if not force and (now - self._sidebar_last_glass_ts) < 0.065:
            return
        self._sidebar_last_glass_ts = now
        dx = int(round(self._sidebar_cur_x)) if drawer_x is None else drawer_x
        dh = max(300, self.shell.winfo_height() - 12) if drawer_h is None else drawer_h
        backdrop = self._compose_sidebar_backdrop(dx, drawer_y, DRAWER_W, dh)
        self.sidebar_drawer.render(backdrop_rgb=backdrop, height=dh)

    def _switch_page(self, page: str) -> None:
        self._current_page = page
        self.sidebar_drawer.set_active_page(page)
        for frame in (self.page_views, self.page_dashboard, self.page_settings):
            frame.pack_forget()
        if page == "views":
            self.page_views.pack(fill=tk.BOTH, expand=True)
        elif page == "dashboard":
            self.page_dashboard.pack(fill=tk.BOTH, expand=True)
            self._render_diag_text()
        elif page == "settings":
            self.page_settings.pack(fill=tk.BOTH, expand=True)

    # -------------------- Page 1: 視角 (Liquid Glass Top Pills + Rounded Viewport) --------------------

    def _build_page_views(self) -> None:
        # Top 4 equal-width glossy Liquid Glass capsule pills: 電腦視角 | 手機主鏡 | 手機廣角 | 固定第三人稱
        self.views_top_bar = tk.Frame(self.page_views, bg=BG_DARK, height=62)
        self.views_top_bar.pack(fill=tk.X, pady=(0, 14))
        for col in range(4):
            self.views_top_bar.grid_columnconfigure(col, weight=1, uniform="vtabs")

        for idx, (key, title) in enumerate(VIEW_TABS):
            btn = PillButton(
                self.views_top_bar,
                text=title,
                height=56,
                width=220,
                parent_bg=BG_DARK,
                fill=PILL_GRAY,
                hover_fill=PILL_GRAY_HOVER,
                active_fill=ORANGE,
                text_color=ORANGE_MUTED,
                active_text_color=TEXT_WHITE,
                font_size=13,
                bold=True,
                active=(key == self._current_view),
                command=lambda k=key: self._select_view_tab(k),
            )
            pad_l = 0 if idx == 0 else 7
            pad_r = 0 if idx == 3 else 7
            btn.grid(row=0, column=idx, sticky="ew", padx=(pad_l, pad_r))
            self._view_tab_buttons[key] = btn

        # Massive smooth rounded-corner viewport with subtle glass bezel
        self.viewport_host = tk.Frame(self.page_views, bg=BG_DARK)
        self.viewport_host.pack(fill=tk.BOTH, expand=True)

        self.viewport_canvas = tk.Canvas(self.viewport_host, bg=BG_DARK, highlightthickness=0, bd=0)
        self.viewport_canvas.pack(fill=tk.BOTH, expand=True)
        self._vp_img_id = self.viewport_canvas.create_image(0, 0, anchor=tk.NW)
        self._vp_center_title_id = self.viewport_canvas.create_text(
            400, 220, text="", fill=TEXT_WHITE, font=(UI_FONT, 17, "bold"), justify=tk.CENTER
        )
        self._vp_center_sub_id = self.viewport_canvas.create_text(
            400, 258, text="", fill=TEXT_MUTED, font=(UI_FONT, 10), justify=tk.CENTER
        )
        # ClearType text rendered cleanly on top of our PIL frosted glass HUD pills!
        self._vp_top_txt_id = self.viewport_canvas.create_text(
            36, 26, text="", fill=TEXT_LIGHT, anchor=tk.NW, font=(UI_FONT, 9, "bold")
        )
        self._vp_hud_txt_id = self.viewport_canvas.create_text(
            46, 24, text="", fill=TEXT_LIGHT, anchor=tk.SW, font=(MONO_FONT, 9, "bold")
        )

        # Contextual glossy molten-orange CTA pill
        self.vp_action_btn = PillButton(
            self.viewport_host,
            text="啟用電腦 C300 鏡頭",
            height=42,
            width=204,
            parent_bg="#232938",
            fill=ORANGE,
            hover_fill=ORANGE_HOVER,
            active_fill=ORANGE,
            text_color=TEXT_WHITE,
            active_text_color=TEXT_WHITE,
            font_size=10,
            bold=True,
            command=self._on_vp_action_click,
        )

    def _select_view_tab(self, key: str) -> None:
        self._current_view = key
        for k, btn in self._view_tab_buttons.items():
            btn.set_active(k == key)
        if self._sidebar_open:
            self.root.after(20, lambda: self._refresh_sidebar_glass(force=True))

    def _on_vp_action_click(self) -> None:
        if self._current_view == "pc" and not self.cfg.enable_pc_camera:
            self.c300_enable_var.set(True)
            self._on_c300_toggle()
        elif self._current_view == "third_person":
            self._third_person_prefer_3d = not self._third_person_prefer_3d
        elif self._current_view in ("phone_main", "phone_uw"):
            self._switch_page("dashboard")

    # -------------------- Page 2: 儀錶板 (Elevated Glass Telemetry Dashboard) --------------------

    def _build_page_dashboard(self) -> None:
        hdr = tk.Frame(self.page_dashboard, bg=BG_DARK)
        hdr.pack(fill=tk.X, pady=(4, 12))
        tk.Label(
            hdr, text="儀錶板  ·  即時追蹤與多機狀態", bg=BG_DARK, fg=ORANGE,
            font=(UI_FONT, 16, "bold"),
        ).pack(side=tk.LEFT)
        self.lbl_dash_ver = tk.Label(
            hdr, text=f"{DISPLAY_VERSION}  |  0 Hz", bg=BG_DARK, fg=TEXT_MUTED, font=(MONO_FONT, 10, "bold")
        )
        self.lbl_dash_ver.pack(side=tk.RIGHT)

        # Row 1: 4 Elevated Dark-Glass KPI Cards with glowing status indicator dots
        kpi_row = tk.Frame(self.page_dashboard, bg=BG_DARK)
        kpi_row.pack(fill=tk.X, pady=(0, 10))
        for c in range(4):
            kpi_row.grid_columnconfigure(c, weight=1, uniform="kpi")

        self.kpi_steamvr_val, self.kpi_steamvr_sub = self._make_kpi_card(kpi_row, 0, "steamvr", "SteamVR 驅動")
        self.kpi_hmd_val, self.kpi_hmd_sub = self._make_kpi_card(kpi_row, 1, "hmd", "頭顯 HMD (S20 FE)")
        self.kpi_desk_val, self.kpi_desk_sub = self._make_kpi_card(kpi_row, 2, "desk", "桌面基地台 (A54)")
        self.kpi_fbt_val, self.kpi_fbt_sub = self._make_kpi_card(kpi_row, 3, "fbt", "全身 FBT / C300")

        # Row 2: Live Hand Pinch Telemetry + Dual Animated Proximity Meter Bars
        pinch_panel = RoundedPanelFrame(self.page_dashboard, fill=SURFACE_CARD, parent_bg=BG_DARK, radius=20, pad_x=16, pad_y=12, height=96)
        pinch_panel.pack(fill=tk.X, pady=(0, 10))

        self.lbl_left_pinch = tk.Label(
            pinch_panel.inner, text="左手：未偵測", bg=SURFACE_CARD, fg=ORANGE, font=(MONO_FONT, 10, "bold"), anchor=tk.W
        )
        self.lbl_left_pinch.pack(fill=tk.X)
        self.bar_left_pinch = PinchMeterBar(pinch_panel.inner, accent=ORANGE, parent_bg=SURFACE_CARD, height=7)
        self.bar_left_pinch.pack(fill=tk.X, pady=(3, 8))

        self.lbl_right_pinch = tk.Label(
            pinch_panel.inner, text="右手：未偵測", bg=SURFACE_CARD, fg=SKY, font=(MONO_FONT, 10, "bold"), anchor=tk.W
        )
        self.lbl_right_pinch.pack(fill=tk.X)
        self.bar_right_pinch = PinchMeterBar(pinch_panel.inner, accent=SKY, parent_bg=SURFACE_CARD, height=7)
        self.bar_right_pinch.pack(fill=tk.X, pady=(3, 0))

        # Row 3: 6 Glossy Liquid Glass Action Pills
        act_row = tk.Frame(self.page_dashboard, bg=BG_DARK)
        act_row.pack(fill=tk.X, pady=(0, 10))
        for c in range(6):
            act_row.grid_columnconfigure(c, weight=1, uniform="act")

        def add_act(col: int, txt: str, primary: bool, cmd) -> PillButton:
            b = PillButton(
                act_row, text=txt, height=44, width=160, parent_bg=BG_DARK,
                fill=ORANGE if primary else SURFACE_CARD,
                hover_fill=ORANGE_HOVER if primary else PILL_GRAY,
                active_fill=ORANGE,
                text_color=TEXT_WHITE if primary else ORANGE,
                active_text_color=TEXT_WHITE,
                border_color=None if primary else CARD_BORDER,
                font_size=10, bold=True, command=cmd,
            )
            b.grid(row=0, column=col, sticky="ew", padx=(0 if col == 0 else 5, 0 if col == 5 else 5))
            return b

        add_act(0, "安裝／修復驅動", True, self._cmd_install_driver)
        self.btn_calib_dash = add_act(1, "10秒自動校正", True, self._cmd_start_calibration)
        self.btn_sim_dash = add_act(2, "開啟模擬器", False, self._cmd_toggle_sim)
        add_act(3, "歸零頭部原點", False, self._cmd_recenter_head)
        add_act(4, "放行防火牆", False, self._cmd_open_firewall)
        add_act(5, "測試手機震動", False, self._cmd_test_phone_feedback)

        # Row 4: Two-column Details (Multi-Node Network + SteamVR Diagnostics)
        bot = tk.Frame(self.page_dashboard, bg=BG_DARK)
        bot.pack(fill=tk.BOTH, expand=True)
        bot.grid_columnconfigure(0, weight=1, uniform="bot")
        bot.grid_columnconfigure(1, weight=1, uniform="bot")
        bot.grid_rowconfigure(0, weight=1)

        left_card = RoundedPanelFrame(bot, fill=SURFACE_CARD, parent_bg=BG_DARK, radius=22, pad_x=16, pad_y=14)
        left_card.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        lin = left_card.inner
        tk.Label(lin, text="已連線手機節點與熱點網路（免防火牆反向直連 :8770）", bg=SURFACE_CARD, fg=ORANGE, font=(UI_FONT, 10, "bold")).pack(anchor=tk.W)
        self.lbl_net_info = tk.Label(
            lin, text="偵測網路中...", bg=SURFACE_INSET, fg=TEXT_LIGHT, padx=10, pady=6,
            font=(MONO_FONT, 9), justify=tk.LEFT, anchor=tk.W,
        )
        self.lbl_net_info.pack(fill=tk.X, pady=(6, 8))
        self.nodes_box = tk.Text(
            lin, height=8, bg=SURFACE_INSET, fg=TEXT_LIGHT, relief=tk.FLAT, padx=10, pady=8,
            highlightthickness=1, highlightbackground=CARD_BORDER, highlightcolor=ORANGE,
            font=(MONO_FONT, 9), wrap=tk.WORD, state=tk.DISABLED,
        )
        self.nodes_box.pack(fill=tk.BOTH, expand=True)
        self.lbl_dash_calib = tk.Label(
            lin, text=self._calib_status_text, bg=SURFACE_CARD, fg=TEXT_MUTED,
            font=(UI_FONT, 8), justify=tk.LEFT, anchor=tk.W, wraplength=480,
        )
        self.lbl_dash_calib.pack(fill=tk.X, pady=(8, 0))

        right_card = RoundedPanelFrame(bot, fill=SURFACE_CARD, parent_bg=BG_DARK, radius=22, pad_x=16, pad_y=14)
        right_card.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        rin = right_card.inner
        tk.Label(rin, text="SteamVR 90Hz 雙向連線診斷", bg=SURFACE_CARD, fg=ORANGE, font=(UI_FONT, 10, "bold")).pack(anchor=tk.W)
        self.diag_box = tk.Text(
            rin, height=10, bg=SURFACE_INSET, fg=TEXT_LIGHT, relief=tk.FLAT, padx=10, pady=8,
            highlightthickness=1, highlightbackground=CARD_BORDER, highlightcolor=ORANGE,
            font=(MONO_FONT, 9), wrap=tk.WORD, state=tk.DISABLED,
        )
        self.diag_box.pack(fill=tk.BOTH, expand=True, pady=(6, 8))

        d_btns = tk.Frame(rin, bg=SURFACE_CARD)
        d_btns.pack(fill=tk.X)
        for c in range(3):
            d_btns.grid_columnconfigure(c, weight=1, uniform="db")
        for col, (txt, cmd) in enumerate((("重新檢查", self._cmd_refresh_diag), ("開啟驅動日誌", self._cmd_open_log), ("移除驅動", self._cmd_uninstall_driver))):
            PillButton(
                d_btns, text=txt, height=36, width=110, parent_bg=SURFACE_CARD,
                fill=BLACK_PILL, hover_fill=BLACK_PILL_HOVER, active_fill=ORANGE,
                text_color=RED if col == 2 else ORANGE, active_text_color=TEXT_WHITE,
                border_color=CARD_BORDER, font_size=9, bold=True, command=cmd,
            ).grid(row=0, column=col, sticky="ew", padx=(0 if col == 0 else 4, 0 if col == 2 else 4))

    def _make_kpi_card(self, parent: tk.Widget, col: int, key: str, title: str) -> Tuple[tk.Label, tk.Label]:
        card = RoundedPanelFrame(parent, fill=SURFACE_CARD, parent_bg=BG_DARK, radius=20, pad_x=14, pad_y=12, height=92)
        card.grid(row=0, column=col, sticky="ew", padx=(0 if col == 0 else 5, 0 if col == 3 else 5))
        top_r = tk.Frame(card.inner, bg=SURFACE_CARD)
        top_r.pack(fill=tk.X)
        dot = tk.Canvas(top_r, width=10, height=10, bg=SURFACE_CARD, highlightthickness=0, bd=0)
        dot.pack(side=tk.LEFT, padx=(0, 6))
        dot.create_oval(1, 1, 9, 9, fill=TEXT_DIM, outline="", tags="dot")
        self._kpi_dots[key] = dot
        tk.Label(top_r, text=title, bg=SURFACE_CARD, fg=TEXT_MUTED, font=(UI_FONT, 9, "bold"), anchor=tk.W).pack(side=tk.LEFT)
        val = tk.Label(card.inner, text="檢查中...", bg=SURFACE_CARD, fg=TEXT_WHITE, font=(UI_FONT, 13, "bold"), anchor=tk.W)
        val.pack(fill=tk.X, pady=(4, 0))
        sub = tk.Label(card.inner, text="-", bg=SURFACE_CARD, fg=ORANGE_MUTED, font=(MONO_FONT, 8), anchor=tk.W)
        sub.pack(fill=tk.X, pady=(2, 0))
        return val, sub

    def _set_kpi_dot(self, key: str, color: str) -> None:
        dot = self._kpi_dots.get(key)
        if dot is not None:
            dot.itemconfigure("dot", fill=color)

    # -------------------- Page 3: 設定 (100% Custom Glass Controls — Zero Retro Tk!) --------------------

    def _build_page_settings(self) -> None:
        hdr = tk.Frame(self.page_settings, bg=BG_DARK)
        hdr.pack(fill=tk.X, pady=(4, 10))
        tk.Label(hdr, text="設定  ·  多機鏡頭、AG32C 校正與手勢參數", bg=BG_DARK, fg=ORANGE, font=(UI_FONT, 16, "bold")).pack(side=tk.LEFT)
        PillButton(
            hdr, text="恢復預設參數", height=36, width=134, parent_bg=BG_DARK,
            fill=SURFACE_CARD, hover_fill=PILL_GRAY, text_color=ORANGE, border_color=CARD_BORDER,
            font_size=9, bold=True, command=self._cmd_reset_defaults,
        ).pack(side=tk.RIGHT)

        sc_wrap = tk.Frame(self.page_settings, bg=BG_DARK)
        sc_wrap.pack(fill=tk.BOTH, expand=True)
        canvas = tk.Canvas(sc_wrap, bg=BG_DARK, highlightthickness=0, bd=0)
        sb = tk.Scrollbar(
            sc_wrap, orient=tk.VERTICAL, command=canvas.yview,
            bg="#2B3140", troughcolor=BG_DARK, activebackground=ORANGE,
            bd=0, highlightthickness=0, width=9, relief=tk.FLAT,
        )
        canvas.configure(yscrollcommand=sb.set)
        sb.pack(side=tk.RIGHT, fill=tk.Y, padx=(4, 0))
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        body = tk.Frame(canvas, bg=BG_DARK)
        win_id = canvas.create_window((0, 0), window=body, anchor=tk.NW)
        body.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(win_id, width=e.width))

        def _on_wheel(ev):
            if self._current_page == "settings":
                canvas.yview_scroll(int(-1 * (ev.delta / 120)) if ev.delta else (1 if ev.num == 5 else -1), "units")
        canvas.bind_all("<MouseWheel>", _on_wheel)

        body.grid_columnconfigure(0, weight=1, uniform="setcol")
        body.grid_columnconfigure(1, weight=1, uniform="setcol")

        def make_card(row: int, col: int, title: str, height: int) -> tk.Frame:
            p = RoundedPanelFrame(body, fill=SURFACE_CARD, parent_bg=BG_DARK, radius=22, pad_x=16, pad_y=12, height=height)
            p.grid(row=row, column=col, sticky="nsew", padx=(0 if col == 0 else 6, 6 if col == 0 else 0), pady=(0, 10))
            tk.Label(p.inner, text=title, bg=SURFACE_CARD, fg=ORANGE, font=(UI_FONT, 11, "bold")).pack(anchor=tk.W, pady=(0, 8))
            return p.inner

        # Card (0,0): Multi-Node Compute & Manual Phone IP
        c1 = make_card(0, 0, "1. 多機算力切換與手動直連", 228)
        tk.Label(c1, text="頭顯 HMD (S20 FE) 運算模式", bg=SURFACE_CARD, fg=TEXT_MUTED, font=(UI_FONT, 8, "bold")).pack(anchor=tk.W, pady=(0, 2))
        self.hmd_compute_var = tk.StringVar(value=self.cfg.hmd_compute_mode)
        SegmentedGlassControl(
            c1, [("phone_edge", "手機算（推薦 60fps 省頻寬）"), ("pc_offload", "電腦算（傳影像）")],
            self.hmd_compute_var, command=self._on_hmd_compute_change, height=30,
        ).pack(fill=tk.X, pady=(0, 7))

        tk.Label(c1, text="桌面基地台 Desk (A54) 運算模式", bg=SURFACE_CARD, fg=TEXT_MUTED, font=(UI_FONT, 8, "bold")).pack(anchor=tk.W, pady=(0, 2))
        self.desk_compute_var = tk.StringVar(value=self.cfg.desk_compute_mode)
        SegmentedGlassControl(
            c1, [("pc_offload", "電腦算（推薦低溫）"), ("phone_edge", "手機算（省頻寬）")],
            self.desk_compute_var, command=self._on_desk_compute_change, height=30,
        ).pack(fill=tk.X, pady=(0, 8))

        tk.Label(c1, text="手動指定手機 IP（選填，電腦主動反向連往 :8770 免防火牆）", bg=SURFACE_CARD, fg=TEXT_MUTED, font=(UI_FONT, 8)).pack(anchor=tk.W)
        m_row = tk.Frame(c1, bg=SURFACE_CARD)
        m_row.pack(fill=tk.X, pady=(3, 0))
        self.manual_ip_var = tk.StringVar(value=self.cfg.manual_phone_ips)
        tk.Entry(
            m_row, textvariable=self.manual_ip_var, bg=SURFACE_INSET, fg=TEXT_WHITE,
            insertbackground=ORANGE, relief=tk.FLAT, font=(MONO_FONT, 10),
            highlightthickness=1, highlightbackground=CARD_BORDER, highlightcolor=ORANGE,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8), ipady=4)
        PillButton(
            m_row, text="主動直連", height=32, width=96, parent_bg=SURFACE_CARD,
            fill=ORANGE, hover_fill=ORANGE_HOVER, text_color=TEXT_WHITE, font_size=9, bold=True,
            command=self._cmd_connect_manual_ip,
        ).pack(side=tk.RIGHT)

        # Card (0,1): Anker C300, Flips & AG32C Boardless Calibration
        c2 = make_card(0, 1, "2. 鏡頭設定與 AG32C 高低雙目空間校正", 228)
        c300_row = tk.Frame(c2, bg=SURFACE_CARD)
        c300_row.pack(fill=tk.X, pady=(0, 6))
        self.c300_enable_var = tk.BooleanVar(value=self.cfg.enable_pc_camera)
        GlassToggleSwitch(c300_row, "啟用 Anker C300", self.c300_enable_var, self._on_c300_toggle, compact=True).pack(side=tk.LEFT)
        tk.Label(c300_row, text="編號", bg=SURFACE_CARD, fg=TEXT_MUTED, font=(UI_FONT, 8)).pack(side=tk.LEFT, padx=(10, 4))
        self.c300_idx_var = tk.IntVar(value=self.cfg.pc_camera_index)
        GlassStepper(c300_row, 0, 6, 1, self.c300_idx_var, fmt="{:.0f}", command=self._on_c300_toggle, width=74, height=24).pack(side=tk.LEFT)
        self.lbl_c300_status = tk.Label(c300_row, text="未開啟", bg=SURFACE_CARD, fg=TEXT_MUTED, font=(UI_FONT, 8))
        self.lbl_c300_status.pack(side=tk.RIGHT)

        fl_row = tk.Frame(c2, bg=SURFACE_CARD)
        fl_row.pack(fill=tk.X, pady=(0, 7))
        self.flip_phone_h_var = tk.BooleanVar(value=self.cfg.flip_phone_h)
        self.flip_desk_h_var = tk.BooleanVar(value=self.cfg.flip_desk_h)
        self.flip_c300_h_var = tk.BooleanVar(value=self.cfg.flip_c300_h)
        self.swap_hands_var = tk.BooleanVar(value=self.cfg.swap_hands)
        for txt, var in (("頭顯反轉", self.flip_phone_h_var), ("A54反轉", self.flip_desk_h_var), ("C300反轉", self.flip_c300_h_var), ("換左右手", self.swap_hands_var)):
            GlassToggleSwitch(
                fl_row, txt, var, self._apply_ui_cfg,
                fg=ORANGE_MUTED if "反轉" in txt else TEXT_LIGHT, compact=True,
            ).pack(side=tk.LEFT, padx=(0, 8))

        # Pack fixed-width height stepper on the right FIRST so segmented control never crowds it!
        cal_row = tk.Frame(c2, bg=SURFACE_CARD)
        cal_row.pack(fill=tk.X, pady=(0, 7))
        self.height_var = tk.DoubleVar(value=float(self.cfg.player_height_meters))
        GlassStepper(cal_row, 1.40, 2.10, 0.02, self.height_var, fmt="{:.2f}", command=self._apply_ui_cfg, width=88, height=26).pack(side=tk.RIGHT)
        tk.Label(cal_row, text="身高(m)", bg=SURFACE_CARD, fg=TEXT_MUTED, font=(UI_FONT, 8)).pack(side=tk.RIGHT, padx=(10, 5))
        tk.Label(cal_row, text="A54 擺於 AG32C", bg=SURFACE_CARD, fg=TEXT_MUTED, font=(UI_FONT, 8)).pack(side=tk.LEFT, padx=(0, 6))
        self.desk_side_var = tk.StringVar(value=self.cfg.desk_phone_side)
        SegmentedGlassControl(
            cal_row, [("left", "左側"), ("right", "右側")],
            self.desk_side_var, command=self._apply_ui_cfg, height=26, font_size=8,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)

        cal_btns = tk.Frame(c2, bg=SURFACE_CARD)
        cal_btns.pack(fill=tk.X, pady=(2, 4))
        PillButton(
            cal_btns, text="10 秒自動空間校正（手機語音＋震動）", height=35, width=260, parent_bg=SURFACE_CARD,
            fill=ORANGE, hover_fill=ORANGE_HOVER, text_color=TEXT_WHITE, font_size=9, bold=True,
            command=self._cmd_start_calibration,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        PillButton(
            cal_btns, text="清除校正", height=35, width=88, parent_bg=SURFACE_CARD,
            fill=BLACK_PILL, hover_fill=BLACK_PILL_HOVER, text_color=ORANGE, border_color=CARD_BORDER,
            font_size=9, bold=True, command=self._cmd_clear_calibration,
        ).pack(side=tk.RIGHT)
        self.lbl_calib_info = tk.Label(c2, text=self._calib_status_text, bg=SURFACE_CARD, fg=TEXT_MUTED, font=(MONO_FONT, 8), anchor=tk.W, justify=tk.LEFT)
        self.lbl_calib_info.pack(fill=tk.X)

        # Card (1,0): FBT & Trinus FreePIE IO
        c3 = make_card(1, 0, "3. 全身追蹤 FBT 與 Trinus FreePIE IO", 422)
        tk.Label(c3, text="虛擬 Vive Tracker 點數", bg=SURFACE_CARD, fg=TEXT_MUTED, font=(UI_FONT, 8, "bold")).pack(anchor=tk.W, pady=(0, 3))
        self.fbt_var = tk.StringVar(value=self.cfg.fbt_mode)
        SegmentedGlassControl(
            c3, [("off", "關閉"), ("3_point", "3點 (腰+腳)"), ("5_point", "5點 (+肘)"), ("7_point", "7點 (+膝)")],
            self.fbt_var, command=self._apply_ui_cfg, height=30,
        ).pack(fill=tk.X, pady=(0, 10))

        self.trinus_6dof_var = tk.BooleanVar(value=self.cfg.enable_trinus_head_6dof)
        GlassToggleSwitch(
            c3, "輸出頭部 6DoF 至 Trinus FreePIE IO（60Hz 保活不掉定位）",
            self.trinus_6dof_var, self._apply_ui_cfg,
        ).pack(anchor=tk.W, pady=(0, 9))

        fp1 = tk.Frame(c3, bg=SURFACE_CARD)
        fp1.pack(fill=tk.X, pady=(0, 7))
        tk.Label(fp1, text="槽位", bg=SURFACE_CARD, fg=TEXT_MUTED, font=(UI_FONT, 8)).pack(side=tk.LEFT, padx=(0, 6))
        self.freepie_slot_var = tk.StringVar(value=self.cfg.trinus_freepie_slot)
        SegmentedGlassControl(
            fp1, [("both", "0+1同時"), ("slot0", "Slot 0"), ("slot1", "Slot 1")],
            self.freepie_slot_var, command=self._apply_ui_cfg, height=26,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)

        fp2 = tk.Frame(c3, bg=SURFACE_CARD)
        fp2.pack(fill=tk.X, pady=(0, 9))
        self.freepie_invz_var = tk.BooleanVar(value=self.cfg.trinus_invert_z)
        GlassToggleSwitch(fp2, "反轉 Z", self.freepie_invz_var, self._apply_ui_cfg, compact=True).pack(side=tk.RIGHT, padx=(10, 0))
        tk.Label(fp2, text="倍率", bg=SURFACE_CARD, fg=TEXT_MUTED, font=(UI_FONT, 8)).pack(side=tk.LEFT, padx=(0, 6))
        self.freepie_scale_var = tk.DoubleVar(value=float(self.cfg.trinus_pos_scale))
        SegmentedGlassControl(
            fp2, [(1.0, "1x (公尺)"), (10.0, "10x"), (100.0, "100x (公分)")],
            self.freepie_scale_var, command=self._apply_ui_cfg, height=26,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.lbl_freepie_xyz = tk.Label(c3, text="FPGeneric: X+0.00 Y+0.00 Z+0.00", bg=SURFACE_INSET, fg=ORANGE, padx=10, pady=6, font=(MONO_FONT, 9, "bold"), anchor=tk.W)
        self.lbl_freepie_xyz.pack(fill=tk.X, pady=(0, 12))

        tk.Label(c3, text="手部追蹤來源與視野外接管", bg=SURFACE_CARD, fg=TEXT_MUTED, font=(UI_FONT, 8, "bold")).pack(anchor=tk.W, pady=(0, 3))
        self.hand_src_var = tk.StringVar(value=self.cfg.hand_source)
        SegmentedGlassControl(
            c3, [("auto", "自動混合"), ("hmd_phone", "強制頭顯"), ("external_cameras", "強制外部")],
            self.hand_src_var, command=self._apply_ui_cfg, height=28,
        ).pack(fill=tk.X, pady=(0, 9))

        self.handoff_var = tk.BooleanVar(value=self.cfg.enable_out_of_fov_handoff)
        GlassToggleSwitch(
            c3, "手離開頭顯視野時，由 C300＋A54 雙目手臂平滑接管",
            self.handoff_var, self._apply_ui_cfg, fg=ORANGE_MUTED, compact=True,
        ).pack(anchor=tk.W, pady=(0, 6))
        self.gest_recenter_var = tk.BooleanVar(value=self.cfg.enable_gesture_recenter)
        GlassToggleSwitch(
            c3, "雙手【無名指＋小指捏合 2.5 秒】自動盲歸零（頭顯震動）",
            self.gest_recenter_var, self._apply_ui_cfg, compact=True,
        ).pack(anchor=tk.W)

        # Card (1,1): Gesture Pinch Buttons & Precision Orange-Fill Glass Sliders
        c4 = make_card(1, 1, "4. 手勢按鍵（中指防誤觸）與 1€ 防抖濾波", 422)
        self.click_finger_var = tk.StringVar(value=self.cfg.click_pinch_finger)
        SegmentedGlassControl(
            c4, [("middle", "中指＋拇指（推薦防誤觸）"), ("index", "食指＋拇指 (VP)")],
            self.click_finger_var, command=self._apply_ui_cfg, height=28,
        ).pack(fill=tk.X, pady=(0, 7))

        cb_row = tk.Frame(c4, bg=SURFACE_CARD)
        cb_row.pack(fill=tk.X, pady=(0, 5))
        self.pinch_btns_var = tk.BooleanVar(value=self.cfg.pinch_buttons_in_skeletal)
        self.legacy_var = tk.BooleanVar(value=self.cfg.legacy_controller_emulation)
        self.show_ctrl_var = tk.BooleanVar(value=self.cfg.show_controller_model)
        GlassToggleSwitch(cb_row, "骨架捏合按鍵", self.pinch_btns_var, self._apply_ui_cfg, compact=True).pack(side=tk.LEFT, padx=(0, 8))
        GlassToggleSwitch(cb_row, "舊遊戲Grip", self.legacy_var, self._apply_ui_cfg, compact=True).pack(side=tk.LEFT, padx=(0, 8))
        GlassToggleSwitch(cb_row, "手把外殼", self.show_ctrl_var, self._apply_ui_cfg, fg=TEXT_MUTED, compact=True).pack(side=tk.LEFT)

        self.sliders: Dict[str, tk.DoubleVar] = {}
        slider_specs = [
            ("pinch_activate_mm", "捏合觸發距離 (mm)", 12.0, 40.0, 1.0),
            ("click_exclusive_margin_mm", "防誤觸：主指差值 (mm)", 0.0, 25.0, 1.0),
            ("click_hold_ms", "防誤觸：去抖時間 (ms)", 0.0, 200.0, 5.0),
            ("filter_min_cutoff", "1€ 防抖穩定度 (Hz)", 0.3, 4.0, 0.05),
            ("filter_beta", "1€ 動態跟手度 (Beta)", 0.0, 0.15, 0.005),
            ("prediction_ms", "延遲預測補償 (ms)", 0.0, 25.0, 1.0),
            ("wrist_pitch_offset_deg", "手腕俯仰微調 (°)", -35.0, 35.0, 1.0),
        ]
        for attr, label, mn, mx, res in slider_specs:
            var = tk.DoubleVar(value=float(getattr(self.cfg, attr)))
            self.sliders[attr] = var
            row = tk.Frame(c4, bg=SURFACE_CARD)
            row.pack(fill=tk.X, pady=(1, 0))
            tk.Label(row, text=label, bg=SURFACE_CARD, fg=TEXT_LIGHT, font=(UI_FONT, 8)).pack(side=tk.LEFT)
            val_lbl = tk.Label(row, text=f"{var.get():.2f}", bg=SURFACE_CARD, fg=ORANGE, font=(MONO_FONT, 8, "bold"))
            val_lbl.pack(side=tk.RIGHT)
            var.trace_add("write", lambda *_a, v=var, l=val_lbl: l.config(text=f"{float(v.get()):.2f}"))
            GlassSlider(
                c4, from_=mn, to=mx, resolution=res, variable=var,
                on_change=lambda _v: self._apply_ui_cfg(), height=17,
            ).pack(fill=tk.X, pady=(0, 1))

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
            flash_color="#FF8636",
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
                tone="tick", tts="十秒後開始空間校正，請站到中間面向螢幕",
                vibrate_ms=110, flash_color="#06B6D4", target="all",
            )
            for rem in range(10, 0, -1):
                if self._stop.is_set():
                    return
                self._calib_status_text = f"準備校正倒數：{rem} 秒（面向 AG32C 站直，雙手自然垂放）"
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
            new_c300_p = new_c300_l = new_desk_p = new_desk_l = None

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
                    msgs.append(f"A54: {desc_d}")
                else:
                    msgs.append(f"A54 失敗: {desc_d}")

            if any_ok:
                with self.cfg_lock:
                    if new_c300_p and new_c300_l:
                        self.cfg.c300_pos, self.cfg.c300_look_at = new_c300_p, new_c300_l
                    if new_desk_p and new_desk_l:
                        self.cfg.desk_pos, self.cfg.desk_look_at = new_desk_p, new_desk_l
                    self.cfg.calibrated = True
                    save_config(self.cfg)
                self.fusion.reset()
                self._cmd_recenter_head(silent=True)
                self._calib_status_text = "校正完成！ " + " | ".join(msgs)
                self.phone_hub.push_feedback(
                    tone="done", tts="空間校正完成，頭部中心已歸零",
                    vibrate_pattern=[0, 110, 80, 180], flash_color="#10B981", target="all",
                )
            else:
                self._calib_status_text = "校正未取得足夠全身畫面（請確認 C300 或 A54 已啟用且拍到人）"
                self.phone_hub.push_feedback(
                    tone="warn", tts="未拍到全身畫面，請調整鏡頭角度後再試",
                    vibrate_pattern=[0, 220, 100, 220], flash_color="#EF4444", target="all",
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
            self.btn_sim_dash.set_text("模擬器：運行中")
            self.btn_sim_dash.set_active(True)
        else:
            self.btn_sim_dash.set_text("開啟模擬器")
            self.btn_sim_dash.set_active(False)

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

    # -------------------- 60Hz Tracking, SteamVR IPC & FreePIE Keepalive Loop --------------------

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

            hmd_online = self.phone_hub.has_connected_mount("headset")
            self.vision_hub.c300_run_hands = (cfg.hand_source == "external_cameras") or (cfg.hand_source == "auto" and not hmd_online)

            obs_map: Dict[str, CameraObservation] = {}
            stereo_fbt = False
            recenter_prog = 0.0
            body33_out: Optional[List[Tuple[float, float, float]]] = None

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

                if self._calib_capturing:
                    with self._calib_lock:
                        if self._calib_capturing:
                            if "c300_wide" in obs_map and obs_map["c300_wide"].pose_2d:
                                self._calib_c300_samples.append(obs_map["c300_wide"])
                            if "desk_phone" in obs_map and obs_map["desk_phone"].pose_2d:
                                self._calib_desk_samples.append(obs_map["desk_phone"])

                fused = self.fusion.fuse(
                    obs_map, cfg, now_ms,
                    c300_ring=c300_ring, desk_ring=desk_ring,
                    hmd_quat=drv_st.hmd_quat, hmd_pose_valid=drv_st.hmd_pose_valid,
                )
                body_tracked = bool(fused["body_tracked"])
                stereo_fbt = bool(fused["stereo_fbt"])
                body33_out = fused["body33"]
                left_h = self.left_solver.solve(
                    fused["left_hand_21"], fused["left_cams"], cfg, now_ms,
                    suppress_buttons=bool(fused["left_is_proxy"]), source_tag=str(fused["left_source"]),
                )
                right_h = self.right_solver.solve(
                    fused["right_hand_21"], fused["right_cams"], cfg, now_ms,
                    suppress_buttons=bool(fused["right_is_proxy"]), source_tag=str(fused["right_source"]),
                )
                trackers, head_6dof = self.fbt_solver.solve(fused["body33"], body_tracked, cfg, now_ms)
                hands_head_rel = bool(fused["hands_head_relative"])

                if cfg.enable_gesture_recenter and not self._calib_active:
                    triggered, recenter_prog = self.recenter_detector.update(left_h, right_h, now_ms)
                    if triggered:
                        self._cmd_recenter_head(silent=False)

            seq += 1
            raw = pack_shared_vr_packet(seq, left_h, right_h, trackers, head_6dof, hands_head_rel, cfg)
            self.bridge.write_packet(raw)

            # Continuous 60Hz FreePIE IO heartbeat + ±2.5m safe range clamp
            if cfg.enable_trinus_head_6dof:
                if body_tracked:
                    with self._state_lock:
                        if self._head_origin is None:
                            self._head_origin = head_6dof
                        ox, oy, oz = self._head_origin
                    scale = cfg.trinus_pos_scale
                    dx = max(-2.5, min(2.5, head_6dof[0] - ox)) * scale
                    dy = max(-1.6, min(1.6, head_6dof[1] - oy)) * scale
                    dz = max(-2.5, min(2.5, head_6dof[2] - oz)) * (-scale if cfg.trinus_invert_z else scale)
                    with self._state_lock:
                        self._latest_freepie_xyz = (dx, dy, dz)
                else:
                    with self._state_lock:
                        dx, dy, dz = self._latest_freepie_xyz
                self.bridge.write_freepie_head_pos(dx, dy, dz, cfg.trinus_freepie_slot)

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
                self._latest_body33 = body33_out
                self._latest_obs = obs_map
                self._latest_stereo_fbt = stereo_fbt
                self._latest_body_tracked = body_tracked
                self._latest_recenter_prog = recenter_prog
                self._latest_driver_status = drv_st

            elapsed = time.monotonic() - loop_t0
            time.sleep(max(0.002, (1.0 / 60.0) - elapsed))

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
            f"{mark(d.multi_driver_enabled)} 多驅動共存：{'已開啟' if d.multi_driver_enabled else '未開啟'} | 防待機暫停：安裝自動設定",
            f"{mark(not d.blocked_by_safe_mode)} 安全模式：{'正常' if not d.blocked_by_safe_mode else '被安全模式封鎖！請按修復'}",
            f"{mark(d.vrserver_running)} SteamVR 進程：{'運行中' if d.vrserver_running else '未啟動'}",
            f"{mark(st.connected)} 驅動心跳：{'已連線 ' + st.driver_version_str + f' ({st.packets_applied} 幀)' if st.connected else '尚未連線（安裝後重開 SteamVR）'}",
            f"{mark(st.hmd_pose_valid)} HMD 姿態：{'正常（支援視野外手臂接管）' if st.hmd_pose_valid else '待命（使用預設頭高）'}",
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
            body33 = self._latest_body33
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

        self.lbl_dash_ver.config(text=f"{DISPLAY_VERSION}  |  {fps} Hz")
        self.lbl_c300_status.config(text=self.vision_hub.c300_status)
        self.lbl_freepie_xyz.config(text=f"FPGeneric: X{fx:+.2f} Y{fy:+.2f} Z{fz:+.2f}")
        self.lbl_calib_info.config(text=self._calib_status_text, fg=ORANGE if self._calib_active else TEXT_MUTED)
        self.lbl_dash_calib.config(text=f"空間校正：{self._calib_status_text}", fg=ORANGE if self._calib_active else TEXT_MUTED)

        # KPI Cards + glowing dots
        if st.connected:
            self._set_kpi_dot("steamvr", GREEN)
            self.kpi_steamvr_val.config(text="已連線 90Hz", fg=GREEN)
            self.kpi_steamvr_sub.config(text=f"{st.driver_version_str} · 已送 {st.packets_applied} 幀")
        else:
            self._set_kpi_dot("steamvr", AMBER)
            self.kpi_steamvr_val.config(text="等待載入", fg=AMBER)
            self.kpi_steamvr_sub.config(text="請開啟 SteamVR 或按安裝驅動")

        if hmd_node:
            self._set_kpi_dot("hmd", GREEN)
            self.kpi_hmd_val.config(text=f"{hmd_node.fps} FPS · {hmd_node.rtt_ms:.0f}ms", fg=GREEN)
            self.kpi_hmd_sub.config(text=f"{hmd_node.node_id} ({'手機算' if hmd_node.compute_mode == 'phone_edge' else '電腦算'})")
        else:
            self._set_kpi_dot("hmd", TEXT_DIM)
            self.kpi_hmd_val.config(text="等待連線", fg=TEXT_MUTED)
            self.kpi_hmd_sub.config(text="自動掃描 :8770 中")

        if desk_node:
            self._set_kpi_dot("desk", GREEN)
            self.kpi_desk_val.config(text=f"{desk_node.fps} FPS · {desk_node.rtt_ms:.0f}ms", fg=GREEN)
            self.kpi_desk_sub.config(text=f"{desk_node.node_id} ({'電腦算' if desk_node.compute_mode == 'pc_offload' else '手機算'})")
        else:
            self._set_kpi_dot("desk", TEXT_DIM)
            self.kpi_desk_val.config(text="等待連線", fg=TEXT_MUTED)
            self.kpi_desk_sub.config(text="A54 熱點閘道自動偵測")

        if stereo_fbt:
            self._set_kpi_dot("fbt", GREEN)
            self.kpi_fbt_val.config(text="雙目立體 FBT", fg=GREEN)
            self.kpi_fbt_sub.config(text=f"C300 {self.vision_hub.c300_fps}fps + A54 雙視角")
        elif body_tracked:
            self._set_kpi_dot("fbt", SKY)
            self.kpi_fbt_val.config(text="單目全身", fg=SKY)
            self.kpi_fbt_sub.config(text=self.vision_hub.c300_status)
        else:
            self._set_kpi_dot("fbt", TEXT_DIM)
            self.kpi_fbt_val.config(text="未偵測", fg=TEXT_MUTED)
            self.kpi_fbt_sub.config(text=self.vision_hub.c300_status)

        # Network & Node List
        net = self.phone_hub.local_net
        ips_s = ", ".join(net.local_ips) if net.local_ips else "無區網 IP"
        gws_s = ", ".join(net.gateways) if net.gateways else "無"
        fw_s = "已放行" if self._fw_opened else "預設(免開也能反向直連)"
        self.lbl_net_info.config(text=f"本機 IPv4: {ips_s}\n熱點閘道 : {gws_s} | 防火牆: {fw_s}")

        node_lines = []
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
            node_lines.append("尚無已連線手機。\n請在 S20 FE / A54 開啟 App 點「啟動節點追蹤」，電腦會每秒自動掃描並反向直連 :8770。")
        self.nodes_box.config(state=tk.NORMAL)
        self.nodes_box.delete("1.0", tk.END)
        self.nodes_box.insert("1.0", "\n".join(node_lines))
        self.nodes_box.config(state=tk.DISABLED)

        # Pinch HUD + Live Proximity Meter Bars
        use_mid = self.cfg.click_pinch_finger != "index"
        clabel = "中指按鍵" if use_mid else "食指按鍵"
        rec_hint = f"  [盲歸零 {int(rec_prog*100)}%]" if rec_prog > 0.05 else ""
        trig_mm = max(10.0, self.cfg.pinch_activate_mm)

        def fmt_hand(name: str, h: Optional[SolvedHand]) -> Tuple[str, str, float, bool]:
            if not h or not h.tracked:
                return f"{name}：未偵測{rec_hint}", TEXT_MUTED, 0.0, False
            if h.source_tag == "外置接管":
                return f"{name}[外置雙目接管] | 手已離開頭顯視野，C300+A54 平滑維持手臂位置", PURPLE, 0.35, False
            mm = h.pinch.middle_mm if use_mid else h.pinch.index_mm
            prox = max(0.0, min(1.0, (95.0 - mm) / max(10.0, 95.0 - trig_mm)))
            trig = " [按下!]" if h.pinch.click_pressed else ""
            a = " [A]" if h.pinch.button_a else ""
            b = " [B]" if h.pinch.button_b else ""
            jx, jy = h.pinch.joystick_xy
            joy = f" 搖桿({jx:+.1f},{jy:+.1f})" if abs(jx) + abs(jy) > 0.05 else ""
            txt = f"{name}[{h.source_tag}·{h.active_cameras}鏡] | {clabel}: {mm:4.0f}mm{trig}{a}{b}{joy}{rec_hint}"
            col = GREEN if h.pinch.click_pressed else (ORANGE if name == "左手" else SKY)
            return txt, col, prox, bool(h.pinch.click_pressed)

        lt, lc, lr, ltrig = fmt_hand("左手", lh)
        rt, rc, rr, rtrig = fmt_hand("右手", rh)
        self.lbl_left_pinch.config(text=lt, fg=lc)
        self.bar_left_pinch.set_level(lr, triggered=ltrig)
        self.lbl_right_pinch.config(text=rt, fg=rc)
        self.bar_right_pinch.set_level(rr, triggered=rtrig)

        if self._current_page == "views":
            self._render_views_viewport(obs, body33, body_tracked, stereo_fbt, lh, rh, hmd_node, desk_node, st)

        # Keep real-time Liquid Glass drawer backdrop fresh while open!
        if self._sidebar_open and self._sidebar_anim_id is None:
            self._refresh_sidebar_glass(force=False)

        self.root.after(40, self._ui_tick)

    def _render_views_viewport(
        self,
        obs: Dict[str, CameraObservation],
        body33: Optional[List[Tuple[float, float, float]]],
        body_tracked: bool,
        stereo_fbt: bool,
        lh: Optional[SolvedHand],
        rh: Optional[SolvedHand],
        hmd_node: Optional[PhoneNodeSnapshot],
        desk_node: Optional[PhoneNodeSnapshot],
        drv_st: DriverLiveStatus,
    ) -> None:
        w = max(360, self.viewport_canvas.winfo_width())
        h = max(240, self.viewport_canvas.winfo_height())

        view = self._current_view
        rgb: Optional[np.ndarray] = None
        overlay_obs: Optional[CameraObservation] = None
        empty_title = ""
        empty_sub = ""
        hud_line = ""
        hud_dot = TEXT_MUTED
        show_cta = False
        cta_text = ""

        if view == "pc":
            _, c300_rgb = self.vision_hub.get_latest_c300()
            rgb = c300_rgb
            overlay_obs = obs.get("c300_wide")
            if rgb is not None:
                hud_line = f"電腦視角 · {self.vision_hub.c300_status} · {'雙目立體 FBT' if stereo_fbt else ('全身追蹤中' if body_tracked else '等待入鏡')}"
                hud_dot = GREEN
            else:
                empty_title = "電腦視角（Anker PowerConf C300）"
                empty_sub = "攝影機尚未開啟，點擊下方按鈕立即啟用 60fps 全身鏡頭" if not self.cfg.enable_pc_camera else f"狀態：{self.vision_hub.c300_status}"
                show_cta = not self.cfg.enable_pc_camera
                cta_text = "啟用電腦 C300 鏡頭"
                hud_line = f"電腦視角 · {self.vision_hub.c300_status}"
                hud_dot = AMBER if self.cfg.enable_pc_camera else TEXT_MUTED

        elif view == "phone_main":
            rgb, _ = self.phone_hub.get_rgb_by_role("phone_main")
            overlay_obs = obs.get("phone_main")
            if rgb is not None:
                hud_line = f"手機主鏡 · {hmd_node.node_id if hmd_node else 'HMD'} · {hmd_node.fps if hmd_node else 0} FPS"
                hud_dot = GREEN
            elif overlay_obs is not None:
                hud_line = f"手機主鏡（手機端算 2D 骨架）· {overlay_obs.fps} FPS"
                hud_dot = GREEN
            else:
                empty_title = "手機主鏡（1.0x）"
                if hmd_node:
                    empty_sub = f"目前 {hmd_node.node_id} 使用「{hmd_node.lens_desc}」\n若要監看 1.0x 主鏡，可在手機 App 切換「僅 1.0x 主鏡頭」或「雙後鏡同開」"
                else:
                    empty_sub = "等待頭顯手機（S20 FE）自動連線至 :8770..."
                hud_line = "手機主鏡 · 待命"

        elif view == "phone_uw":
            rgb, _ = self.phone_hub.get_rgb_by_role("phone_ultrawide")
            overlay_obs = obs.get("phone_ultrawide")
            if rgb is not None:
                hud_line = f"手機廣角 0.5x · {hmd_node.node_id if hmd_node else 'HMD'} · {hmd_node.fps if hmd_node else 0} FPS（電腦算）"
                hud_dot = GREEN
            elif overlay_obs is not None:
                hud_line = f"手機廣角 0.5x（手機端算 60fps 2D 手骨）· {hmd_node.fps if hmd_node else overlay_obs.fps} FPS · {hmd_node.rtt_ms if hmd_node else 0:.0f}ms"
                hud_dot = GREEN
            else:
                empty_title = "手機廣角（S20 FE 0.5x 123° 超廣角）"
                empty_sub = "請在 S20 FE 開啟 App 並點「啟動：頭顯手追節點」，電腦將自動免防火牆直連"
                show_cta = True
                cta_text = "查看儀錶板連線狀態"
                hud_line = "手機廣角 · 等待 S20 FE 連線"

        elif view == "third_person":
            desk_rgb, _ = self.phone_hub.get_rgb_by_role("desk_phone")
            desk_obs = obs.get("desk_phone")
            if desk_rgb is not None and not self._third_person_prefer_3d:
                rgb = desk_rgb
                overlay_obs = desk_obs
                hud_line = f"固定第三人稱（A54 桌面實景）· {desk_node.fps if desk_node else 30} FPS · {'雙目立體 FBT' if stereo_fbt else '全身追蹤'}"
                hud_dot = GREEN
                show_cta = True
                cta_text = "切換為 3D 骨架舞台"
            else:
                eye_y = max(1.15, float(self.cfg.player_height_meters) - 0.14)

                def _to_stage_hand(h_obj: Optional[SolvedHand]) -> Optional[Tuple[float, float, float]]:
                    if not h_obj or not h_obj.tracked:
                        return None
                    hx, hy, hz = h_obj.base_pos
                    # Egocentric/simulator hands are HMD-relative (hy near -0.25..+0.25); lift to world eye height
                    if self.cfg.simulator_mode or h_obj.source_tag in ("頭顯", "模擬") or hy < 0.45:
                        return (hx, max(0.2, hy + eye_y), hz)
                    return (hx, hy, hz)

                l_pos = _to_stage_hand(lh)
                r_pos = _to_stage_hand(rh)
                stage = render_third_person_3d_stage(
                    w, h, body33, body_tracked, l_pos, r_pos,
                    self.cfg.c300_pos, self.cfg.desk_pos, stereo_fbt,
                )
                clipped = self._mask_cache.apply(stage, radius=30, bg_hex=BG_DARK)
                top_legend = "固定第三人稱 3D 舞台  ·  藍點 C300(AG32C頂端)  ·  綠點 A54(桌面)  ·  橘點 左手  ·  水藍 右手"
                mode_tag = "雙目立體" if stereo_fbt else ("單目全身" if body_tracked else ("模擬手部" if self.cfg.simulator_mode else "待命"))
                self._commit_viewport_image(
                    clipped, w, h,
                    center_title="",
                    center_sub="",
                    hud_text=f"固定第三人稱 (3D 舞台) · {mode_tag} · SteamVR {'已連線' if drv_st.connected else '未載入'}",
                    hud_dot=GREEN if (body_tracked or self.cfg.simulator_mode) else ORANGE,
                    show_cta=(desk_rgb is not None),
                    cta_text="切換為 A54 實景鏡頭",
                    top_text=top_legend,
                )
                return

        if rgb is not None:
            src = Image.fromarray(rgb)
            sw, sh = src.size
            scale = max(w / max(1, sw), h / max(1, sh))
            nw, nh = max(1, int(round(sw * scale))), max(1, int(round(sh * scale)))
            resized = src.resize((nw, nh), Image.Resampling.BILINEAR)
            ox, oy = (nw - w) // 2, (nh - h) // 2
            canvas_img = resized.crop((ox, oy, ox + w, oy + h))
            def map_uv(u: float, v: float) -> Tuple[float, float]:
                return (u * nw - ox, v * nh - oy)
        else:
            canvas_img = render_placeholder_stage(w, h, empty_title, empty_sub)
            def map_uv(u: float, v: float) -> Tuple[float, float]:
                return (u * w, v * h)

        if overlay_obs is not None:
            draw = ImageDraw.Draw(canvas_img)
            if overlay_obs.pose_2d and len(overlay_obs.pose_2d) == 33:
                plms = overlay_obs.pose_2d
                for a, b in POSE_CONNECTIONS:
                    if plms[a].visibility > 0.35 and plms[b].visibility > 0.35:
                        x1, y1 = map_uv(plms[a].u, plms[a].v)
                        x2, y2 = map_uv(plms[b].u, plms[b].v)
                        draw.line((x1, y1, x2, y2), fill=ORANGE, width=3)
                for lm in plms:
                    if lm.visibility > 0.35:
                        x, y = map_uv(lm.u, lm.v)
                        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=TEXT_WHITE)

            for lms, color in ((overlay_obs.left_hand_2d, ORANGE), (overlay_obs.right_hand_2d, SKY)):
                if not lms or len(lms) < 21:
                    continue
                for a, b in HAND_CONNECTIONS:
                    x1, y1 = map_uv(lms[a].u, lms[a].v)
                    x2, y2 = map_uv(lms[b].u, lms[b].v)
                    draw.line((x1, y1, x2, y2), fill=color, width=3)
                for i, lm in enumerate(lms):
                    x, y = map_uv(lm.u, lm.v)
                    r_px = 5 if i in (4, 8, 12) else 3
                    dot_c = TEXT_WHITE if i in (4, 12) else color
                    draw.ellipse((x - r_px, y - r_px, x + r_px, y + r_px), fill=dot_c)

        clipped = self._mask_cache.apply(canvas_img, radius=30, bg_hex=BG_DARK)
        self._commit_viewport_image(clipped, w, h, empty_title, empty_sub, hud_line, hud_dot, show_cta, cta_text)

    def _commit_viewport_image(
        self,
        clipped: Image.Image,
        w: int,
        h: int,
        center_title: str,
        center_sub: str,
        hud_text: str,
        hud_dot: str,
        show_cta: bool,
        cta_text: str,
        top_text: str = "",
    ) -> None:
        # Position HUD text items first so we can measure exact bbox for frosted Liquid Glass pill backgrounds
        self.viewport_canvas.coords(self._vp_top_txt_id, 36, 26)
        self.viewport_canvas.itemconfigure(self._vp_top_txt_id, text=top_text)
        tbbox = self.viewport_canvas.bbox(self._vp_top_txt_id)

        self.viewport_canvas.coords(self._vp_hud_txt_id, 46, h - 26)
        self.viewport_canvas.itemconfigure(self._vp_hud_txt_id, text=hud_text)
        bbox = self.viewport_canvas.bbox(self._vp_hud_txt_id)

        # Stamp true translucent frosted Liquid Glass HUD pills directly onto the viewport frame
        framed = clipped
        if tbbox and top_text:
            framed = stamp_frosted_hud_pill(framed, (tbbox[0] - 14, tbbox[1] - 6, tbbox[2] + 14, tbbox[3] + 6))
        if bbox and hud_text:
            framed = stamp_frosted_hud_pill(framed, (bbox[0] - 24, bbox[1] - 6, bbox[2] + 14, bbox[3] + 6), dot_color=hud_dot)

        # Save clean copy for real-time Liquid Glass sidebar refraction!
        self._last_viewport_img = framed

        self._preview_photo = ImageTk.PhotoImage(framed)
        self.viewport_canvas.itemconfigure(self._vp_img_id, image=self._preview_photo)
        self.viewport_canvas.coords(self._vp_center_title_id, w * 0.5, h * 0.36)
        self.viewport_canvas.itemconfigure(self._vp_center_title_id, text=center_title)
        self.viewport_canvas.coords(self._vp_center_sub_id, w * 0.5, h * 0.36 + 38)
        self.viewport_canvas.itemconfigure(self._vp_center_sub_id, text=center_sub)

        self.viewport_canvas.tag_raise(self._vp_top_txt_id)
        self.viewport_canvas.tag_raise(self._vp_hud_txt_id)
        self.viewport_canvas.tag_raise(self._vp_center_title_id)
        self.viewport_canvas.tag_raise(self._vp_center_sub_id)

        if show_cta and cta_text:
            self.vp_action_btn.set_text(cta_text)
            if self._current_view == "third_person":
                self.vp_action_btn.place(x=w - 224, y=h - 58)
            else:
                self.vp_action_btn.place(x=int(w * 0.5 - 102), y=int(h * 0.36 + 76))
            tk.Misc.lift(self.vp_action_btn)
        else:
            self.vp_action_btn.place_forget()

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
