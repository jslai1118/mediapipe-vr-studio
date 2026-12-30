"""
Custom 4x-supersampled anti-aliased dark charcoal + vibrant orange UI components for MediaPipe VR Studio v2.1.
Matches the user's `電腦視角.pdf` design system:
  - Deep matte charcoal canvas (#1E1E1E)
  - Top capsule pill tabs (#FF8A3D active / #6E6E6E inactive with orange label)
  - Collapsible circular black hamburger menu button (#000000 + orange bars)
  - Expandable rounded gray left sidebar (#757575) with jet-black capsule nav pills + orange vector icons
  - Smooth anti-aliased rounded-corner live video viewport & fixed 3rd-person 3D skeleton stage renderer
"""

import math
import sys
import tkinter as tk
from typing import Callable, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageTk

# -------------------- Exact Design Tokens from 電腦視角.pdf --------------------

BG_DARK = "#1E1E1E"
SURFACE_CARD = "#262626"
SURFACE_INSET = "#161616"
SIDEBAR_GRAY = "#757575"
PILL_GRAY = "#6E6E6E"
PILL_GRAY_HOVER = "#7F7F7F"
ORANGE = "#FF8A3D"
ORANGE_HOVER = "#FF9D5C"
ORANGE_MUTED = "#E5823B"
BLACK_PILL = "#050505"
BLACK_PILL_HOVER = "#1A1A1A"
TEXT_WHITE = "#FFFFFF"
TEXT_LIGHT = "#EAEAEA"
TEXT_MUTED = "#A3A3A3"
GREEN = "#22C55E"
RED = "#EF4444"
SKY = "#38BDF8"
PURPLE = "#A855F7"
AMBER = "#F59E0B"

UI_FONT = "Microsoft JhengHei UI" if sys.platform == "win32" else "DejaVu Sans"
MONO_FONT = "Consolas" if sys.platform == "win32" else "DejaVu Sans Mono"


def _hex_to_rgba(color: str, alpha: int = 255) -> Tuple[int, int, int, int]:
    c = color.lstrip("#")
    return (int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16), alpha)


# -------------------- 4x Supersampled Vector Icons (Exact PDF Style) --------------------

def draw_vector_icon(draw: ImageDraw.ImageDraw, icon_name: str, cx: float, cy: float, size: float, color: Tuple[int, int, int, int]) -> None:
    """Draws crisp anti-aliased icons at 4x scale matching 電腦視角.pdf (menu, dashboard, eye, settings)."""
    r = size * 0.5
    lw = max(2, int(round(size * 0.085)))

    if icon_name == "menu":
        # 3 clean horizontal rounded bars
        bar_w = size * 0.84
        gap = size * 0.30
        bar_h = max(3, size * 0.095)
        for dy in (-gap, 0.0, gap):
            x0 = cx - bar_w * 0.5
            x1 = cx + bar_w * 0.5
            y0 = cy + dy - bar_h * 0.5
            y1 = cy + dy + bar_h * 0.5
            draw.rounded_rectangle((x0, y0, x1, y1), radius=bar_h * 0.5, fill=color)

    elif icon_name == "dashboard":
        # Speedometer / gauge arc + ticks + pointer needle (matching Page 2 `儀錶板`)
        arc_r = r * 0.96
        bbox = (cx - arc_r, cy - arc_r * 0.72, cx + arc_r, cy + arc_r * 1.20)
        # Outer thick gauge arch (180° to 360° -> top half semicircle in PIL: 180..360)
        draw.arc(bbox, start=185, end=355, fill=color, width=max(3, int(round(lw * 1.25))))
        # Tick marks along inside of arch
        for deg in (215, 270, 325):
            rad = math.radians(deg)
            tx0 = cx + math.cos(rad) * (arc_r * 0.62)
            ty0 = (cy + arc_r * 0.24) + math.sin(rad) * (arc_r * 0.62)
            tx1 = cx + math.cos(rad) * (arc_r * 0.86)
            ty1 = (cy + arc_r * 0.24) + math.sin(rad) * (arc_r * 0.86)
            draw.line((tx0, ty0, tx1, ty1), fill=color, width=max(2, int(round(lw * 0.85))))
        # Needle pointing up-right (~315 deg) from bottom center hub
        hub_y = cy + arc_r * 0.30
        n_rad = math.radians(312)
        nx = cx + math.cos(n_rad) * (arc_r * 0.72)
        ny = hub_y + math.sin(n_rad) * (arc_r * 0.72)
        draw.line((cx, hub_y, nx, ny), fill=color, width=max(3, int(round(lw * 1.1))))
        hr = max(3, int(round(size * 0.11)))
        draw.ellipse((cx - hr, hub_y - hr, cx + hr, hub_y + hr), fill=color)

    elif icon_name == "eye":
        # Clean almond eye outline + iris ring (matching Page 2 `視角`)
        ew = r * 1.05
        eh = r * 0.64
        # Smooth upper and lower Bezier-like arcs via sampled parabola curves
        pts_top = []
        pts_bot = []
        steps = 28
        for i in range(steps + 1):
            t = -1.0 + 2.0 * (i / steps)
            x = cx + t * ew
            y_off = (1.0 - t * t) * eh
            pts_top.append((x, cy - y_off))
            pts_bot.append((x, cy + y_off))
        draw.line(pts_top, fill=color, width=lw, joint="curve")
        draw.line(pts_bot, fill=color, width=lw, joint="curve")
        # Iris ring
        ir = r * 0.42
        draw.ellipse((cx - ir, cy - ir, cx + ir, cy + ir), outline=color, width=lw)

    elif icon_name == "settings":
        # Crisp 8-tooth gear with inner ring (matching Page 2 `設定`)
        outer_r = r * 0.96
        inner_r = r * 0.68
        hole_r = r * 0.34
        teeth = 8
        poly = []
        for i in range(teeth):
            a0 = (2.0 * math.pi * i) / teeth
            a1 = a0 + (2.0 * math.pi / teeth) * 0.22
            a2 = a0 + (2.0 * math.pi / teeth) * 0.50
            a3 = a0 + (2.0 * math.pi / teeth) * 0.72
            poly.append((cx + math.cos(a0) * inner_r, cy + math.sin(a0) * inner_r))
            poly.append((cx + math.cos(a1) * outer_r, cy + math.sin(a1) * outer_r))
            poly.append((cx + math.cos(a2) * outer_r, cy + math.sin(a2) * outer_r))
            poly.append((cx + math.cos(a3) * inner_r, cy + math.sin(a3) * inner_r))
        draw.polygon(poly, fill=color)
        draw.ellipse((cx - hole_r, cy - hole_r, cx + hole_r, cy + hole_r), fill=(5, 5, 5, 255))


def render_capsule_photo(
    w: int,
    h: int,
    fill: str,
    parent_bg: str,
    radius: Optional[int] = None,
    border_color: Optional[str] = None,
    border_w: float = 0.0,
    icon_name: Optional[str] = None,
    icon_color: str = ORANGE,
    icon_center_x_ratio: float = 0.5,
    icon_size_ratio: float = 0.50,
) -> ImageTk.PhotoImage:
    """4x supersampled anti-aliased rounded pill/rect/circle with optional crisp vector icon."""
    w = max(8, int(w))
    h = max(8, int(h))
    ss = 3
    W, H = w * ss, h * ss
    img = Image.new("RGBA", (W, H), _hex_to_rgba(parent_bg, 255))
    draw = ImageDraw.Draw(img)

    rad = (h * ss) // 2 if radius is None else min((h * ss) // 2, int(radius * ss))
    pad = max(1, int(round(border_w * ss * 0.5))) if border_color else 0
    outline = _hex_to_rgba(border_color, 255) if border_color else None
    bw = max(1, int(round(border_w * ss))) if border_color else 0

    draw.rounded_rectangle(
        (pad, pad, W - 1 - pad, H - 1 - pad),
        radius=rad,
        fill=_hex_to_rgba(fill, 255),
        outline=outline,
        width=bw,
    )

    if icon_name:
        icx = W * icon_center_x_ratio
        icy = H * 0.5
        isize = min(W, H) * icon_size_ratio
        draw_vector_icon(draw, icon_name, icx, icy, isize, _hex_to_rgba(icon_color, 255))

    out = img.resize((w, h), Image.Resampling.LANCZOS).convert("RGB")
    return ImageTk.PhotoImage(out)


# -------------------- Custom Rounded Interactive Tk Widgets --------------------

class CircleMenuButton(tk.Canvas):
    """Top-left pure black circle with 3 orange horizontal hamburger bars (Page 1 collapsed state)."""

    def __init__(self, parent: tk.Widget, size: int = 62, parent_bg: str = BG_DARK, command: Optional[Callable[[], None]] = None) -> None:
        super().__init__(parent, width=size, height=size, bg=parent_bg, highlightthickness=0, bd=0, cursor="hand2")
        self._size = size
        self._parent_bg = parent_bg
        self._cmd = command
        self._hover = False
        self._photo: Optional[ImageTk.PhotoImage] = None
        self.bind("<Enter>", lambda _e: self._set_hover(True))
        self.bind("<Leave>", lambda _e: self._set_hover(False))
        self.bind("<Button-1>", lambda _e: self._on_click())
        self._redraw()

    def _set_hover(self, h: bool) -> None:
        if h != self._hover:
            self._hover = h
            self._redraw()

    def _on_click(self) -> None:
        if self._cmd:
            self._cmd()

    def _redraw(self) -> None:
        fill = BLACK_PILL_HOVER if self._hover else BLACK_PILL
        border = ORANGE if self._hover else None
        self._photo = render_capsule_photo(
            self._size, self._size,
            fill=fill, parent_bg=self._parent_bg,
            border_color=border, border_w=1.8 if border else 0.0,
            icon_name="menu", icon_color=ORANGE, icon_center_x_ratio=0.5, icon_size_ratio=0.50,
        )
        self.delete("all")
        self.create_image(0, 0, anchor=tk.NW, image=self._photo)


class PillButton(tk.Canvas):
    """
    Full-capsule anti-aliased pill button with native ClearType Chinese text + optional orange vector icon.
    Auto-redraws smoothly on resize so 4 top view tabs stay equal-width across any window size!
    """

    def __init__(
        self,
        parent: tk.Widget,
        text: str,
        height: int = 56,
        width: int = 160,
        parent_bg: str = BG_DARK,
        fill: str = PILL_GRAY,
        hover_fill: str = PILL_GRAY_HOVER,
        active_fill: str = ORANGE,
        text_color: str = ORANGE_MUTED,
        active_text_color: str = TEXT_WHITE,
        border_color: Optional[str] = None,
        active_border_color: Optional[str] = None,
        icon_name: Optional[str] = None,
        icon_color: str = ORANGE,
        font_size: int = 12,
        bold: bool = True,
        active: bool = False,
        command: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__(parent, width=width, height=height, bg=parent_bg, highlightthickness=0, bd=0, cursor="hand2")
        self._text = text
        self._cur_h = height
        self._cur_w = width
        self._parent_bg = parent_bg
        self._fill = fill
        self._hover_fill = hover_fill
        self._active_fill = active_fill
        self._text_color = text_color
        self._active_text_color = active_text_color
        self._border_color = border_color
        self._active_border_color = active_border_color
        self._icon_name = icon_name
        self._icon_color = icon_color
        self._font_size = font_size
        self._bold = bold
        self._active = active
        self._hover = False
        self._cmd = command
        self._photo: Optional[ImageTk.PhotoImage] = None

        self.bind("<Configure>", self._on_resize)
        self.bind("<Enter>", lambda _e: self._set_hover(True))
        self.bind("<Leave>", lambda _e: self._set_hover(False))
        self.bind("<Button-1>", lambda _e: self._on_click())
        self._redraw()

    def set_active(self, active: bool) -> None:
        if self._active != active:
            self._active = active
            self._redraw()

    def set_text(self, text: str) -> None:
        if self._text != text:
            self._text = text
            self._redraw()

    def set_colors(self, fill: Optional[str] = None, text_color: Optional[str] = None) -> None:
        if fill is not None:
            self._fill = fill
        if text_color is not None:
            self._text_color = text_color
        self._redraw()

    def _on_resize(self, ev) -> None:
        nw, nh = max(24, int(ev.width)), max(24, int(ev.height))
        if abs(nw - self._cur_w) >= 2 or abs(nh - self._cur_h) >= 2:
            self._cur_w, self._cur_h = nw, nh
            self._redraw()

    def _set_hover(self, h: bool) -> None:
        if h != self._hover:
            self._hover = h
            self._redraw()

    def _on_click(self) -> None:
        if self._cmd:
            self._cmd()

    def _redraw(self) -> None:
        w, h = self._cur_w, self._cur_h
        if self._active:
            bg_fill = self._active_fill
            fg = self._active_text_color
            bcol = self._active_border_color
        else:
            bg_fill = self._hover_fill if self._hover else self._fill
            fg = self._text_color
            bcol = self._border_color

        bw = 2.0 if bcol else 0.0
        icon_x_ratio = min(0.26, max(0.18, (h * 0.62) / max(1, w)))
        self._photo = render_capsule_photo(
            w, h,
            fill=bg_fill,
            parent_bg=self._parent_bg,
            border_color=bcol,
            border_w=bw,
            icon_name=self._icon_name,
            icon_color=self._icon_color,
            icon_center_x_ratio=icon_x_ratio,
            icon_size_ratio=0.52,
        )
        self.delete("all")
        self.create_image(0, 0, anchor=tk.NW, image=self._photo)

        weight = "bold" if self._bold else "normal"
        if self._icon_name:
            # Left-aligned next to icon (exact match to Page 2 `選單`, `儀錶板`, `視角`, `設定`)
            tx = int(w * icon_x_ratio + h * 0.36)
            self.create_text(tx, h // 2, text=self._text, fill=fg, anchor=tk.W, font=(UI_FONT, self._font_size, weight))
        else:
            self.create_text(w // 2, h // 2, text=self._text, fill=fg, anchor=tk.CENTER, font=(UI_FONT, self._font_size, weight))


class RoundedPanelFrame(tk.Canvas):
    """Anti-aliased rounded container panel (used for Page 2's #757575 sidebar drawer & #262626 cards)."""

    def __init__(
        self,
        parent: tk.Widget,
        fill: str = SIDEBAR_GRAY,
        parent_bg: str = BG_DARK,
        radius: int = 28,
        pad_x: int = 12,
        pad_y: int = 14,
        border_color: Optional[str] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> None:
        kw = {"bg": parent_bg, "highlightthickness": 0, "bd": 0}
        if width is not None:
            kw["width"] = width
        if height is not None:
            kw["height"] = height
        super().__init__(parent, **kw)
        self._fill = fill
        self._parent_bg = parent_bg
        self._radius = radius
        self._pad_x = pad_x
        self._pad_y = pad_y
        self._border_color = border_color
        self._cur_w = width or 200
        self._cur_h = height or 200
        self._bg_photo: Optional[ImageTk.PhotoImage] = None
        self._bg_id: Optional[int] = None

        self.inner = tk.Frame(self, bg=fill, bd=0, highlightthickness=0)
        self._win_id = self.create_window(pad_x, pad_y, anchor=tk.NW, window=self.inner)
        self.bind("<Configure>", self._on_resize)
        self._redraw_bg()

    def _on_resize(self, ev) -> None:
        nw, nh = max(32, int(ev.width)), max(32, int(ev.height))
        if abs(nw - self._cur_w) >= 2 or abs(nh - self._cur_h) >= 2:
            self._cur_w, self._cur_h = nw, nh
            self._redraw_bg()
        self.itemconfigure(self._win_id, width=max(16, nw - self._pad_x * 2), height=max(16, nh - self._pad_y * 2))

    def _redraw_bg(self) -> None:
        self._bg_photo = render_capsule_photo(
            self._cur_w, self._cur_h,
            fill=self._fill,
            parent_bg=self._parent_bg,
            radius=self._radius,
            border_color=self._border_color,
            border_w=1.5 if self._border_color else 0.0,
        )
        if self._bg_id is None:
            self._bg_id = self.create_image(0, 0, anchor=tk.NW, image=self._bg_photo)
            self.tag_lower(self._bg_id)
        else:
            self.itemconfigure(self._bg_id, image=self._bg_photo)


# -------------------- Rounded Video Mask & Fixed 3rd-Person 3D Stage --------------------

class RoundedMaskCache:
    """Caches 2x anti-aliased rounded-rectangle alpha masks so 25fps live video clipping costs <0.5ms."""

    def __init__(self) -> None:
        self._key: Tuple[int, int, int] = (0, 0, 0)
        self._mask: Optional[Image.Image] = None
        self._bg_cache: Dict[Tuple[int, int, str], Image.Image] = {}

    def apply(self, img_rgb: Image.Image, radius: int = 28, bg_hex: str = BG_DARK) -> Image.Image:
        w, h = img_rgb.size
        key = (w, h, radius)
        if self._key != key or self._mask is None:
            ss = 2
            m = Image.new("L", (w * ss, h * ss), 0)
            d = ImageDraw.Draw(m)
            d.rounded_rectangle((0, 0, w * ss - 1, h * ss - 1), radius=radius * ss, fill=255)
            self._mask = m.resize((w, h), Image.Resampling.LANCZOS)
            self._key = key
            self._bg_cache.clear()
        bg_key = (w, h, bg_hex)
        bg = self._bg_cache.get(bg_key)
        if bg is None:
            r, g, b, _ = _hex_to_rgba(bg_hex)
            bg = Image.new("RGB", (w, h), (r, g, b))
            self._bg_cache[bg_key] = bg
        return Image.composite(img_rgb, bg, self._mask)


def render_placeholder_stage(w: int, h: int, title: str, subtitle: str, accent_hex: str = ORANGE) -> Image.Image:
    """Clean, minimal dark slate stage shown inside the rounded viewport when a camera feed is idle."""
    img = Image.new("RGB", (w, h), (22, 24, 28))
    draw = ImageDraw.Draw(img)

    # Subtle perspective room floor placed below the centered status/CTA block (no overlap)
    horizon_y = int(h * 0.67)
    cx = w * 0.5
    grid_c = (38, 42, 48)
    for gx in range(-6, 7):
        bx = cx + gx * (w * 0.14)
        tx = cx + gx * (w * 0.032)
        draw.line((tx, horizon_y, bx, h), fill=grid_c, width=1)
    for row in range(1, 6):
        t = (row / 5.0) ** 1.6
        y = int(horizon_y + t * (h - horizon_y))
        draw.line((0, y, w, y), fill=grid_c, width=1)

    # Floor standing ring positioned cleanly on the lower VR floor
    rr = min(w, h) * 0.12
    ring_y = int(h * 0.82)
    draw.ellipse(
        (cx - rr, ring_y - rr * 0.34, cx + rr, ring_y + rr * 0.34),
        outline=_hex_to_rgba(accent_hex)[:3],
        width=2,
    )
    return img


def render_third_person_3d_stage(
    w: int,
    h: int,
    body33: Optional[List[Tuple[float, float, float]]],
    body_tracked: bool,
    left_hand_pos: Optional[Tuple[float, float, float]],
    right_hand_pos: Optional[Tuple[float, float, float]],
    c300_pos: List[float],
    desk_pos: List[float],
    stereo_fbt: bool,
) -> Image.Image:
    """
    Renders a crisp Fixed 3rd-Person 3D Stage view (camera positioned at (+1.85, 1.75, -2.45) looking at (0, 0.92, -0.15)):
      - Floor grid (Y=0) with play-space ring
      - Calibrated AG32C top C300 & side A54 camera markers
      - Live 33-point 3D skeleton + 7 FBT tracker highlights + Left/Right hand spheres with drop lines!
    """
    img = Image.new("RGB", (w, h), (18, 20, 24))
    draw = ImageDraw.Draw(img)

    # Fixed 3rd-person orbit vantage looking diagonally across player & both cameras
    cam_pos = (1.85, 1.75, -2.45)
    target = (0.0, 0.92, -0.15)
    fx_v = target[0] - cam_pos[0]
    fy_v = target[1] - cam_pos[1]
    fz_v = target[2] - cam_pos[2]
    fl = max(1e-6, math.sqrt(fx_v * fx_v + fy_v * fy_v + fz_v * fz_v))
    fwd = (fx_v / fl, fy_v / fl, fz_v / fl)
    # Right = cross(fwd, world_up)
    rx = fwd[1] * 0.0 - fwd[2] * 1.0
    ry = fwd[2] * 0.0 - fwd[0] * 0.0
    rz = fwd[0] * 1.0 - fwd[1] * 0.0
    rl = max(1e-6, math.sqrt(rx * rx + ry * ry + rz * rz))
    right = (rx / rl, ry / rl, rz / rl)
    # Up = cross(right, fwd)
    up = (
        right[1] * fwd[2] - right[2] * fwd[1],
        right[2] * fwd[0] - right[0] * fwd[2],
        right[0] * fwd[1] - right[1] * fwd[0],
    )
    focal = min(w, h) * 1.05

    def proj(p: Tuple[float, float, float]) -> Optional[Tuple[float, float]]:
        dx, dy, dz = p[0] - cam_pos[0], p[1] - cam_pos[1], p[2] - cam_pos[2]
        zc = dx * fwd[0] + dy * fwd[1] + dz * fwd[2]
        if zc < 0.25:
            return None
        xc = dx * right[0] + dy * right[1] + dz * right[2]
        yc = dx * up[0] + dy * up[1] + dz * up[2]
        return (w * 0.5 + (xc / zc) * focal, h * 0.5 - (yc / zc) * focal)

    # 1. Floor grid on Y = 0 (-2.0m .. +2.0m)
    for k in range(-4, 5):
        v = k * 0.5
        col = (52, 56, 64) if k == 0 else (34, 38, 44)
        p1, p2 = proj((v, 0.0, -2.2)), proj((v, 0.0, 1.8))
        if p1 and p2:
            draw.line((p1[0], p1[1], p2[0], p2[1]), fill=col, width=1)
        p3, p4 = proj((-2.0, 0.0, v)), proj((2.0, 0.0, v))
        if p3 and p4:
            draw.line((p3[0], p3[1], p4[0], p4[1]), fill=col, width=1)

    # Center standing circle
    ring_pts = []
    for i in range(37):
        ang = (2.0 * math.pi * i) / 36.0
        pt = proj((math.cos(ang) * 0.55, 0.01, math.sin(ang) * 0.55))
        if pt:
            ring_pts.append(pt)
    if len(ring_pts) >= 4:
        draw.line(ring_pts, fill=(255, 138, 61), width=2)

    # 2. Draw AG32C desk cameras (C300 & A54) + view rays toward center
    for cp, col in ((c300_pos, (56, 189, 248)), (desk_pos, (34, 197, 94))):
        if len(cp) == 3:
            p_cam = proj((cp[0], cp[1], cp[2]))
            p_floor = proj((cp[0], 0.0, cp[2]))
            p_aim = proj((0.0, 1.0, 0.0))
            if p_cam and p_floor:
                draw.line((p_floor[0], p_floor[1], p_cam[0], p_cam[1]), fill=(60, 65, 72), width=2)
            if p_cam and p_aim:
                draw.line((p_cam[0], p_cam[1], p_aim[0], p_aim[1]), fill=(col[0] // 3, col[1] // 3, col[2] // 3), width=1)
            if p_cam:
                draw.ellipse((p_cam[0] - 6, p_cam[1] - 6, p_cam[0] + 6, p_cam[1] + 6), fill=col, outline=(255, 255, 255), width=1)

    # 3. Draw 3D Body Skeleton (live or subtle ghost standing reference)
    bones = [
        (11, 12), (11, 23), (12, 24), (23, 24),
        (11, 13), (13, 15), (12, 14), (14, 16),
        (23, 25), (25, 27), (24, 26), (26, 28),
        (27, 31), (28, 32), (0, 11), (0, 12),
    ]
    if body_tracked and body33 and len(body33) == 33:
        line_col = (255, 138, 61) if stereo_fbt else (56, 189, 248)
        for a, b in bones:
            pa, pb = proj(body33[a]), proj(body33[b])
            if pa and pb:
                draw.line((pa[0], pa[1], pb[0], pb[1]), fill=line_col, width=4)
        waist = (
            (body33[23][0] + body33[24][0]) * 0.5,
            (body33[23][1] + body33[24][1]) * 0.5,
            (body33[23][2] + body33[24][2]) * 0.5,
        )
        for jp, r_px, jcol in [
            (body33[0], 11, (255, 255, 255)),
            (waist, 8, (255, 138, 61)),
            (body33[13], 6, (56, 189, 248)),
            (body33[14], 6, (56, 189, 248)),
            (body33[25], 6, (34, 197, 94)),
            (body33[26], 6, (34, 197, 94)),
            (body33[27], 7, (34, 197, 94)),
            (body33[28], 7, (34, 197, 94)),
        ]:
            pp = proj(jp)
            if pp:
                draw.ellipse((pp[0] - r_px, pp[1] - r_px, pp[0] + r_px, pp[1] + r_px), fill=jcol)
    else:
        head_p = proj((0.0, 1.58, 0.0))
        sh_l, sh_r = proj((-0.20, 1.40, 0.0)), proj((0.20, 1.40, 0.0))
        hp_l, hp_r = proj((-0.12, 0.90, 0.0)), proj((0.12, 0.90, 0.0))
        ft_l, ft_r = proj((-0.12, 0.05, 0.0)), proj((0.12, 0.05, 0.0))
        ghost = (70, 76, 86)
        for pa, pb in ((sh_l, sh_r), (sh_l, hp_l), (sh_r, hp_r), (hp_l, hp_r), (hp_l, ft_l), (hp_r, ft_r)):
            if pa and pb:
                draw.line((pa[0], pa[1], pb[0], pb[1]), fill=ghost, width=3)
        if head_p:
            draw.ellipse((head_p[0] - 12, head_p[1] - 12, head_p[0] + 12, head_p[1] + 12), outline=ghost, width=3)

    # 4. Left (Orange) / Right (Sky Blue) hands in 3D space with floor drop lines
    for hp, col in ((left_hand_pos, (255, 138, 61)), (right_hand_pos, (56, 189, 248))):
        if hp is not None:
            pp = proj(hp)
            pf = proj((hp[0], 0.0, hp[2]))
            if pp and pf:
                draw.line((pf[0], pf[1], pp[0], pp[1]), fill=(col[0] // 2, col[1] // 2, col[2] // 2), width=1)
                draw.ellipse((pf[0] - 3, pf[1] - 2, pf[0] + 3, pf[1] + 2), fill=col)
            if pp:
                draw.ellipse((pp[0] - 9, pp[1] - 9, pp[0] + 9, pp[1] + 9), fill=col, outline=(255, 255, 255), width=2)

    return img
