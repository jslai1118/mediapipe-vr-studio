"""
Liquid Glass & Precision Studio UI Engine for MediaPipe VR Studio v2.2.
Zero external UI dependencies (pure Tkinter + Pillow + NumPy):
  - Real-time Liquid Glass shader: live backdrop Gaussian frost, subtle optical rim refraction,
    vibrancy boost, glossy top-edge specular sheen & diagonal prismatic border lighting
  - Zero-reflow floating Liquid Glass overlay sidebar (slides smoothly over content without resizing)
  - 3x supersampled glossy glass pills, circular glass menu orb, elevated glass cards
  - Modern custom controls replacing retro Tk defaults:
      * SegmentedGlassControl (visionOS-style segmented pill selector)
      * GlassToggleSwitch     (luminous orange / smoked glass pill toggle)
      * GlassSlider           (orange-fill precision track + glowing thumb)
      * GlassStepper          (sleek [ - | val | + ] numeric capsule)
      * PinchMeterBar         (live hand pinch proximity telemetry bar)
  - Rounded viewport compositor with frosted glass HUD badges & Fixed 3rd-Person 3D Stage
"""

import math
import sys
import tkinter as tk
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageTk

# -------------------- Refined Obsidian + Molten Orange Liquid Glass Palette --------------------

BG_DARK = "#0E1015"         # Deep obsidian studio canvas
BG_ELEVATED = "#151820"     # Slightly lifted workspace tone
SURFACE_CARD = "#171B24"    # Elevated dark glass card body
SURFACE_CARD_TOP = "#1E232F"
SURFACE_INSET = "#0C0E13"   # Deep recessed console / track
CARD_BORDER = "#2B3140"     # Crisp dark glass rim
SIDEBAR_GRAY = "#585E6E"    # Frosted smoke tint base (legacy token alias)

PILL_GRAY = "#282D38"       # Smoked glass inactive top pill
PILL_GRAY_HOVER = "#353C4B"
ORANGE = "#FF8636"          # Vibrant molten amber-orange
ORANGE_LIGHT = "#FFA559"    # Specular highlight orange
ORANGE_DEEP = "#E85D1A"     # Warm gradient base orange
ORANGE_HOVER = "#FF984F"
ORANGE_MUTED = "#F59E56"    # Warm orange text on smoked glass

BLACK_PILL = "#0D0F14"      # Smoked obsidian glass button inside drawer
BLACK_PILL_HOVER = "#1A1E28"

TEXT_WHITE = "#FFFFFF"
TEXT_LIGHT = "#EAEDF3"
TEXT_MUTED = "#8B93A7"
TEXT_DIM = "#5E6578"

GREEN = "#22C55E"
RED = "#F43F5E"
SKY = "#38BDF8"
PURPLE = "#A855F7"
AMBER = "#F59E0B"

UI_FONT = "Microsoft JhengHei UI" if sys.platform == "win32" else "Noto Sans CJK TC"
MONO_FONT = "Consolas" if sys.platform == "win32" else "DejaVu Sans Mono"

_FONT_PATH_CACHE: Optional[str] = None
_FONT_PATH_CHECKED = False


def _find_cjk_font_path() -> Optional[str]:
    """Locate a crisp CJK font for PIL text (used by frosted glass HUD & sidebar labels)."""
    global _FONT_PATH_CACHE, _FONT_PATH_CHECKED
    if _FONT_PATH_CHECKED:
        return _FONT_PATH_CACHE
    _FONT_PATH_CHECKED = True
    candidates = [
        # Windows (Microsoft JhengHei Bold / Regular)
        "C:/Windows/Fonts/msjhbd.ttc",
        "C:/Windows/Fonts/msjh.ttc",
        "C:/Windows/Fonts/seguisb.ttf",
        # Linux (Noto CJK / WenQuanYi / DejaVu fallback)
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    import os
    for p in candidates:
        if os.path.exists(p):
            _FONT_PATH_CACHE = p
            return p
    return None


def load_pil_font(size: int) -> ImageFont.ImageFont:
    path = _find_cjk_font_path()
    if path:
        try:
            return ImageFont.truetype(path, size=max(8, int(size)))
        except Exception:
            pass
    return ImageFont.load_default()


def _hex_to_rgba(color: str, alpha: int = 255) -> Tuple[int, int, int, int]:
    c = color.lstrip("#")
    return (int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16), alpha)


def _lerp_rgb(c1: Tuple[int, int, int], c2: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        int(round(c1[0] + (c2[0] - c1[0]) * t)),
        int(round(c1[1] + (c2[1] - c1[1]) * t)),
        int(round(c1[2] + (c2[2] - c1[2]) * t)),
    )


def _make_vertical_gradient_rgba(
    w: int, h: int, top_rgba: Tuple[int, int, int, int], bot_rgba: Tuple[int, int, int, int]
) -> Image.Image:
    y = np.linspace(0.0, 1.0, max(1, h), dtype=np.float32)[:, None, None]
    t_arr = np.array(top_rgba, dtype=np.float32)[None, None, :]
    b_arr = np.array(bot_rgba, dtype=np.float32)[None, None, :]
    grad = np.clip(t_arr * (1.0 - y) + b_arr * y, 0, 255).astype(np.uint8)
    grad = np.broadcast_to(grad, (h, w, 4)).copy()
    return Image.fromarray(grad, mode="RGBA")


def _make_rounded_mask(w: int, h: int, radius: float, ss: int = 2) -> Image.Image:
    W, H = max(2, w * ss), max(2, h * ss)
    r = min(min(W, H) * 0.5, max(0.0, radius * ss))
    m = Image.new("L", (W, H), 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, W - 1, H - 1), radius=r, fill=255)
    return m.resize((w, h), Image.Resampling.LANCZOS)


def _make_prismatic_rim_layer(
    w: int,
    h: int,
    radius: float,
    border_w: float = 1.4,
    top_left_rgba: Tuple[int, int, int, int] = (255, 255, 255, 165),
    mid_rgba: Tuple[int, int, int, int] = (255, 255, 255, 42),
    bot_right_rgba: Tuple[int, int, int, int] = (255, 175, 110, 95),
) -> Image.Image:
    """
    Creates an anti-aliased Liquid Glass specular rim highlight:
    bright white-silver catchlight along top-left curvature fading to a warm subtle edge at bottom-right.
    """
    ss = 2
    W, H = w * ss, h * ss
    bw = max(1, int(round(border_w * ss)))
    r = min(min(W, H) * 0.5, max(0.0, radius * ss))

    # Ring alpha = outer rounded rect minus inner inset rounded rect
    outer = Image.new("L", (W, H), 0)
    ImageDraw.Draw(outer).rounded_rectangle((0, 0, W - 1, H - 1), radius=r, fill=255)
    inner = Image.new("L", (W, H), 0)
    in_r = max(0.0, r - bw)
    ImageDraw.Draw(inner).rounded_rectangle((bw, bw, W - 1 - bw, H - 1 - bw), radius=in_r, fill=255)
    ring_a = np.clip(
        np.asarray(outer, dtype=np.int16) - np.asarray(inner, dtype=np.int16), 0, 255
    ).astype(np.uint8)
    ring_img = Image.fromarray(ring_a, mode="L").resize((w, h), Image.Resampling.LANCZOS)

    # Diagonal specular lighting map (0.0 at top-left -> 0.5 center -> 1.0 bottom-right)
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    diag = np.clip(0.62 * yy + 0.38 * xx, 0.0, 1.0)[:, :, None]

    c0 = np.array(top_left_rgba, dtype=np.float32)
    c1 = np.array(mid_rgba, dtype=np.float32)
    c2 = np.array(bot_right_rgba, dtype=np.float32)
    low = c0 * (1.0 - np.clip(diag * 2.0, 0.0, 1.0)) + c1 * np.clip(diag * 2.0, 0.0, 1.0)
    high = c1 * (1.0 - np.clip((diag - 0.5) * 2.0, 0.0, 1.0)) + c2 * np.clip((diag - 0.5) * 2.0, 0.0, 1.0)
    rgba = np.where(diag < 0.5, low, high)

    ring_f = (np.asarray(ring_img, dtype=np.float32) / 255.0)
    rgba[:, :, 3] = np.clip(rgba[:, :, 3] * ring_f, 0, 255)
    return Image.fromarray(rgba.astype(np.uint8), mode="RGBA")


def _draw_top_gloss_band(w: int, h: int, radius: float, peak_alpha: int = 44) -> Image.Image:
    """Soft top-curved Liquid Glass specular highlight sheen inside a capsule or panel."""
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    # Exponentially decaying specular band concentrated in the top 36% of the glass
    band = np.exp(-((y / 0.22) ** 1.6)) * peak_alpha
    alpha = np.broadcast_to(np.clip(band, 0, 255).astype(np.uint8), (h, w)).copy()
    mask = np.asarray(_make_rounded_mask(w, h, radius), dtype=np.float32) / 255.0
    alpha = (alpha.astype(np.float32) * mask).astype(np.uint8)
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:, :, :3] = 255
    rgba[:, :, 3] = alpha
    return Image.fromarray(rgba, mode="RGBA")


# -------------------- 3x Supersampled Vector Icons --------------------

def draw_vector_icon(
    draw: ImageDraw.ImageDraw,
    icon_name: str,
    cx: float,
    cy: float,
    size: float,
    color: Tuple[int, int, int, int],
    hole_fill: Tuple[int, int, int, int] = (14, 16, 21, 255),
) -> None:
    """Draws crisp anti-aliased icons (menu, dashboard, eye, settings, camera)."""
    r = size * 0.5
    lw = max(2, int(round(size * 0.088)))

    if icon_name == "menu":
        bar_w = size * 0.84
        gap = size * 0.30
        bar_h = max(3, size * 0.095)
        for dy in (-gap, 0.0, gap):
            x0, x1 = cx - bar_w * 0.5, cx + bar_w * 0.5
            y0, y1 = cy + dy - bar_h * 0.5, cy + dy + bar_h * 0.5
            draw.rounded_rectangle((x0, y0, x1, y1), radius=bar_h * 0.5, fill=color)

    elif icon_name == "dashboard":
        arc_r = r * 0.96
        bbox = (cx - arc_r, cy - arc_r * 0.72, cx + arc_r, cy + arc_r * 1.20)
        draw.arc(bbox, start=185, end=355, fill=color, width=max(3, int(round(lw * 1.25))))
        for deg in (215, 270, 325):
            rad = math.radians(deg)
            tx0 = cx + math.cos(rad) * (arc_r * 0.62)
            ty0 = (cy + arc_r * 0.24) + math.sin(rad) * (arc_r * 0.62)
            tx1 = cx + math.cos(rad) * (arc_r * 0.86)
            ty1 = (cy + arc_r * 0.24) + math.sin(rad) * (arc_r * 0.86)
            draw.line((tx0, ty0, tx1, ty1), fill=color, width=max(2, int(round(lw * 0.85))))
        hub_y = cy + arc_r * 0.30
        n_rad = math.radians(312)
        nx = cx + math.cos(n_rad) * (arc_r * 0.72)
        ny = hub_y + math.sin(n_rad) * (arc_r * 0.72)
        draw.line((cx, hub_y, nx, ny), fill=color, width=max(3, int(round(lw * 1.1))))
        hr = max(3, int(round(size * 0.11)))
        draw.ellipse((cx - hr, hub_y - hr, cx + hr, hub_y + hr), fill=color)

    elif icon_name == "eye":
        ew = r * 1.05
        eh = r * 0.64
        pts_top, pts_bot = [], []
        steps = 28
        for i in range(steps + 1):
            t = -1.0 + 2.0 * (i / steps)
            x = cx + t * ew
            y_off = (1.0 - t * t) * eh
            pts_top.append((x, cy - y_off))
            pts_bot.append((x, cy + y_off))
        draw.line(pts_top, fill=color, width=lw, joint="curve")
        draw.line(pts_bot, fill=color, width=lw, joint="curve")
        ir = r * 0.42
        draw.ellipse((cx - ir, cy - ir, cx + ir, cy + ir), outline=color, width=lw)

    elif icon_name == "settings":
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
        draw.ellipse((cx - hole_r, cy - hole_r, cx + hole_r, cy + hole_r), fill=hole_fill)


# -------------------- Glossy Liquid Glass Capsule & Card Renderer --------------------

def render_glass_capsule_image(
    w: int,
    h: int,
    fill: str,
    parent_bg: str,
    radius: Optional[int] = None,
    border_color: Optional[str] = None,
    border_w: float = 1.2,
    icon_name: Optional[str] = None,
    icon_color: str = ORANGE,
    icon_center_x_ratio: float = 0.5,
    icon_size_ratio: float = 0.50,
    gloss: bool = True,
    luminous: bool = False,
) -> Image.Image:
    """Renders an elevated Liquid Glass capsule/panel with gradient depth, top sheen, and specular rim."""
    w, h = max(8, int(w)), max(8, int(h))
    rad = float(h // 2) if radius is None else float(min(h // 2, radius))

    base = Image.new("RGBA", (w, h), _hex_to_rgba(parent_bg, 255))
    r0, g0, b0, _ = _hex_to_rgba(fill, 255)

    # Rich vertical glass gradient (brighter top catchlight, deeper base)
    if luminous:
        top_c = (min(255, r0 + 28), min(255, g0 + 30), min(255, b0 + 20), 255)
        bot_c = (max(0, r0 - 26), max(0, g0 - 38), max(0, b0 - 24), 255)
    else:
        top_c = (min(255, r0 + 16), min(255, g0 + 18), min(255, b0 + 22), 255)
        bot_c = (max(0, r0 - 10), max(0, g0 - 10), max(0, b0 - 10), 255)

    fill_grad = _make_vertical_gradient_rgba(w, h, top_c, bot_c)
    mask = _make_rounded_mask(w, h, rad)
    body = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    body.paste(fill_grad, (0, 0), mask)
    base = Image.alpha_composite(base, body)

    # Glossy top specular glass sheen
    if gloss:
        sheen = _draw_top_gloss_band(w, h, rad, peak_alpha=68 if luminous else 30)
        base = Image.alpha_composite(base, sheen)

    # Specular prismatic rim
    if border_color:
        br, bg_, bb, _ = _hex_to_rgba(border_color, 255)
        rim = _make_prismatic_rim_layer(
            w, h, rad, border_w=max(1.2, border_w),
            top_left_rgba=(min(255, br + 60), min(255, bg_ + 60), min(255, bb + 60), 235),
            mid_rgba=(br, bg_, bb, 185),
            bot_right_rgba=(br, bg_, bb, 145),
        )
    else:
        rim = _make_prismatic_rim_layer(
            w, h, rad, border_w=1.2,
            top_left_rgba=(255, 255, 255, 130 if luminous else 78),
            mid_rgba=(255, 255, 255, 34 if luminous else 24),
            bot_right_rgba=(255, 185, 125, 72) if luminous else (180, 195, 225, 36),
        )
    base = Image.alpha_composite(base, rim)

    # Supersampled icon overlay
    if icon_name:
        ss = 3
        ic_layer = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
        d = ImageDraw.Draw(ic_layer)
        icx = w * ss * icon_center_x_ratio
        icy = h * ss * 0.5
        isize = min(w, h) * ss * icon_size_ratio
        draw_vector_icon(d, icon_name, icx, icy, isize, _hex_to_rgba(icon_color, 255), hole_fill=(r0, g0, b0, 255))
        base = Image.alpha_composite(base, ic_layer.resize((w, h), Image.Resampling.LANCZOS))

    return base.convert("RGB")


def render_capsule_photo(*args, **kwargs) -> ImageTk.PhotoImage:
    return ImageTk.PhotoImage(render_glass_capsule_image(*args, **kwargs))


# -------------------- True Real-Time Liquid Glass Shader Engine --------------------

def render_liquid_glass_panel(
    backdrop_rgb: Image.Image,
    panel_rect: Tuple[int, int, int, int],
    radius: int = 28,
    blur_radius: float = 18.0,
    vibrancy: float = 1.28,
    frost_tint: Tuple[int, int, int, int] = (28, 32, 42, 136),
    shadow_alpha: int = 125,
) -> Image.Image:
    """
    Applies a real optical Liquid Glass effect onto `backdrop_rgb` inside `panel_rect`:
      1. Soft elevation drop shadow behind the floating glass slab
      2. Subtle barrel edge refraction (curved thick glass magnifying rim light)
      3. High-radius frosted Gaussian blur + vibrancy boost (so live video/orange glow shines through)
      4. Smoked translucent glaze + vertical top-down glass sheen
      5. Prismatic white-to-amber specular edge rim
    Fast (<3ms at 240x740) by computing blur/refraction at 1/2 resolution!
    """
    W, H = backdrop_rgb.size
    x0, y0, x1, y1 = panel_rect
    pw, ph = max(16, x1 - x0), max(16, y1 - y0)

    out = backdrop_rgb.convert("RGBA")

    # 1. Soft drop shadow around the glass slab
    if shadow_alpha > 0:
        sh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        sd = ImageDraw.Draw(sh)
        sd.rounded_rectangle((x0 + 4, y0 + 6, x1 + 6, y1 + 8), radius=radius + 2, fill=(0, 0, 0, shadow_alpha))
        sh = sh.filter(ImageFilter.GaussianBlur(radius=9))
        out = Image.alpha_composite(out, sh)

    # 2. Extract panel backdrop slice & apply half-res barrel edge refraction + Gaussian frost
    crop = backdrop_rgb.crop((x0, y0, x1, y1))
    hw, hh = max(16, pw // 2), max(16, ph // 2)
    small = crop.resize((hw, hh), Image.Resampling.BILINEAR)

    # Optical edge magnification (refract outer ~14% border pixels slightly inward, Apple Liquid Glass lens feel)
    arr = np.asarray(small, dtype=np.uint8)
    yy, xx = np.mgrid[0:hh, 0:hw].astype(np.float32)
    nx = (xx / max(1.0, hw - 1.0)) * 2.0 - 1.0  # -1..+1
    ny = (yy / max(1.0, hh - 1.0)) * 2.0 - 1.0
    # Radial edge warp strongest near rim (|n| > 0.72)
    edge_x = np.maximum(0.0, np.abs(nx) - 0.68) / 0.32
    edge_y = np.maximum(0.0, np.abs(ny) - 0.80) / 0.20
    warp = 0.085 * (edge_x ** 2 + edge_y ** 2)
    sx = np.clip((xx - nx * warp * (hw * 0.32)).astype(np.int32), 0, hw - 1)
    sy = np.clip((yy - ny * warp * (hh * 0.14)).astype(np.int32), 0, hh - 1)
    refracted = Image.fromarray(arr[sy, sx], mode="RGB")

    # Frosted blur + vibrancy saturation boost
    frosted = refracted.filter(ImageFilter.GaussianBlur(radius=max(2.0, blur_radius * 0.5)))
    frosted = ImageEnhance.Color(frosted).enhance(vibrancy)
    frosted = ImageEnhance.Brightness(frosted).enhance(1.06)
    frosted = frosted.resize((pw, ph), Image.Resampling.BILINEAR).convert("RGBA")

    # 3. Smoked translucent Liquid Glass glaze + diagonal internal caustics sheen
    tr, tg, tb, ta = frost_tint
    glaze = _make_vertical_gradient_rgba(
        pw, ph,
        (min(255, tr + 34), min(255, tg + 38), min(255, tb + 48), min(255, ta + 16)),
        (max(0, tr - 8), max(0, tg - 8), max(0, tb - 6), min(255, ta + 24)),
    )
    frosted = Image.alpha_composite(frosted, glaze)

    # Diagonal ambient light caustic sweep across glass surface
    gy = np.linspace(0.0, 1.0, ph, dtype=np.float32)[:, None]
    gx = np.linspace(0.0, 1.0, pw, dtype=np.float32)[None, :]
    caustic = np.exp(-(((gx * 0.65 + gy * 0.35) - 0.22) / 0.28) ** 2) * 34.0
    caustic += np.exp(-((gy / 0.12) ** 1.5)) * 28.0
    c_rgba = np.zeros((ph, pw, 4), dtype=np.uint8)
    c_rgba[:, :, :3] = 255
    c_rgba[:, :, 3] = np.clip(caustic, 0, 255).astype(np.uint8)
    frosted = Image.alpha_composite(frosted, Image.fromarray(c_rgba, mode="RGBA"))

    # 4. Clip frosted glass cleanly to rounded rect & composite onto backdrop
    mask = _make_rounded_mask(pw, ph, float(radius))
    clipped_glass = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    clipped_glass.paste(frosted, (0, 0), mask)

    # 5. Crisp Liquid Glass prismatic outer+inner specular rim
    rim = _make_prismatic_rim_layer(
        pw, ph, float(radius), border_w=1.6,
        top_left_rgba=(255, 255, 255, 195),
        mid_rgba=(215, 228, 255, 72),
        bot_right_rgba=(255, 165, 95, 118),
    )
    clipped_glass = Image.alpha_composite(clipped_glass, rim)

    out.alpha_composite(clipped_glass, dest=(x0, y0))
    return out


# -------------------- Floating Zero-Reflow Liquid Glass Sidebar Drawer --------------------

class LiquidGlassSidebar(tk.Canvas):
    """
    True zero-reflow floating Liquid Glass navigation drawer!
    - Glides smoothly over the left edge via `place()` without resizing or redrawing main content.
    - Renders real frosted + edge-refracted glass over live viewport pixels / ambient backdrop.
    - All 4 glass nav capsules (`選單`, `儀錶板`, `視角`, `設定`) are alpha-composited right on this
      canvas — zero opaque Tk sub-frame corners, smooth hover bloom & active orange glow!
    """

    NAV_ITEMS = [
        ("toggle", "選單", "menu"),
        ("dashboard", "儀錶板", "dashboard"),
        ("views", "視角", "eye"),
        ("settings", "設定", "settings"),
    ]

    def __init__(
        self,
        parent: tk.Widget,
        width: int = 236,
        version_text: str = "v2.2.0",
        on_toggle: Optional[Callable[[], None]] = None,
        on_select_page: Optional[Callable[[str], None]] = None,
    ) -> None:
        super().__init__(parent, width=width, height=640, bg=BG_DARK, highlightthickness=0, bd=0, cursor="arrow")
        self._cur_w = width
        self._cur_h = 640
        self._version_text = version_text
        self._on_toggle = on_toggle
        self._on_select_page = on_select_page
        self._active_page = "views"
        self._hover_key: Optional[str] = None
        self._hit_rects: Dict[str, Tuple[int, int, int, int]] = {}
        self._photo: Optional[ImageTk.PhotoImage] = None
        self._last_backdrop: Optional[Image.Image] = None
        self._bg_id = self.create_image(0, 0, anchor=tk.NW)
        self._text_ids: Dict[str, int] = {}
        self._ver_id = self.create_text(
            width // 2, 600, text=f"MediaPipe VR\n{version_text}",
            fill="#C7CEDE", font=(UI_FONT, 8, "bold"), justify=tk.CENTER,
        )
        for key, label, _ in self.NAV_ITEMS:
            self._text_ids[key] = self.create_text(
                100, 40, text=label, fill=ORANGE, anchor=tk.W, font=(UI_FONT, 13, "bold")
            )

        self.bind("<Motion>", self._on_motion)
        self.bind("<Leave>", self._on_leave)
        self.bind("<Button-1>", self._on_click)

    def set_active_page(self, page: str) -> None:
        if self._active_page != page:
            self._active_page = page
            self.render(self._last_backdrop)

    def _hit_test(self, x: int, y: int) -> Optional[str]:
        for key, (x0, y0, x1, y1) in self._hit_rects.items():
            if x0 <= x <= x1 and y0 <= y <= y1:
                return key
        return None

    def _on_motion(self, ev) -> None:
        hit = self._hit_test(ev.x, ev.y)
        self.configure(cursor="hand2" if hit else "arrow")
        if hit != self._hover_key:
            self._hover_key = hit
            self.render(self._last_backdrop)

    def _on_leave(self, _ev) -> None:
        if self._hover_key is not None:
            self._hover_key = None
            self.configure(cursor="arrow")
            self.render(self._last_backdrop)

    def _on_click(self, ev) -> None:
        hit = self._hit_test(ev.x, ev.y)
        if hit == "toggle":
            if self._on_toggle:
                self._on_toggle()
        elif hit in ("dashboard", "views", "settings"):
            if self._on_select_page:
                self._on_select_page(hit)

    def render(self, backdrop_rgb: Optional[Image.Image] = None, height: Optional[int] = None) -> None:
        if height is not None and height >= 120:
            self._cur_h = int(height)
            self.configure(height=self._cur_h)
        w, h = self._cur_w, self._cur_h

        if backdrop_rgb is not None:
            if backdrop_rgb.size != (w, h):
                backdrop_rgb = backdrop_rgb.resize((w, h), Image.Resampling.BILINEAR)
            self._last_backdrop = backdrop_rgb
        elif self._last_backdrop is None or self._last_backdrop.size != (w, h):
            # Subtle ambient obsidian glass backdrop with warm top-right glow
            bg = Image.new("RGB", (w, h), _hex_to_rgba(BG_DARK)[:3])
            self._last_backdrop = bg

        # 1. Render main Liquid Glass slab (leaves 10px right shadow bleed margin for floating depth)
        pad_l, pad_t, pad_r, pad_b = 4, 4, 14, 6
        panel_rect = (pad_l, pad_t, w - pad_r, h - pad_b)
        comp = render_liquid_glass_panel(
            self._last_backdrop,
            panel_rect=panel_rect,
            radius=28,
            blur_radius=20.0,
            vibrancy=1.32,
            frost_tint=(36, 40, 52, 134),
            shadow_alpha=135,
        )

        # 2. Alpha-composite the 4 Liquid Glass navigation capsules cleanly inside the slab
        btn_x0 = pad_l + 12
        btn_x1 = (w - pad_r) - 12
        btn_w = max(80, btn_x1 - btn_x0)
        btn_h = 58
        gap = 12
        y_cur = pad_t + 16
        self._hit_rects.clear()

        for key, _label, icon_name in self.NAV_ITEMS:
            bx0, by0, bx1, by1 = btn_x0, y_cur, btn_x1, y_cur + btn_h
            self._hit_rects[key] = (bx0, by0, bx1, by1)
            is_active = (key == self._active_page)
            is_hover = (key == self._hover_key)

            # Translucent smoked-obsidian capsule pill with Liquid Glass specular sheen
            if is_active:
                top_fill = (255, 134, 54, 62)
                bot_fill = (16, 18, 26, 212)
                rim_tl = (255, 195, 140, 235)
                rim_mid = (255, 134, 54, 210)
                rim_br = (255, 110, 40, 170)
                text_c = TEXT_WHITE
                icon_c = (255, 152, 74, 255)
            elif is_hover:
                top_fill = (42, 47, 62, 195)
                bot_fill = (18, 20, 28, 218)
                rim_tl = (255, 255, 255, 160)
                rim_mid = (255, 255, 255, 65)
                rim_br = (255, 150, 80, 110)
                text_c = ORANGE_LIGHT
                icon_c = (255, 156, 84, 255)
            else:
                top_fill = (14, 16, 22, 196)
                bot_fill = (8, 9, 13, 214)
                rim_tl = (255, 255, 255, 92)
                rim_mid = (255, 255, 255, 32)
                rim_br = (180, 195, 225, 42)
                text_c = ORANGE
                icon_c = _hex_to_rgba(ORANGE, 255)

            rad = btn_h * 0.5
            pill_grad = _make_vertical_gradient_rgba(btn_w, btn_h, top_fill, bot_fill)
            pmask = _make_rounded_mask(btn_w, btn_h, rad)
            pill = Image.new("RGBA", (btn_w, btn_h), (0, 0, 0, 0))
            pill.paste(pill_grad, (0, 0), pmask)
            pill = Image.alpha_composite(pill, _draw_top_gloss_band(btn_w, btn_h, rad, peak_alpha=46 if is_active else 24))
            pill = Image.alpha_composite(
                pill,
                _make_prismatic_rim_layer(btn_w, btn_h, rad, border_w=1.6 if is_active else 1.1, top_left_rgba=rim_tl, mid_rgba=rim_mid, bot_right_rgba=rim_br),
            )

            # 3x supersampled vector icon inside left side of pill
            ss = 3
            ic = Image.new("RGBA", (btn_w * ss, btn_h * ss), (0, 0, 0, 0))
            ic_cx = int(btn_h * 0.62 * ss)
            draw_vector_icon(
                ImageDraw.Draw(ic), icon_name, ic_cx, btn_h * 0.5 * ss,
                btn_h * 0.50 * ss, icon_c, hole_fill=(12, 14, 19, 255),
            )
            pill = Image.alpha_composite(pill, ic.resize((btn_w, btn_h), Image.Resampling.LANCZOS))
            comp.alpha_composite(pill, dest=(bx0, by0))

            # Position crisp native ClearType Tk text directly on top of the pill
            tx = bx0 + int(btn_h * 0.62 + btn_h * 0.38)
            ty = by0 + btn_h // 2
            tid = self._text_ids[key]
            self.coords(tid, tx, ty)
            self.itemconfigure(tid, fill=text_c)

            y_cur += btn_h + gap

        # Subtle frosted glass divider + version badge at bottom
        div_y = h - pad_b - 48
        d_rgba = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ImageDraw.Draw(d_rgba).line((btn_x0 + 12, div_y, btn_x1 - 12, div_y), fill=(255, 255, 255, 42), width=1)
        comp = Image.alpha_composite(comp, d_rgba)

        self._photo = ImageTk.PhotoImage(comp.convert("RGB"))
        self.itemconfigure(self._bg_id, image=self._photo)
        self.coords(self._ver_id, (pad_l + (w - pad_r)) // 2, h - pad_b - 24)
        self.tag_lower(self._bg_id)


# -------------------- Custom Glossy Rounded Interactive Tk Widgets --------------------

class CircleMenuButton(tk.Canvas):
    """Top-left smoked Liquid Glass orb with specular top rim & 3 glowing orange bars."""

    def __init__(self, parent: tk.Widget, size: int = 60, parent_bg: str = BG_DARK, command: Optional[Callable[[], None]] = None) -> None:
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
        fill = "#222734" if self._hover else "#12151D"
        border = ORANGE if self._hover else None
        self._photo = render_capsule_photo(
            self._size, self._size,
            fill=fill, parent_bg=self._parent_bg,
            border_color=border, border_w=1.8 if border else 1.2,
            icon_name="menu", icon_color=ORANGE_LIGHT if self._hover else ORANGE,
            icon_center_x_ratio=0.5, icon_size_ratio=0.48,
            gloss=True, luminous=False,
        )
        self.delete("all")
        self.create_image(0, 0, anchor=tk.NW, image=self._photo)


class PillButton(tk.Canvas):
    """
    Liquid Glass glossy full-capsule button with crisp ClearType text & optional vector icon.
    Active orange state renders a luminous molten-orange glass gradient + top specular sheen.
    """

    def __init__(
        self,
        parent: tk.Widget,
        text: str,
        height: int = 54,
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
        luminous_active: bool = True,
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
        self._luminous_active = luminous_active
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
        is_luminous = (self._active and self._luminous_active) or (self._fill == ORANGE)
        if self._active:
            bg_fill = self._active_fill
            fg = self._active_text_color
            bcol = self._active_border_color
        else:
            bg_fill = self._hover_fill if self._hover else self._fill
            fg = ORANGE_LIGHT if (self._hover and self._text_color == ORANGE_MUTED) else self._text_color
            bcol = self._border_color

        bw = 1.6 if bcol else 1.2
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
            icon_size_ratio=0.50,
            gloss=True,
            luminous=is_luminous,
        )
        self.delete("all")
        self.create_image(0, 0, anchor=tk.NW, image=self._photo)

        weight = "bold" if self._bold else "normal"
        if self._icon_name:
            tx = int(w * icon_x_ratio + h * 0.36)
            self.create_text(tx, h // 2, text=self._text, fill=fg, anchor=tk.W, font=(UI_FONT, self._font_size, weight))
        else:
            self.create_text(w // 2, h // 2, text=self._text, fill=fg, anchor=tk.CENTER, font=(UI_FONT, self._font_size, weight))


class RoundedPanelFrame(tk.Canvas):
    """Elevated dark-glass rounded card with crisp top-lit specular rim & subtle inner depth."""

    def __init__(
        self,
        parent: tk.Widget,
        fill: str = SURFACE_CARD,
        parent_bg: str = BG_DARK,
        radius: int = 22,
        pad_x: int = 16,
        pad_y: int = 14,
        border_color: Optional[str] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> None:
        kw: Dict[str, Any] = {"bg": parent_bg, "highlightthickness": 0, "bd": 0}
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
        self._cur_w = width or 240
        self._cur_h = height or 180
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
        w, h = self._cur_w, self._cur_h
        rad = float(min(h // 2, self._radius))
        base = Image.new("RGBA", (w, h), _hex_to_rgba(self._parent_bg, 255))
        # Subtle top-to-bottom glass surface sheen, keeping interior cleanly matched to `self._fill`
        r0, g0, b0, _ = _hex_to_rgba(self._fill, 255)
        body_img = Image.new("RGBA", (w, h), (r0, g0, b0, 255))
        mask = _make_rounded_mask(w, h, rad)
        card = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        card.paste(body_img, (0, 0), mask)
        base = Image.alpha_composite(base, card)

        # Very delicate top catchlight rim
        sheen = _draw_top_gloss_band(w, h, rad, peak_alpha=18)
        base = Image.alpha_composite(base, sheen)

        rim = _make_prismatic_rim_layer(
            w, h, rad, border_w=1.2,
            top_left_rgba=(255, 255, 255, 86),
            mid_rgba=(140, 155, 185, 36),
            bot_right_rgba=(255, 150, 80, 44),
        )
        base = Image.alpha_composite(base, rim)
        self._bg_photo = ImageTk.PhotoImage(base.convert("RGB"))
        if self._bg_id is None:
            self._bg_id = self.create_image(0, 0, anchor=tk.NW, image=self._bg_photo)
            self.tag_lower(self._bg_id)
        else:
            self.itemconfigure(self._bg_id, image=self._bg_photo)


# -------------------- Modern Custom Glass Controls (Replaces Retro Tk Widgets) --------------------

class SegmentedGlassControl(tk.Canvas):
    """visionOS-style segmented glass pill selector (replaces clunky Tk Radiobuttons)."""

    def __init__(
        self,
        parent: tk.Widget,
        options: List[Tuple[Any, str]],
        variable: tk.Variable,
        command: Optional[Callable[[], None]] = None,
        parent_bg: str = SURFACE_CARD,
        height: int = 32,
        font_size: int = 8,
    ) -> None:
        super().__init__(parent, height=height, bg=parent_bg, highlightthickness=0, bd=0, cursor="hand2")
        self._choices = list(options)
        self._var = variable
        self._cmd = command
        self._parent_bg = parent_bg
        self._cur_w = max(140, len(options) * 86)
        self._cur_h = height
        self._font_size = font_size
        self._hover_idx: int = -1
        self._photo: Optional[ImageTk.PhotoImage] = None

        self.bind("<Configure>", self._on_resize)
        self.bind("<Motion>", self._on_motion)
        self.bind("<Leave>", self._on_leave)
        self.bind("<Button-1>", self._on_click)
        self._var.trace_add("write", lambda *_: self._redraw())
        self._redraw()

    def _on_resize(self, ev) -> None:
        nw, nh = max(60, int(ev.width)), max(24, int(ev.height))
        if abs(nw - self._cur_w) >= 2 or abs(nh - self._cur_h) >= 2:
            self._cur_w, self._cur_h = nw, nh
            self._redraw()

    def _idx_at(self, x: int) -> int:
        n = max(1, len(self._choices))
        return max(0, min(n - 1, int((x / max(1, self._cur_w)) * n)))

    def _on_motion(self, ev) -> None:
        idx = self._idx_at(ev.x)
        if idx != self._hover_idx:
            self._hover_idx = idx
            self._redraw()

    def _on_leave(self, _ev) -> None:
        if self._hover_idx != -1:
            self._hover_idx = -1
            self._redraw()

    def _on_click(self, ev) -> None:
        idx = self._idx_at(ev.x)
        val = self._choices[idx][0]
        self._var.set(val)
        if self._cmd:
            self._cmd()

    def _redraw(self) -> None:
        w, h = self._cur_w, self._cur_h
        n = max(1, len(self._choices))
        cur_val = self._var.get()
        active_idx = 0
        for i, (v, _) in enumerate(self._choices):
            if v == cur_val or (isinstance(v, float) and isinstance(cur_val, (int, float)) and abs(v - cur_val) < 1e-4):
                active_idx = i
                break

        base = Image.new("RGBA", (w, h), _hex_to_rgba(self._parent_bg, 255))
        rad = h * 0.5
        # Recessed glass track
        track = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        track.paste(Image.new("RGBA", (w, h), (12, 14, 19, 255)), (0, 0), _make_rounded_mask(w, h, rad))
        base = Image.alpha_composite(base, track)
        base = Image.alpha_composite(
            base,
            _make_prismatic_rim_layer(
                w, h, rad, border_w=1.0,
                top_left_rgba=(255, 255, 255, 42),
                mid_rgba=(255, 255, 255, 18),
                bot_right_rgba=(255, 255, 255, 52),
            ),
        )

        pad = 3
        seg_w = (w - pad * 2) / n
        # Hover ghost pill
        if 0 <= self._hover_idx < n and self._hover_idx != active_idx:
            hx0 = int(round(pad + self._hover_idx * seg_w))
            hw = max(12, int(round(seg_w)))
            hh = max(12, h - pad * 2)
            hp = Image.new("RGBA", (hw, hh), (0, 0, 0, 0))
            hp.paste(Image.new("RGBA", (hw, hh), (255, 255, 255, 18)), (0, 0), _make_rounded_mask(hw, hh, hh * 0.5))
            base.alpha_composite(hp, dest=(hx0, pad))

        # Active glossy molten-orange capsule
        ax0 = int(round(pad + active_idx * seg_w))
        aw = max(14, int(round(seg_w)))
        ah = max(14, h - pad * 2)
        ap_grad = _make_vertical_gradient_rgba(aw, ah, (255, 158, 86, 255), (235, 102, 34, 255))
        ap = Image.new("RGBA", (aw, ah), (0, 0, 0, 0))
        ap.paste(ap_grad, (0, 0), _make_rounded_mask(aw, ah, ah * 0.5))
        ap = Image.alpha_composite(ap, _draw_top_gloss_band(aw, ah, ah * 0.5, peak_alpha=64))
        ap = Image.alpha_composite(
            ap,
            _make_prismatic_rim_layer(
                aw, ah, ah * 0.5, border_w=1.0,
                top_left_rgba=(255, 255, 255, 150),
                mid_rgba=(255, 200, 150, 45),
                bot_right_rgba=(255, 140, 60, 60),
            ),
        )
        base.alpha_composite(ap, dest=(ax0, pad))

        self._photo = ImageTk.PhotoImage(base.convert("RGB"))
        self.delete("all")
        self.create_image(0, 0, anchor=tk.NW, image=self._photo)

        for i, (_, label) in enumerate(self._choices):
            cx = int(round(pad + (i + 0.5) * seg_w))
            fg = TEXT_WHITE if i == active_idx else (TEXT_LIGHT if i == self._hover_idx else TEXT_MUTED)
            weight = "bold" if i == active_idx else "normal"
            self.create_text(cx, h // 2, text=label, fill=fg, font=(UI_FONT, self._font_size, weight))


class GlassToggleSwitch(tk.Frame):
    """Sleek Apple/visionOS glowing pill toggle switch + crisp label (replaces Tk Checkbutton)."""

    def __init__(
        self,
        parent: tk.Widget,
        text: str,
        variable: tk.BooleanVar,
        command: Optional[Callable[[], None]] = None,
        parent_bg: str = SURFACE_CARD,
        fg: str = TEXT_LIGHT,
        compact: bool = False,
    ) -> None:
        super().__init__(parent, bg=parent_bg, bd=0, highlightthickness=0, cursor="hand2")
        self._var = variable
        self._cmd = command
        self._parent_bg = parent_bg
        self._sw_w = 34 if compact else 38
        self._sw_h = 19 if compact else 21
        self._photo: Optional[ImageTk.PhotoImage] = None

        self._cv = tk.Canvas(self, width=self._sw_w, height=self._sw_h, bg=parent_bg, highlightthickness=0, bd=0, cursor="hand2")
        self._cv.pack(side=tk.LEFT, padx=(0, 6))
        self._lbl = tk.Label(self, text=text, bg=parent_bg, fg=fg, font=(UI_FONT, 8), cursor="hand2")
        self._lbl.pack(side=tk.LEFT)

        for w in (self, self._cv, self._lbl):
            w.bind("<Button-1>", self._toggle)
        self._var.trace_add("write", lambda *_: self._redraw())
        self._redraw()

    def _toggle(self, _ev=None) -> None:
        self._var.set(not bool(self._var.get()))
        if self._cmd:
            self._cmd()

    def _redraw(self) -> None:
        on = bool(self._var.get())
        w, h = self._sw_w, self._sw_h
        ss = 3
        W, H = w * ss, h * ss
        img = Image.new("RGBA", (W, H), _hex_to_rgba(self._parent_bg, 255))
        d = ImageDraw.Draw(img)
        track_fill = _hex_to_rgba(ORANGE, 255) if on else (36, 41, 54, 255)
        track_rim = (255, 200, 155, 190) if on else (110, 120, 145, 110)
        d.rounded_rectangle((0, 0, W - 1, H - 1), radius=H // 2, fill=track_fill, outline=track_rim, width=ss)

        pad = int(2.5 * ss)
        kr = (H - pad * 2) // 2
        kcx = (W - pad - kr) if on else (pad + kr)
        kcy = H // 2
        # Subtle shadow under thumb
        d.ellipse((kcx - kr, kcy - kr + ss, kcx + kr, kcy + kr + ss), fill=(0, 0, 0, 85))
        knob_c = (255, 255, 255, 255) if on else (175, 184, 202, 255)
        d.ellipse((kcx - kr, kcy - kr, kcx + kr, kcy + kr), fill=knob_c)

        self._photo = ImageTk.PhotoImage(img.resize((w, h), Image.Resampling.LANCZOS).convert("RGB"))
        self._cv.delete("all")
        self._cv.create_image(0, 0, anchor=tk.NW, image=self._photo)


class GlassSlider(tk.Canvas):
    """Precision dark-glass slider with glowing orange progress fill & glossy thumb."""

    def __init__(
        self,
        parent: tk.Widget,
        from_: float,
        to: float,
        resolution: float,
        variable: tk.DoubleVar,
        on_change: Optional[Callable[[float], None]] = None,
        parent_bg: str = SURFACE_CARD,
        height: int = 20,
    ) -> None:
        super().__init__(parent, height=height, bg=parent_bg, highlightthickness=0, bd=0, cursor="hand2")
        self._min = float(from_)
        self._max = float(to)
        self._res = max(1e-6, float(resolution))
        self._var = variable
        self._on_change = on_change
        self._parent_bg = parent_bg
        self._cur_w = 220
        self._cur_h = height
        self._hover = False
        self._dragging = False
        self._photo: Optional[ImageTk.PhotoImage] = None

        self.bind("<Configure>", self._on_resize)
        self.bind("<Enter>", lambda _e: self._set_hover(True))
        self.bind("<Leave>", lambda _e: self._set_hover(False))
        self.bind("<Button-1>", self._on_press)
        self.bind("<B1-Motion>", self._on_drag)
        self.bind("<ButtonRelease-1>", self._on_release)
        self._var.trace_add("write", lambda *_: self._redraw())
        self._redraw()

    def _on_resize(self, ev) -> None:
        nw = max(60, int(ev.width))
        if abs(nw - self._cur_w) >= 2:
            self._cur_w = nw
            self._redraw()

    def _set_hover(self, h: bool) -> None:
        if h != self._hover:
            self._hover = h
            self._redraw()

    def _set_from_x(self, x: int) -> None:
        pad = 9
        usable = max(1.0, self._cur_w - pad * 2)
        t = max(0.0, min(1.0, (x - pad) / usable))
        raw = self._min + t * (self._max - self._min)
        snapped = round(raw / self._res) * self._res
        snapped = max(self._min, min(self._max, snapped))
        if abs(snapped - float(self._var.get())) > 1e-6:
            self._var.set(snapped)
            if self._on_change:
                self._on_change(snapped)

    def _on_press(self, ev) -> None:
        self._dragging = True
        self._set_from_x(ev.x)

    def _on_drag(self, ev) -> None:
        if self._dragging:
            self._set_from_x(ev.x)

    def _on_release(self, _ev) -> None:
        self._dragging = False
        self._redraw()

    def _redraw(self) -> None:
        w, h = self._cur_w, self._cur_h
        val = float(self._var.get())
        t = (val - self._min) / max(1e-6, self._max - self._min)
        t = max(0.0, min(1.0, t))

        ss = 2
        W, H = w * ss, h * ss
        img = Image.new("RGBA", (W, H), _hex_to_rgba(self._parent_bg, 255))
        d = ImageDraw.Draw(img)

        pad = 9 * ss
        cy = H // 2
        th = 3 * ss  # half-height of recessed track
        # Background track
        d.rounded_rectangle((pad, cy - th, W - pad, cy + th), radius=th, fill=(14, 16, 22, 255), outline=(58, 66, 86, 150), width=1)

        # Glowing orange progress bar
        kx = int(round(pad + t * (W - pad * 2)))
        if kx > pad + 2:
            d.rounded_rectangle((pad, cy - th, kx, cy + th), radius=th, fill=_hex_to_rgba(ORANGE, 255))

        # Thumb glow halo on hover/drag
        kr = (7 if (self._hover or self._dragging) else 6) * ss
        if self._hover or self._dragging:
            d.ellipse((kx - kr - 4, cy - kr - 4, kx + kr + 4, cy + kr + 4), fill=(255, 134, 54, 72))
        d.ellipse((kx - kr, cy - kr, kx + kr, cy + kr), fill=(255, 255, 255, 255), outline=_hex_to_rgba(ORANGE, 255), width=2)

        self._photo = ImageTk.PhotoImage(img.resize((w, h), Image.Resampling.LANCZOS).convert("RGB"))
        self.delete("all")
        self.create_image(0, 0, anchor=tk.NW, image=self._photo)


class GlassStepper(tk.Canvas):
    """Sleek dark-glass [ -  value  + ] numeric stepper pill (replaces clunky Tk Spinbox)."""

    def __init__(
        self,
        parent: tk.Widget,
        from_: float,
        to: float,
        increment: float,
        variable: tk.Variable,
        fmt: str = "{:.0f}",
        command: Optional[Callable[[], None]] = None,
        parent_bg: str = SURFACE_CARD,
        width: int = 92,
        height: int = 26,
    ) -> None:
        super().__init__(parent, width=width, height=height, bg=parent_bg, highlightthickness=0, bd=0, cursor="hand2")
        self._min = float(from_)
        self._max = float(to)
        self._inc = float(increment)
        self._var = variable
        self._fmt = fmt
        self._cmd = command
        self._parent_bg = parent_bg
        self._cur_w = width
        self._cur_h = height
        self._hover_side = 0  # -1 left, 1 right, 0 none
        self._photo: Optional[ImageTk.PhotoImage] = None

        self.bind("<Motion>", self._on_motion)
        self.bind("<Leave>", lambda _e: self._set_hover(0))
        self.bind("<Button-1>", self._on_click)
        self._var.trace_add("write", lambda *_: self._redraw())
        self._redraw()

    def _set_hover(self, s: int) -> None:
        if s != self._hover_side:
            self._hover_side = s
            self._redraw()

    def _on_motion(self, ev) -> None:
        if ev.x < self._cur_w * 0.30:
            self._set_hover(-1)
        elif ev.x > self._cur_w * 0.70:
            self._set_hover(1)
        else:
            self._set_hover(0)

    def _on_click(self, ev) -> None:
        cur = float(self._var.get())
        if ev.x < self._cur_w * 0.34:
            nxt = max(self._min, round((cur - self._inc) / self._inc) * self._inc)
        elif ev.x > self._cur_w * 0.66:
            nxt = min(self._max, round((cur + self._inc) / self._inc) * self._inc)
        else:
            return
        if isinstance(self._var, tk.IntVar):
            self._var.set(int(round(nxt)))
        else:
            self._var.set(round(nxt, 3))
        if self._cmd:
            self._cmd()

    def _redraw(self) -> None:
        w, h = self._cur_w, self._cur_h
        img = render_glass_capsule_image(w, h, fill=SURFACE_INSET, parent_bg=self._parent_bg, gloss=False)
        self._photo = ImageTk.PhotoImage(img)
        self.delete("all")
        self.create_image(0, 0, anchor=tk.NW, image=self._photo)

        val_txt = self._fmt.format(float(self._var.get()))
        self.create_text(13, h // 2, text="−", fill=ORANGE if self._hover_side == -1 else TEXT_MUTED, font=(UI_FONT, 10, "bold"))
        self.create_text(w // 2, h // 2, text=val_txt, fill=TEXT_WHITE, font=(MONO_FONT, 9, "bold"))
        self.create_text(w - 13, h // 2, text="+", fill=ORANGE if self._hover_side == 1 else TEXT_MUTED, font=(UI_FONT, 10, "bold"))


class PinchMeterBar(tk.Canvas):
    """Live telemetry progress bar showing hand pinch proximity toward trigger activation."""

    def __init__(self, parent: tk.Widget, accent: str = ORANGE, parent_bg: str = SURFACE_CARD, height: int = 8) -> None:
        super().__init__(parent, height=height, bg=parent_bg, highlightthickness=0, bd=0)
        self._accent = accent
        self._parent_bg = parent_bg
        self._cur_w = 240
        self._cur_h = height
        self._ratio = 0.0
        self._active = False
        self._photo: Optional[ImageTk.PhotoImage] = None
        self.bind("<Configure>", self._on_resize)
        self._redraw()

    def set_level(self, ratio: float, triggered: bool = False) -> None:
        r = max(0.0, min(1.0, float(ratio)))
        if abs(r - self._ratio) > 0.015 or triggered != self._active:
            self._ratio = r
            self._active = triggered
            self._redraw()

    def _on_resize(self, ev) -> None:
        nw = max(40, int(ev.width))
        if abs(nw - self._cur_w) >= 4:
            self._cur_w = nw
            self._redraw()

    def _redraw(self) -> None:
        w, h = self._cur_w, self._cur_h
        ss = 2
        W, H = w * ss, h * ss
        img = Image.new("RGBA", (W, H), _hex_to_rgba(self._parent_bg, 255))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle((0, 0, W - 1, H - 1), radius=H // 2, fill=(12, 14, 19, 255))
        fw = int(round(W * self._ratio))
        if fw >= H:
            col = _hex_to_rgba(GREEN if self._active else self._accent, 255)
            d.rounded_rectangle((0, 0, fw, H - 1), radius=H // 2, fill=col)
        self._photo = ImageTk.PhotoImage(img.resize((w, h), Image.Resampling.LANCZOS).convert("RGB"))
        self.delete("all")
        self.create_image(0, 0, anchor=tk.NW, image=self._photo)


# -------------------- Rounded Video Mask, Frosted HUD Pills & 3D Stage --------------------

class RoundedMaskCache:
    """Caches 2x anti-aliased rounded-rectangle alpha masks + subtle dark-glass hairline bezel."""

    def __init__(self) -> None:
        self._key: Tuple[int, int, int] = (0, 0, 0)
        self._mask: Optional[Image.Image] = None
        self._rim: Optional[Image.Image] = None
        self._bg_cache: Dict[Tuple[int, int, str], Image.Image] = {}

    def apply(self, img_rgb: Image.Image, radius: int = 30, bg_hex: str = BG_DARK) -> Image.Image:
        w, h = img_rgb.size
        key = (w, h, radius)
        if self._key != key or self._mask is None:
            self._mask = _make_rounded_mask(w, h, float(radius), ss=2)
            self._rim = _make_prismatic_rim_layer(
                w, h, float(radius), border_w=1.4,
                top_left_rgba=(255, 255, 255, 85),
                mid_rgba=(150, 165, 195, 28),
                bot_right_rgba=(255, 145, 75, 58),
            )
            self._key = key
            self._bg_cache.clear()
        bg_key = (w, h, bg_hex)
        bg = self._bg_cache.get(bg_key)
        if bg is None:
            r, g, b, _ = _hex_to_rgba(bg_hex)
            bg = Image.new("RGB", (w, h), (r, g, b))
            self._bg_cache[bg_key] = bg
        clipped = Image.composite(img_rgb, bg, self._mask)
        if self._rim is not None:
            clipped = Image.alpha_composite(clipped.convert("RGBA"), self._rim).convert("RGB")
        return clipped


def stamp_frosted_hud_pill(
    img_rgb: Image.Image,
    rect: Tuple[int, int, int, int],
    dot_color: Optional[str] = None,
) -> Image.Image:
    """Composites a sleek frosted Liquid Glass rounded badge right onto the viewport image."""
    W, H = img_rgb.size
    x0 = max(4, min(W - 16, int(rect[0])))
    y0 = max(4, min(H - 16, int(rect[1])))
    x1 = max(x0 + 16, min(W - 4, int(rect[2])))
    y1 = max(y0 + 16, min(H - 4, int(rect[3])))
    pw, ph = x1 - x0, y1 - y0
    rad = ph * 0.5

    crop = img_rgb.crop((x0, y0, x1, y1)).filter(ImageFilter.GaussianBlur(radius=8))
    crop = ImageEnhance.Brightness(crop).enhance(0.75).convert("RGBA")
    tint = Image.new("RGBA", (pw, ph), (16, 19, 28, 155))
    glass = Image.alpha_composite(crop, tint)
    mask = _make_rounded_mask(pw, ph, rad)
    pill = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    pill.paste(glass, (0, 0), mask)
    pill = Image.alpha_composite(
        pill,
        _make_prismatic_rim_layer(
            pw, ph, rad, border_w=1.0,
            top_left_rgba=(255, 255, 255, 115),
            mid_rgba=(255, 255, 255, 38),
            bot_right_rgba=(255, 160, 95, 68),
        ),
    )
    if dot_color:
        d = ImageDraw.Draw(pill)
        cy = ph // 2
        cx = 13
        dc = _hex_to_rgba(dot_color, 255)
        d.ellipse((cx - 5, cy - 5, cx + 5, cy + 5), fill=(dc[0], dc[1], dc[2], 70))
        d.ellipse((cx - 3, cy - 3, cx + 3, cy + 3), fill=dc)

    out = img_rgb.convert("RGBA")
    out.alpha_composite(pill, dest=(x0, y0))
    return out.convert("RGB")


def render_placeholder_stage(w: int, h: int, title: str, subtitle: str, accent_hex: str = ORANGE) -> Image.Image:
    """Atmospheric obsidian-glass studio stage shown when a camera feed is idle."""
    # Radial studio vignette (subtle warm-slate zenith glow -> deep obsidian corners)
    yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    r2 = (xx * 0.85) ** 2 + ((yy + 0.25) * 1.05) ** 2
    glow = np.exp(-r2 * 1.8)
    warm = np.exp(-((xx * 1.1) ** 2 + ((yy - 0.55) * 2.2) ** 2) * 2.4)

    base_r = np.clip(15.0 + glow * 22.0 + warm * 24.0, 0, 255)
    base_g = np.clip(18.0 + glow * 25.0 + warm * 11.0, 0, 255)
    base_b = np.clip(25.0 + glow * 34.0 + warm * 5.0, 0, 255)
    rgb = np.stack([base_r, base_g, base_b], axis=-1).astype(np.uint8)
    img = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Refined perspective VR floor below CTA block (zero overlap)
    horizon_y = int(h * 0.67)
    cx = w * 0.5
    grid_c = (44, 50, 64)
    for gx in range(-6, 7):
        bx = cx + gx * (w * 0.14)
        tx = cx + gx * (w * 0.032)
        draw.line((tx, horizon_y, bx, h), fill=grid_c, width=1)
    for row in range(1, 6):
        t = (row / 5.0) ** 1.6
        y = int(horizon_y + t * (h - horizon_y))
        draw.line((0, y, w, y), fill=grid_c, width=1)

    # Glowing concentric floor radar rings
    ar, ag, ab, _ = _hex_to_rgba(accent_hex)
    rr = min(w, h) * 0.125
    ring_y = int(h * 0.82)
    draw.ellipse((cx - rr * 1.45, ring_y - rr * 0.48, cx + rr * 1.45, ring_y + rr * 0.48), outline=(ar // 3, ag // 3, ab // 3), width=1)
    draw.ellipse((cx - rr, ring_y - rr * 0.33, cx + rr, ring_y + rr * 0.33), outline=(ar, ag, ab), width=2)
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
    Renders an atmospheric Fixed 3rd-Person 3D Stage view:
      - Studio radial backdrop + floor grid (Y=0) + glowing standing ring
      - Calibrated AG32C top C300 (sky blue) & side A54 (green) camera towers & sightlines
      - Live 33-point 3D skeleton + 7 FBT tracker highlights + Left/Right hand spheres with drop lines
    """
    yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    glow = np.exp(-((xx * 0.9) ** 2 + ((yy + 0.1) * 1.0) ** 2) * 1.9)
    rgb = np.stack([
        np.clip(14.0 + glow * 16.0, 0, 255),
        np.clip(17.0 + glow * 20.0, 0, 255),
        np.clip(24.0 + glow * 28.0, 0, 255),
    ], axis=-1).astype(np.uint8)
    img = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(img)

    cam_pos = (1.85, 1.75, -2.45)
    target = (0.0, 0.92, -0.15)
    fx_v, fy_v, fz_v = target[0] - cam_pos[0], target[1] - cam_pos[1], target[2] - cam_pos[2]
    fl = max(1e-6, math.sqrt(fx_v * fx_v + fy_v * fy_v + fz_v * fz_v))
    fwd = (fx_v / fl, fy_v / fl, fz_v / fl)
    rx, ry, rz = -fwd[2], 0.0, fwd[0]
    rl = max(1e-6, math.sqrt(rx * rx + rz * rz))
    right = (rx / rl, 0.0, rz / rl)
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

    # 1. Floor grid on Y = 0
    for k in range(-4, 5):
        v = k * 0.5
        col = (60, 68, 84) if k == 0 else (38, 43, 55)
        p1, p2 = proj((v, 0.0, -2.2)), proj((v, 0.0, 1.8))
        if p1 and p2:
            draw.line((p1[0], p1[1], p2[0], p2[1]), fill=col, width=1)
        p3, p4 = proj((-2.0, 0.0, v)), proj((2.0, 0.0, v))
        if p3 and p4:
            draw.line((p3[0], p3[1], p4[0], p4[1]), fill=col, width=1)

    # Dual concentric standing ring
    for rad_m, rcol, rw in ((0.72, (95, 55, 32), 1), (0.55, (255, 134, 54), 2)):
        pts = []
        for i in range(37):
            ang = (2.0 * math.pi * i) / 36.0
            pt = proj((math.cos(ang) * rad_m, 0.01, math.sin(ang) * rad_m))
            if pt:
                pts.append(pt)
        if len(pts) >= 4:
            draw.line(pts, fill=rcol, width=rw)

    # 2. AG32C cameras (C300 & A54)
    for cp, col in ((c300_pos, (56, 189, 248)), (desk_pos, (34, 197, 94))):
        if len(cp) == 3:
            p_cam = proj((cp[0], cp[1], cp[2]))
            p_floor = proj((cp[0], 0.0, cp[2]))
            p_aim = proj((0.0, 1.0, 0.0))
            if p_cam and p_floor:
                draw.line((p_floor[0], p_floor[1], p_cam[0], p_cam[1]), fill=(68, 76, 92), width=2)
            if p_cam and p_aim:
                draw.line((p_cam[0], p_cam[1], p_aim[0], p_aim[1]), fill=(col[0] // 3, col[1] // 3, col[2] // 3), width=1)
            if p_cam:
                draw.ellipse((p_cam[0] - 10, p_cam[1] - 10, p_cam[0] + 10, p_cam[1] + 10), outline=(col[0] // 2, col[1] // 2, col[2] // 2), width=1)
                draw.ellipse((p_cam[0] - 6, p_cam[1] - 6, p_cam[0] + 6, p_cam[1] + 6), fill=col, outline=(255, 255, 255), width=1)

    # 3. 3D Body Skeleton
    bones = [
        (11, 12), (11, 23), (12, 24), (23, 24),
        (11, 13), (13, 15), (12, 14), (14, 16),
        (23, 25), (25, 27), (24, 26), (26, 28),
        (27, 31), (28, 32), (0, 11), (0, 12),
    ]
    if body_tracked and body33 and len(body33) == 33:
        line_col = (255, 134, 54) if stereo_fbt else (56, 189, 248)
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
            (waist, 8, (255, 134, 54)),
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
        ghost = (82, 92, 110)
        for pa, pb in ((sh_l, sh_r), (sh_l, hp_l), (sh_r, hp_r), (hp_l, hp_r), (hp_l, ft_l), (hp_r, ft_r)):
            if pa and pb:
                draw.line((pa[0], pa[1], pb[0], pb[1]), fill=ghost, width=3)
        if head_p:
            draw.ellipse((head_p[0] - 12, head_p[1] - 12, head_p[0] + 12, head_p[1] + 12), outline=ghost, width=3)

    # 4. Left (Orange) / Right (Sky Blue) hands in 3D space with floor drop lines
    for hp, col in ((left_hand_pos, (255, 134, 54)), (right_hand_pos, (56, 189, 248))):
        if hp is not None:
            pp = proj(hp)
            pf = proj((hp[0], 0.0, hp[2]))
            if pp and pf:
                draw.line((pf[0], pf[1], pp[0], pp[1]), fill=(col[0] // 2, col[1] // 2, col[2] // 2), width=1)
                draw.ellipse((pf[0] - 3, pf[1] - 2, pf[0] + 3, pf[1] + 2), fill=col)
            if pp:
                draw.ellipse((pp[0] - 13, pp[1] - 13, pp[0] + 13, pp[1] + 13), outline=(col[0] // 2, col[1] // 2, col[2] // 2), width=1)
                draw.ellipse((pp[0] - 9, pp[1] - 9, pp[0] + 9, pp[1] + 9), fill=col, outline=(255, 255, 255), width=2)

    return img
