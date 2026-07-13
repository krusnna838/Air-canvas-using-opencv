"""
Whiteboard.py — Air Canvas Pro
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
New in this version:
  • Smooth Catmull-Rom pencil strokes
  • Spray brush with soft-falloff density
  • Calligraphy flat-nib brush
  • Text tool  (type on canvas with keyboard)
  • Diamond / Star / Heart shapes
  • Pentagon & Hexagon regular-polygon helpers
  • Rounded-rectangle option for Rect tool (hold Shift-equivalent)
  • Color history strip (last 8 used colors)
  • Two-row tool buttons with glow on active
  • Live thickness preview dot in toolbar
  • Opacity control stored per stroke (alpha blending)
"""

import cv2
import numpy as np
import math
import random
from collections import deque
import datetime, os
import settings


# ═══════════════════════════════════════════════════════════════
#  Pure geometry helpers
# ═══════════════════════════════════════════════════════════════

def _flood_fill(canvas, x, y, new_color, tolerance=30):
    h, w = canvas.shape[:2]
    if not (0 <= x < w and 0 <= y < h):
        return
    old_c = tuple(int(c) for c in canvas[y, x])
    new_c = tuple(int(c) for c in new_color)
    if old_c == new_c:
        return
    mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(canvas, mask, (x, y), new_c,
                  (tolerance,) * 3, (tolerance,) * 3,
                  cv2.FLOODFILL_FIXED_RANGE)


def _star_points(cx, cy, r_outer, r_inner, n=5):
    pts = []
    for i in range(n * 2):
        r = r_outer if i % 2 == 0 else r_inner
        angle = math.pi * i / n - math.pi / 2
        pts.append([int(cx + r * math.cos(angle)),
                    int(cy + r * math.sin(angle))])
    return np.array(pts, np.int32)


def _regular_poly(cx, cy, r, n, start=-math.pi / 2):
    pts = []
    for i in range(n):
        a = start + 2 * math.pi * i / n
        pts.append([int(cx + r * math.cos(a)),
                    int(cy + r * math.sin(a))])
    return np.array(pts, np.int32)


def _heart_points(cx, cy, size):
    pts = []
    steps = 100
    for i in range(steps + 1):
        t = 2 * math.pi * i / steps
        x = size * 16 * math.sin(t) ** 3
        y = -size * (13 * math.cos(t)
                     - 5  * math.cos(2 * t)
                     - 2  * math.cos(3 * t)
                     - math.cos(4 * t))
        pts.append([int(cx + x), int(cy + y)])
    return np.array(pts, np.int32)


def _catmull_rom_seg(p0, p1, p2, p3, steps=12):
    """Return list of (x,y) points along Catmull-Rom segment p1→p2."""
    out = []
    for i in range(steps + 1):
        t  = i / steps
        t2 = t * t
        t3 = t2 * t
        for axis in (0, 1):
            pass   # computed together below
        x = int(0.5 * ((2 * p1[0])
                        + (-p0[0] + p2[0]) * t
                        + ( 2*p0[0] - 5*p1[0] + 4*p2[0] - p3[0]) * t2
                        + (-p0[0] + 3*p1[0] - 3*p2[0] + p3[0]) * t3))
        y = int(0.5 * ((2 * p1[1])
                        + (-p0[1] + p2[1]) * t
                        + ( 2*p0[1] - 5*p1[1] + 4*p2[1] - p3[1]) * t2
                        + (-p0[1] + 3*p1[1] - 3*p2[1] + p3[1]) * t3))
        out.append((x, y))
    return out


# ═══════════════════════════════════════════════════════════════
#  Toolbar icon renderers
# ═══════════════════════════════════════════════════════════════

def _icon_pencil(f, x, y, w, h, c):
    cv2.line(f, (x+8, y+h-5), (x+w-6, y+6), c, 2, cv2.LINE_AA)
    cv2.circle(f, (x+8, y+h-5), 3, c, -1, cv2.LINE_AA)

def _icon_spray(f, x, y, w, h, c):
    cx, cy = x + w//2, y + h//2
    cv2.circle(f, (cx, cy), h//2 - 4, c, 1, cv2.LINE_AA)
    for dx, dy in [(-3,-3),(3,-4),(-5,2),(4,3),(0,-5),(-2,5),(5,0),(-4,-1)]:
        cv2.circle(f, (cx+dx, cy+dy), 1, c, -1)

def _icon_calligraphy(f, x, y, w, h, c):
    pts = np.array([[x+5, y+h-5], [x+w//2, y+h//2],
                    [x+w-5, y+5]], np.int32)
    cv2.polylines(f, [pts], False, c, 3, cv2.LINE_AA)

def _icon_eraser(f, x, y, w, h, c):
    cv2.rectangle(f, (x+5, y+8), (x+w-5, y+h-8), c, 2)
    cv2.line(f, (x+5, y+h//2), (x+w-5, y+h//2), c, 1)

def _icon_fill(f, x, y, w, h, c):
    r = h//2 - 5
    cv2.circle(f, (x+w//2, y+h//2), r, c, -1, cv2.LINE_AA)
    cv2.circle(f, (x+w//2, y+h//2), r, (0,0,0), 1, cv2.LINE_AA)

def _icon_text(f, x, y, w, h, c):
    cv2.putText(f, "T", (x+w//2-6, y+h-5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.60, c, 2)

def _icon_line(f, x, y, w, h, c):
    cv2.line(f, (x+5, y+h-5), (x+w-5, y+5), c, 2, cv2.LINE_AA)

def _icon_arrow(f, x, y, w, h, c):
    cv2.arrowedLine(f, (x+5, y+h//2), (x+w-5, y+h//2), c, 2,
                    cv2.LINE_AA, tipLength=0.38)

def _icon_rect(f, x, y, w, h, c):
    cv2.rectangle(f, (x+6, y+7), (x+w-6, y+h-7), c, 2)

def _icon_ellipse(f, x, y, w, h, c):
    cv2.ellipse(f, (x+w//2, y+h//2), (w//2-7, h//2-6),
                0, 0, 360, c, 2, cv2.LINE_AA)

def _icon_triangle(f, x, y, w, h, c):
    pts = np.array([[x+w//2, y+5],[x+w-5, y+h-5],[x+5, y+h-5]], np.int32)
    cv2.polylines(f, [pts], True, c, 2, cv2.LINE_AA)

def _icon_diamond(f, x, y, w, h, c):
    pts = np.array([[x+w//2, y+4],[x+w-4, y+h//2],
                    [x+w//2, y+h-4],[x+4, y+h//2]], np.int32)
    cv2.polylines(f, [pts], True, c, 2, cv2.LINE_AA)

def _icon_star(f, x, y, w, h, c):
    cx, cy = x+w//2, y+h//2
    ro = min(w,h)//2 - 3
    ri = ro // 2
    pts = _star_points(cx, cy, ro, ri, 5)
    cv2.polylines(f, [pts], True, c, 1, cv2.LINE_AA)

def _icon_heart(f, x, y, w, h, c):
    cx, cy = x+w//2, y+h//2 + 2
    s = max(1, min(w,h) // 18)
    pts = _heart_points(cx, cy, s)
    cv2.polylines(f, [pts], True, c, 1, cv2.LINE_AA)


_ICONS = {
    "Pencil":      _icon_pencil,
    "Spray":       _icon_spray,
    "Calligraphy": _icon_calligraphy,
    "Eraser":      _icon_eraser,
    "Fill":        _icon_fill,
    "Text":        _icon_text,
    "Line":        _icon_line,
    "Arrow":       _icon_arrow,
    "Rect":        _icon_rect,
    "Ellipse":     _icon_ellipse,
    "Triangle":    _icon_triangle,
    "Diamond":     _icon_diamond,
    "Star":        _icon_star,
    "Heart":       _icon_heart,
}

# Tools that do live start→end preview
_SHAPE_TOOLS = settings.SHAPE_TOOLS


# ═══════════════════════════════════════════════════════════════
#  MS_Whiteboard
# ═══════════════════════════════════════════════════════════════

class MS_Whiteboard:

    def __init__(self):
        # ── Canvas state ──────────────────────────────────────
        self.canvas   = None
        self._preview = None
        self.bg_color = settings.DEFAULT_BG

        self._px, self._py = 0, 0       # prev pencil point
        self._sx, self._sy = 0, 0       # shape start
        self._drawing_shape = False

        # Catmull-Rom point buffer (4 most-recent pencil pts)
        self._cr_buf: deque = deque(maxlen=4)

        # ── User preferences ──────────────────────────────────
        self.color     = settings.DEFAULT_COLOR
        self.thickness = settings.DEFAULT_THICKNESS
        self.tool      = "Pencil"
        self.filled    = False
        self.opacity   = 1.0            # 0.0–1.0 drawing opacity

        # ── Color history (most-recent first) ─────────────────
        self._color_hist: list = []

        # ── Text tool state ───────────────────────────────────
        self.text_buf   = ""            # characters typed
        self.text_pos   = None          # (x, y) where text will render
        self.text_active = False        # True while cursor is placed

        # ── Undo / Redo ───────────────────────────────────────
        self._undo_stack: list = []
        self._redo_stack: list = []
        self._undo = self._undo_stack   # aliases for main.py
        self._redo = self._redo_stack

        # ── UI geometry ───────────────────────────────────────
        self.menu_h = settings.MENU_H
        bw  = settings.TOOL_BTN_W
        bh  = settings.TOOL_BTN_H
        pad = settings.TOOL_PAD
        r1y = settings.TOOL_ROW1_Y
        r2y = settings.TOOL_ROW2_Y

        # Build tool button list  [(x1, y1, bw, bh, label), ...]
        self._tool_btns = []
        for i, lbl in enumerate(settings.TOOLS_ROW1):
            x1 = 10 + i * (bw + pad)
            self._tool_btns.append((x1, r1y, bw, bh, lbl))
        for i, lbl in enumerate(settings.TOOLS_ROW2):
            x1 = 10 + i * (bw + pad)
            self._tool_btns.append((x1, r2y, bw, bh, lbl))

        # Palette origin — starts right of the last row-1 button
        n1 = len(settings.TOOLS_ROW1)
        self._pal_x0 = 10 + n1 * (bw + pad) + 18
        self._pal_y0 = 4
        cw = settings.PAL_CELL_W
        ch = settings.PAL_CELL_H

        # Thickness slider sits below the 3 palette rows
        self._thick_x   = self._pal_x0
        self._thick_y   = self._pal_y0 + 3 * ch + 12
        self._thick_len = len(settings.P_ROW1) * cw

        # Filled toggle checkbox
        self._fill_cx = self._thick_x + self._thick_len + 16
        self._fill_cy = self._pal_y0 + ch

        # Bottom action buttons
        _by = self.menu_h - 30
        self._btn_clear = (10,   _by, 58, 24, "CLEAR")
        self._btn_undo  = (76,   _by, 52, 24, "UNDO")
        self._btn_redo  = (134,  _by, 52, 24, "REDO")
        self._btn_save  = (194,  _by, 52, 24, "SAVE")
        self._btn_bg    = (254,  _by, 52, 24, "BG")

        # Color-history strip Y position
        self._hist_y = self.menu_h - 29

    # ══════════════════════════════════════════════════════════
    #  Canvas init / access
    # ══════════════════════════════════════════════════════════

    def init_canvas(self, frame_shape):
        if self.canvas is None:
            h, w = frame_shape[:2]
            self.canvas           = np.zeros((h, w, 3), np.uint8)
            self.canvas[:]        = self.bg_color
            self._preview         = self.canvas.copy()

    def get_display_canvas(self) -> np.ndarray:
        if self.canvas is None:
            return np.zeros((settings.CAM_HEIGHT, settings.CAM_WIDTH, 3), np.uint8)
        return self.canvas

    # ══════════════════════════════════════════════════════════
    #  Undo / Redo
    # ══════════════════════════════════════════════════════════

    def _push_undo(self, update_preview=True):
        self._undo_stack.append(self.canvas.copy())
        if len(self._undo_stack) > settings.MAX_UNDO:
            self._undo_stack.pop(0)
        self._redo_stack.clear()
        if update_preview:
            self._preview = self.canvas.copy()

    def undo(self):
        if self._undo_stack:
            self._redo_stack.append(self.canvas.copy())
            self.canvas   = self._undo_stack.pop()
            self._preview = self.canvas.copy()

    def redo(self):
        if self._redo_stack:
            self._undo_stack.append(self.canvas.copy())
            self.canvas   = self._redo_stack.pop()
            self._preview = self.canvas.copy()

    # ══════════════════════════════════════════════════════════
    #  Dashboard renderer
    # ══════════════════════════════════════════════════════════

    def draw_ms_dashboard(self, frame):
        H, W = frame.shape[:2]
        mh   = self.menu_h

        # ── Background strip ──────────────────────────────────
        ov = frame[:mh].copy()
        cv2.rectangle(ov, (0, 0), (W, mh), (10, 13, 22), -1)
        # Subtle gradient effect: lighter at top
        cv2.rectangle(ov, (0, 0), (W, mh // 3), (20, 24, 38), -1)
        frame[:mh] = cv2.addWeighted(frame[:mh], 0.05, ov, 0.95, 0)

        # Accent lines
        cv2.line(frame, (0, mh), (W, mh), (50, 120, 200), 2)
        cv2.line(frame, (0, 0),  (W, 0),  (30,  60, 100), 1)

        # ── Tool buttons (2 rows) ─────────────────────────────
        for (x1, y1, bw, bh, label) in self._tool_btns:
            active  = self.tool == label
            # Background
            if active:
                bg_col  = (20, 80, 20)
                bdr_col = (60, 230, 60)
            else:
                bg_col  = (28, 32, 52)
                bdr_col = (55, 62, 95)

            cv2.rectangle(frame, (x1, y1), (x1+bw, y1+bh), bg_col, -1)
            cv2.rectangle(frame, (x1, y1), (x1+bw, y1+bh), bdr_col, 1)

            # Stronger glow on active (double border)
            if active:
                cv2.rectangle(frame, (x1-2, y1-2), (x1+bw+2, y1+bh+2), (40, 180, 40), 1, cv2.LINE_AA)
                # Top accent bar
                cv2.rectangle(frame, (x1, y1), (x1+bw, y1+2), (80, 255, 80), -1)

            # Icon
            ic  = _ICONS.get(label)
            col = (140, 255, 140) if active else (120, 128, 165)
            if ic:
                ic(frame, x1 + 2, y1 + 2, bw - 4, bh // 2, col)

            # Label text
            cv2.putText(frame, label[:8], (x1 + 3, y1 + bh - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.24,
                        (210, 255, 210) if active else (120, 128, 165), 1)

        # ── Color palette (3 rows × 16 cols) ─────────────────
        cw, ch = settings.PAL_CELL_W, settings.PAL_CELL_H
        px0, py0 = self._pal_x0, self._pal_y0
        for ri, row in enumerate([settings.P_ROW1, settings.P_ROW2, settings.P_ROW3]):
            for ci, c in enumerate(row):
                px = px0 + ci * cw
                py = py0 + ri * ch
                cv2.rectangle(frame, (px, py), (px+cw-2, py+ch-2), c, -1)
                # Subtle inner shadow for 3D look
                cv2.line(frame, (px, py+ch-3), (px+cw-3, py+ch-3), (0,0,0), 1)
                cv2.line(frame, (px+cw-3, py), (px+cw-3, py+ch-3), (0,0,0), 1)
                # Active color highlight — bright white border
                if c == self.color:
                    cv2.rectangle(frame, (px-2, py-2),
                                  (px+cw, py+ch), (255, 255, 255), 2)
                    cv2.rectangle(frame, (px-1, py-1),
                                  (px+cw-1, py+ch-1), (0, 200, 255), 1)

        # ── Thickness slider ──────────────────────────────────
        tx, ty = self._thick_x, self._thick_y
        tl      = self._thick_len
        # Track background
        cv2.rectangle(frame, (tx, ty-4), (tx+tl, ty+4), (35, 38, 58), -1)
        cv2.rectangle(frame, (tx, ty-4), (tx+tl, ty+4), (70, 80, 115), 1)

        # Filled track — colored in active brush color
        pct  = (self.thickness - 1) / 28.0
        fill_w = int(tl * pct)
        if fill_w > 0:
            br = tuple(int(v) for v in self.color)
            # Gradient-like: darker at left, brighter at right
            cv2.rectangle(frame, (tx, ty-3), (tx+fill_w, ty+3), br, -1)

        # Thumb knob — larger, with glow ring
        kx = tx + fill_w
        cv2.circle(frame, (kx, ty), 9, (170, 185, 230), -1)
        cv2.circle(frame, (kx, ty), 9, tuple(int(v) for v in self.color), 2)
        cv2.circle(frame, (kx, ty), 5, (220, 228, 255), -1)
        cv2.putText(frame, f"Brush:{self.thickness}px",
                    (tx, ty - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.30,
                    (130, 150, 200), 1)

        # Live preview dot — with outer ring
        pr = max(3, min(22, self.thickness))
        cx_dot = tx + tl + 28
        cv2.circle(frame, (cx_dot, ty), pr + 3, (60, 70, 110), -1)
        cv2.circle(frame, (cx_dot, ty), pr,
                   tuple(int(v) for v in self.color), -1)
        cv2.circle(frame, (cx_dot, ty), pr + 3, (130, 150, 200), 1, cv2.LINE_AA)

        # ── Filled checkbox ───────────────────────────────────
        fx, fy = self._fill_cx, self._fill_cy
        fbox_color = (55, 200, 55) if self.filled else (60, 65, 95)
        cv2.rectangle(frame, (fx, fy), (fx+16, fy+16), fbox_color, -1)
        cv2.rectangle(frame, (fx, fy), (fx+16, fy+16), (120, 130, 170), 1)
        if self.filled:
            cv2.putText(frame, "✓", (fx+2, fy+13),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255,255,255), 1)
        cv2.putText(frame, "Fill", (fx+20, fy+12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, (140, 150, 190), 1)

        # ── Opacity indicator ─────────────────────────────────
        ox = fx
        oy = fy + 20
        cv2.putText(frame, f"Opacity:{int(self.opacity*100)}%",
                    (ox, oy + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.28, (130, 140, 180), 1)

        # ── Bottom action buttons ─────────────────────────────
        BTN_COLORS = {
            "CLEAR": (60, 30, 30),
            "UNDO":  (30, 50, 80),
            "REDO":  (30, 50, 80),
            "SAVE":  (20, 60, 30),
            "BG":    (50, 40, 60),
        }
        BTN_BORDER = {
            "CLEAR": (80, 50, 200),
            "UNDO":  (80, 150, 230),
            "REDO":  (80, 200, 160),
            "SAVE":  (60, 200, 80),
            "BG":    (160, 100, 210),
        }
        for (bx, by_, bw2, bh2, lbl) in [self._btn_clear, self._btn_undo,
                                          self._btn_redo, self._btn_save, self._btn_bg]:
            bg  = BTN_COLORS.get(lbl, (38, 42, 62))
            bdr = BTN_BORDER.get(lbl, (75, 82, 120))
            cv2.rectangle(frame, (bx, by_), (bx+bw2, by_+bh2), bg, -1)
            cv2.rectangle(frame, (bx, by_), (bx+bw2, by_+bh2), bdr, 1)
            cv2.putText(frame, lbl, (bx+4, by_+bh2-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.27, (200, 215, 240), 1)

        # BG indicator text beside BG button
        bg_lbl = "WHITE" if self.bg_color == settings.C_WHITE else "BLACK"
        cv2.putText(frame, bg_lbl,
                    (self._btn_bg[0] + self._btn_bg[2] + 6, self._btn_bg[1] + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.26, (110, 120, 160), 1)

        # ── Color history strip ───────────────────────────────
        hx = 320
        cv2.putText(frame, "History:", (hx, self._hist_y + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.27, (100, 110, 150), 1)
        for i, hc in enumerate(self._color_hist[:settings.COLOR_HISTORY_MAX]):
            sx = hx + 55 + i * (ch + 2)
            cv2.rectangle(frame, (sx, self._hist_y + 2),
                          (sx+ch, self._hist_y + ch + 2), hc, -1)
            cv2.rectangle(frame, (sx, self._hist_y + 2),
                          (sx+ch, self._hist_y + ch + 2), (90, 100, 140), 1)

        # ── Text mode indicator ───────────────────────────────
        if self.tool == "Text":
            tinfo = f"TEXT: [{self.text_buf}]  Click canvas to place  |  Enter=commit  Esc=cancel"
            cv2.rectangle(frame, (0, mh - 14), (W, mh), (40, 12, 12), -1)
            cv2.putText(frame, tinfo, (8, mh - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 160, 100), 1)

        return frame

    # ══════════════════════════════════════════════════════════
    #  Main drawing processor  (called every frame)
    # ══════════════════════════════════════════════════════════

    def process_drawing(self, x, y, is_clicked):
        if self.canvas is None:
            return "no_canvas"

        # ══ A. Toolbar interaction (click inside menu area) ══
        if is_clicked and y < self.menu_h:

            # Tool buttons
            for (x1, y1, bw, bh, label) in self._tool_btns:
                if x1 <= x <= x1+bw and y1 <= y <= y1+bh:
                    self.tool = label
                    self.reset_prev()
                    return f"Tool:{label}"

            # Bottom buttons
            for btn in [self._btn_clear, self._btn_undo,
                        self._btn_redo, self._btn_save, self._btn_bg]:
                bx, by_, bw2, bh2, lbl = btn
                if bx <= x <= bx+bw2 and by_ <= y <= by_+bh2:
                    if lbl == "CLEAR":
                        self._push_undo()
                        self.clear_board()
                    elif lbl == "UNDO":
                        self.undo()
                    elif lbl == "REDO":
                        self.redo()
                    elif lbl == "SAVE":
                        self.save_canvas()
                    elif lbl == "BG":
                        self._push_undo()
                        self.bg_color = (settings.C_BLACK
                                         if self.bg_color == settings.C_WHITE
                                         else settings.C_WHITE)
                        self.canvas[:] = self.bg_color
                        self._preview  = self.canvas.copy()
                    return lbl

            # Filled checkbox
            fx, fy = self._fill_cx, self._fill_cy
            if fx <= x <= fx+16 and fy <= y <= fy+16:
                self.filled = not self.filled
                return f"Filled:{self.filled}"

            # Thickness slider
            tx, ty = self._thick_x, self._thick_y
            if tx <= x <= tx+self._thick_len and abs(y - ty) < 14:
                self.thickness = max(1, min(30,
                    int(1 + (x - tx) / self._thick_len * 29)))
                return f"Thickness:{self.thickness}"

            # Palette click
            cw, ch = settings.PAL_CELL_W, settings.PAL_CELL_H
            for ri, row in enumerate([settings.P_ROW1, settings.P_ROW2, settings.P_ROW3]):
                ry0 = self._pal_y0 + ri * ch
                if ry0 <= y <= ry0 + ch:
                    ci = (x - self._pal_x0) // cw
                    if 0 <= ci < len(row):
                        self._set_color(row[int(ci)])
                        return "ColorPicked"

            # Color history click
            hx = 320 + 55
            hy = self._hist_y + 2
            ch2 = settings.PAL_CELL_H
            for i, hc in enumerate(self._color_hist[:settings.COLOR_HISTORY_MAX]):
                sx = hx + i * (ch2 + 2)
                if sx <= x <= sx+ch2 and hy <= y <= hy+ch2:
                    self.color = hc
                    return "HistoryColor"

            return "DashboardMiss"

        # ══ B. Drawing area ═══════════════════════════════════
        if y <= self.menu_h:
            self.reset_prev()
            return "aboveDraw"

        # ── Fill ───────────────────────────────────────────────
        if self.tool == "Fill":
            if is_clicked and not self._drawing_shape:
                self._push_undo()
                _flood_fill(self.canvas, x, y, self.color)
                self._drawing_shape = True
            elif not is_clicked:
                self._drawing_shape = False
            return "Fill"

        # ── Pencil (Catmull-Rom smooth) ────────────────────────
        if self.tool == "Pencil":
            if is_clicked:
                if self._px == 0 and self._py == 0:
                    self._push_undo()
                    self._cr_buf.clear()
                    self._cr_buf.append((x, y))
                    self._px, self._py = x, y
                else:
                    self._cr_buf.append((x, y))
                    if len(self._cr_buf) >= 4:
                        pts = list(self._cr_buf)
                        seg = _catmull_rom_seg(pts[0], pts[1], pts[2], pts[3],
                                               settings.SMOOTH_STEPS)
                        for i in range(1, len(seg)):
                            self._draw_with_opacity(
                                self.canvas, seg[i-1], seg[i])
                    else:
                        # Fallback to direct line while buffer fills
                        self._draw_with_opacity(
                            self.canvas, (self._px, self._py), (x, y))
                    self._px, self._py = x, y
            else:
                self.reset_prev()
            return "Pencil"

        # ── Spray ──────────────────────────────────────────────
        if self.tool == "Spray":
            if is_clicked:
                if not self._drawing_shape:
                    self._push_undo()
                    self._drawing_shape = True
                r = settings.SPRAY_RADIUS
                for _ in range(settings.SPRAY_DENSITY):
                    angle = random.uniform(0, 2 * math.pi)
                    dist  = random.gauss(0, r / 2.5)
                    dist  = max(-r, min(r, dist))
                    px    = int(x + dist * math.cos(angle))
                    py    = int(y + dist * math.sin(angle))
                    if 0 <= px < self.canvas.shape[1] and 0 <= py < self.canvas.shape[0]:
                        if self.opacity < 1.0:
                            old = self.canvas[py, px].astype(float)
                            nc  = np.array(self.color, float)
                            blended = (nc * self.opacity + old * (1-self.opacity)).astype(np.uint8)
                            self.canvas[py, px] = blended
                        else:
                            self.canvas[py, px] = self.color
            else:
                self._drawing_shape = False
            return "Spray"

        # ── Calligraphy ────────────────────────────────────────
        if self.tool == "Calligraphy":
            if is_clicked:
                if self._px == 0 and self._py == 0:
                    self._push_undo()
                    self._px, self._py = x, y
                else:
                    ang   = math.radians(settings.CALI_ANGLE)
                    nib_w = self.thickness * settings.CALI_RATIO
                    nib_h = max(1, self.thickness)
                    # Draw rotated ellipse as nib
                    for px_, py_ in self._interp_pts(self._px, self._py, x, y, steps=6):
                        cv2.ellipse(self.canvas, (px_, py_),
                                    (nib_w, nib_h),
                                    settings.CALI_ANGLE, 0, 360,
                                    self.color, -1, cv2.LINE_AA)
                    self._px, self._py = x, y
            else:
                self.reset_prev()
            return "Calligraphy"

        # ── Eraser ─────────────────────────────────────────────
        if self.tool == "Eraser":
            if is_clicked:
                if not self._drawing_shape:
                    self._push_undo()
                    self._drawing_shape = True
                cv2.circle(self.canvas, (x, y),
                           settings.ERASER_RADIUS, self.bg_color, -1)
            else:
                self._drawing_shape = False
            return "Eraser"

        # ── Text ───────────────────────────────────────────────
        if self.tool == "Text":
            if is_clicked and not self._drawing_shape:
                # Place text cursor on first click
                if self.text_pos is None:
                    self.text_pos    = (x, y)
                    self.text_active = True
                else:
                    # Second click — commit and reposition
                    self._commit_text()
                    self.text_pos    = (x, y)
                    self.text_active = True
                self._drawing_shape = True
            elif not is_clicked:
                self._drawing_shape = False

            # Draw live text preview on canvas copy (done in main.py overlay)
            return "Text"

        # ── Shape tools (Line, Arrow, Rect, Ellipse, Triangle,
        #                 Diamond, Star, Heart) ─────────────────
        if self.tool in _SHAPE_TOOLS:
            if is_clicked:
                if not self._drawing_shape:
                    self._preview = self.canvas.copy()
                    self._push_undo(update_preview=False)
                    self._sx, self._sy = x, y
                    self._drawing_shape = True
                # Live preview
                self.canvas[:] = self._preview
                th = -1 if self.filled else self.thickness
                self._draw_shape(self.canvas, self._sx, self._sy, x, y, th)
            else:
                if self._drawing_shape:
                    self._preview = self.canvas.copy()
                self._drawing_shape = False
            return self.tool

        return "idle"

    # ══════════════════════════════════════════════════════════
    #  Shape renderer
    # ══════════════════════════════════════════════════════════

    def _draw_shape(self, canvas, x1, y1, x2, y2, th):
        c    = self.color
        tool = self.tool

        if tool == "Line":
            cv2.line(canvas, (x1,y1), (x2,y2),
                     c, max(1,self.thickness), cv2.LINE_AA)

        elif tool == "Arrow":
            cv2.arrowedLine(canvas, (x1,y1), (x2,y2),
                            c, max(1,self.thickness),
                            cv2.LINE_AA, tipLength=0.22)

        elif tool == "Rect":
            # Slightly rounded rectangle
            self._draw_rounded_rect(canvas, x1, y1, x2, y2, 10, c, th)

        elif tool == "Ellipse":
            cx_, cy_ = (x1+x2)//2, (y1+y2)//2
            rx, ry   = abs(x2-x1)//2, abs(y2-y1)//2
            if rx > 0 and ry > 0:
                cv2.ellipse(canvas, (cx_,cy_), (rx,ry),
                            0, 0, 360, c, th, cv2.LINE_AA)

        elif tool == "Triangle":
            mx  = (x1+x2)//2
            pts = np.array([[mx,y1],[x2,y2],[x1,y2]], np.int32)
            if self.filled:
                cv2.fillPoly(canvas, [pts], c)
            else:
                cv2.polylines(canvas, [pts], True, c,
                              max(1,self.thickness), cv2.LINE_AA)

        elif tool == "Diamond":
            mx, my = (x1+x2)//2, (y1+y2)//2
            pts = np.array([[mx,y1],[x2,my],[mx,y2],[x1,my]], np.int32)
            if self.filled:
                cv2.fillPoly(canvas, [pts], c)
            else:
                cv2.polylines(canvas, [pts], True, c,
                              max(1,self.thickness), cv2.LINE_AA)

        elif tool == "Star":
            cx_, cy_ = (x1+x2)//2, (y1+y2)//2
            r_out = max(5, int(math.hypot(x2-x1, y2-y1) / 2))
            r_in  = r_out // 2
            pts   = _star_points(cx_, cy_, r_out, r_in, 5)
            if self.filled:
                cv2.fillPoly(canvas, [pts], c)
            else:
                cv2.polylines(canvas, [pts], True, c,
                              max(1,self.thickness), cv2.LINE_AA)

        elif tool == "Heart":
            cx_, cy_ = (x1+x2)//2, (y1+y2)//2
            size = max(1, int(min(abs(x2-x1), abs(y2-y1)) / 35))
            pts  = _heart_points(cx_, cy_, size)
            if self.filled:
                cv2.fillPoly(canvas, [pts], c)
            else:
                cv2.polylines(canvas, [pts], True, c,
                              max(1,self.thickness), cv2.LINE_AA)

    # ══════════════════════════════════════════════════════════
    #  Helpers
    # ══════════════════════════════════════════════════════════

    def _draw_rounded_rect(self, canvas, x1, y1, x2, y2, radius, color, thickness):
        x1, x2 = min(x1,x2), max(x1,x2)
        y1, y2 = min(y1,y2), max(y1,y2)
        r = min(radius, (x2-x1)//2, (y2-y1)//2)
        if r < 1: r = 1
        if thickness == -1:
            cv2.rectangle(canvas, (x1+r,y1), (x2-r,y2), color, -1)
            cv2.rectangle(canvas, (x1,y1+r), (x2,y2-r), color, -1)
            for cx2, cy2, sa in [(x1+r,y1+r,180),(x2-r,y1+r,270),
                                  (x1+r,y2-r,90),(x2-r,y2-r,0)]:
                cv2.ellipse(canvas,(cx2,cy2),(r,r),0,sa,sa+90,color,-1)
        else:
            cv2.line(canvas,(x1+r,y1),(x2-r,y1),color,thickness)
            cv2.line(canvas,(x1+r,y2),(x2-r,y2),color,thickness)
            cv2.line(canvas,(x1,y1+r),(x1,y2-r),color,thickness)
            cv2.line(canvas,(x2,y1+r),(x2,y2-r),color,thickness)
            for cx2, cy2, sa in [(x1+r,y1+r,180),(x2-r,y1+r,270),
                                  (x1+r,y2-r,90),(x2-r,y2-r,0)]:
                cv2.ellipse(canvas,(cx2,cy2),(r,r),0,sa,sa+90,
                            color,thickness,cv2.LINE_AA)

    def _draw_with_opacity(self, canvas, pt1, pt2):
        """Draw a line segment with opacity blending."""
        if self.opacity >= 0.99:
            cv2.line(canvas, pt1, pt2,
                     self.color, self.thickness, cv2.LINE_AA)
        else:
            ov = canvas.copy()
            cv2.line(ov, pt1, pt2,
                     self.color, self.thickness, cv2.LINE_AA)
            cv2.addWeighted(ov, self.opacity, canvas,
                            1.0 - self.opacity, 0, canvas)

    def _set_color(self, color):
        """Set active color and push to history."""
        if color != self.color:
            if color not in self._color_hist:
                self._color_hist.insert(0, color)
                if len(self._color_hist) > settings.COLOR_HISTORY_MAX:
                    self._color_hist.pop()
        self.color = color

    @staticmethod
    def _interp_pts(x1, y1, x2, y2, steps=6):
        """Yield evenly-spaced integer points between two positions."""
        for i in range(steps + 1):
            t = i / steps
            yield int(x1 + (x2-x1)*t), int(y1 + (y2-y1)*t)

    def _commit_text(self):
        """Render text_buf to canvas at text_pos."""
        if self.text_buf and self.text_pos:
            self._push_undo()
            scale     = max(0.5, self.thickness / 5)
            thickness = max(1, self.thickness // 3)
            cv2.putText(self.canvas, self.text_buf,
                        self.text_pos, cv2.FONT_HERSHEY_DUPLEX,
                        scale, self.color, thickness, cv2.LINE_AA)
        self.text_buf   = ""
        self.text_pos   = None
        self.text_active = False

    def handle_key_text(self, key: int) -> bool:
        """
        Feed a raw cv2 key code into the text tool.
        Returns True if consumed, False otherwise.
        """
        if self.tool != "Text":
            return False
        if key == 13:          # Enter — commit
            self._commit_text()
            return True
        if key == 27:          # Esc — cancel
            self.text_buf   = ""
            self.text_pos   = None
            self.text_active = False
            return True
        if key == 8:           # Backspace
            self.text_buf = self.text_buf[:-1]
            return True
        if 32 <= key <= 126:   # Printable ASCII
            self.text_buf += chr(key)
            return True
        return False

    def draw_text_preview(self, frame):
        """Overlay a live text cursor preview on the webcam frame."""
        if self.tool != "Text" or not self.text_pos:
            return
        msg   = self.text_buf + "|"
        scale = max(0.5, self.thickness / 5)
        th    = max(1, self.thickness // 3)
        cv2.putText(frame, msg, self.text_pos,
                    cv2.FONT_HERSHEY_DUPLEX, scale,
                    self.color, th, cv2.LINE_AA)

    def overlay_canvas(self, frame):
        """Blend ink canvas onto webcam frame (used by main.py)."""
        if self.canvas is None:
            return frame
        if self.bg_color == settings.C_BLACK:
            gray  = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
            _, mask = cv2.threshold(gray, 8, 255, cv2.THRESH_BINARY)
            mask3 = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            inv   = cv2.bitwise_not(mask3)
            return cv2.add(cv2.bitwise_and(frame, inv),
                           cv2.bitwise_and(self.canvas, mask3))
        return cv2.addWeighted(frame, 0.30, self.canvas, 0.70, 0)

    def reset_prev(self):
        self._px, self._py = 0, 0
        self._drawing_shape = False
        self._cr_buf.clear()

    def clear_board(self):
        if self.canvas is not None:
            self.canvas[:]  = self.bg_color
            self._preview   = self.canvas.copy()

    def save_canvas(self, directory="canvas_saves"):
        if self.canvas is not None:
            os.makedirs(directory, exist_ok=True)
            ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            path = os.path.join(directory, f"canvas_{ts}.png")
            cv2.imwrite(path, self.canvas)
            print(f"  ✔ Saved → {path}")
            return path
        return None

    # ── Legacy aliases ──────────────────────────────────────
    def get_canvas(self):
        return self.canvas