

import math

# ── Camera ──────────────────────────────────────────────────────
CAM_ID     = 0          # 0 = default webcam; try 1 or 2 if blank
CAM_WIDTH  = 1280
CAM_HEIGHT = 720

# ── Hand Tracking ───────────────────────────────────────────────
CLICK_DISTANCE   = 40   # px — thumb-index pinch distance triggers a "click"
MAX_HANDS        = 2
HAND_DETECTION_CONF  = 0.75
HAND_TRACKING_CONF   = 0.75

# ── Canvas Colors (BGR) ─────────────────────────────────────────
C_BLACK  = (0,   0,   0)
C_WHITE  = (255, 255, 255)
C_BG     = (16,  18,  28)   # dark dashboard background

# ── Defaults ────────────────────────────────────────────────────
DEFAULT_COLOR      = (80, 200, 255)   # cyan-ish
DEFAULT_THICKNESS  = 4
DEFAULT_BG         = C_WHITE

# ── Thickness Presets (cycled with +/- keys) ────────────────────
THICKNESS_PRESETS = [1, 2, 3, 4, 6, 8, 10, 14, 18, 24, 30]

# ═══════════════════════════════════════════════════════════════
#   FULL COLOR PALETTE  (BGR for OpenCV)
# ═══════════════════════════════════════════════════════════════

# Row 1 — Basics + Warm spectrum
P_ROW1 = [
    (255, 255, 255),  # White
    (210, 210, 210),  # Light Gray
    (130, 130, 130),  # Mid Gray
    (50,  50,  50),   # Dark Gray
    (10,  10,  10),   # Near-Black
    (0,   0,   220),  # Red
    (0,   60,  255),  # Orange-Red
    (0,   140, 255),  # Orange
    (0,   215, 255),  # Yellow
    (0,   255, 100),  # Yellow-Green
    (0,   210, 0),    # Green
    (240, 200, 0),    # Cyan
    (255, 130, 0),    # Azure
    (240, 0,   0),    # Blue
    (200, 0,   130),  # Violet
    (170, 0,   255),  # Purple
]

# Row 2 — Pastels / Soft tones
P_ROW2 = [
    (255, 248, 235),  # Cream
    (230, 230, 230),  # Silver
    (170, 170, 170),  # Medium Gray
    (70,  70,  70),   # Charcoal
    (110, 110, 235),  # Soft Red
    (110, 165, 255),  # Salmon
    (110, 205, 255),  # Peach
    (145, 248, 255),  # Soft Yellow
    (145, 255, 195),  # Mint
    (125, 240, 125),  # Soft Green
    (235, 255, 125),  # Soft Cyan
    (255, 215, 130),  # Sky Blue
    (255, 150, 110),  # Soft Blue
    (245, 130, 205),  # Lavender
    (235, 130, 255),  # Pink
    (190, 110, 245),  # Lilac
]

# Row 3 — Neons + Deep / Dark tones
P_ROW3 = [
    (30,  30,  35),   # Near-Black
    (0,   0,   100),  # Dark Red
    (0,   55,  140),  # Dark Orange
    (0,   110, 170),  # Olive
    (0,   150, 10),   # Dark Green
    (150, 0,   0),    # Dark Blue
    (165, 0,   110),  # Indigo
    (0,   255, 255),  # Neon Yellow
    (0,   255, 60),   # Neon Green
    (255, 0,   255),  # Neon Magenta
    (50,  255, 55),   # Neon Lime
    (40,  0,   255),  # Neon Blue
    (255, 55,  55),   # Neon Cyan
    (60,  0,   210),  # Hot Pink-ish
    (0,   210, 210),  # Teal Neon
    (210, 210, 0),    # Neon Yellow-Teal
]

# ═══════════════════════════════════════════════════════════════
#   TOOL DEFINITIONS
# ═══════════════════════════════════════════════════════════════

# Two rows in the toolbar
TOOLS_ROW1 = ["Pencil", "Spray", "Calligraphy", "Eraser", "Fill", "Text"]
TOOLS_ROW2 = ["Line", "Arrow", "Rect", "Ellipse", "Triangle", "Diamond", "Star", "Heart"]

TOOLS = TOOLS_ROW1 + TOOLS_ROW2   # flat list for internal use

# Tools that use start→end point preview rendering
SHAPE_TOOLS = {"Line", "Arrow", "Rect", "Ellipse", "Triangle", "Diamond", "Star", "Heart"}

# ═══════════════════════════════════════════════════════════════
#   UI SIZING
# ═══════════════════════════════════════════════════════════════
MENU_H        = 145   # total toolbar height (taller for two tool rows)

TOOL_BTN_W    = 68    # each tool button width
TOOL_BTN_H    = 32    # each tool button height
TOOL_ROW1_Y   = 5     # y-start of first tool row
TOOL_ROW2_Y   = 41    # y-start of second tool row
TOOL_PAD      = 4     # horizontal gap between buttons

PAL_CELL_W    = 26    # color swatch width
PAL_CELL_H    = 22    # color swatch height

MAX_UNDO      = 40    # undo stack depth
ERASER_RADIUS = 30    # eraser brush radius (px)

# ── Brush-specific ──────────────────────────────────────────────
SPRAY_RADIUS   = 28   # spray cloud radius
SPRAY_DENSITY  = 55   # dots drawn per frame
CALI_ANGLE     = 45   # calligraphy nib angle (degrees)
CALI_RATIO     = 5    # nib width-to-height ratio

# ── Smooth pencil (Catmull-Rom) ─────────────────────────────────
SMOOTH_STEPS   = 12   # interpolation steps between control points

# ── Color history ───────────────────────────────────────────────
COLOR_HISTORY_MAX = 8  # last N used colors shown in toolbar

# ── Keyboard mode switch hold (frames at ~30 fps) ───────────────
MODE_CONFIRM_FRAMES = 28