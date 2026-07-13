

import pyautogui
import numpy as np
import time
from typing import Optional, Tuple, Dict

pyautogui.FAILSAFE = False
pyautogui.PAUSE    = 0


class AirMouse:

    # ── Smoothing ────────────────────────────────────────────
    ALPHA_BASE   = 0.20   # weight when still   → very smooth
    ALPHA_FAST   = 0.55   # weight when moving  → responsive
    SPEED_THRESH = 30.0   # px/frame boundary between the two
    DEAD_ZONE    = 4.0    # px — suppress jitter below this

    # ── Click thresholds (hysteresis) ────────────────────────
    PINCH_ENGAGE  = 34
    PINCH_RELEASE = 52
    DRAG_ENGAGE   = 30
    DRAG_RELEASE  = 50

    # ── Camera margin ─────────────────────────────────────────
    MARGIN_X = 0.12
    MARGIN_Y = 0.12

    # ── Edge snap ─────────────────────────────────────────────
    EDGE_SNAP_PX = 30    # snap to screen edge within this many px

    def __init__(self):
        self.screen_w, self.screen_h = pyautogui.size()
        self.ploc_x = self.screen_w  / 2.0
        self.ploc_y = self.screen_h / 2.0

        # DEMA state
        self._e1x: Optional[float] = None
        self._e2x: Optional[float] = None
        self._e1y: Optional[float] = None
        self._e2y: Optional[float] = None

        # Click state
        self._lclick_time  = 0.0
        self._pinch_active = False
        self.drag_active   = False   # public — read by main.py
        self._drag_active  = False   # alias

        # Cooldown table
        self._cd: Dict[str, float] = {}

        print("  🖱  AirMouse ready — gesture map:")
        gestures = [
            ("☝  Index only",                "Move cursor"),
            ("☝✌  Index+Middle (spread)",    "Hover"),
            ("🤏  Thumb+Index pinch",         "Left-click / Double-click"),
            ("✌  Index+Middle tips close",   "Drag"),
            ("💍  Ring only",                 "Right-click"),
            ("🤘  Index+Thumb+Middle",        "Middle-click"),
            ("🖐  All 5 fingers",             "Scroll UP"),
            ("🤙  Thumb+Pinky",               "Scroll DOWN"),
            ("🤙  Pinky only",               "Screenshot"),
        ]
        for g, a in gestures:
            print(f"    {g:<32} → {a}")

    # ── DEMA step ────────────────────────────────────────────
    @staticmethod
    def _dema(raw, e1, e2, alpha) -> Tuple[float, float, float]:
        if e1 is None:
            return raw, raw, raw
        ne1 = alpha * raw + (1.0 - alpha) * e1
        ne2 = alpha * ne1 + (1.0 - alpha) * e2
        return 2.0 * ne1 - ne2, ne1, ne2

    # ── Move ─────────────────────────────────────────────────
    def move(self, norm_x: float, norm_y: float) -> None:
        ux = float(np.clip(
            (norm_x - self.MARGIN_X) / (1.0 - 2*self.MARGIN_X), 0.0, 1.0))
        uy = float(np.clip(
            (norm_y - self.MARGIN_Y) / (1.0 - 2*self.MARGIN_Y), 0.0, 1.0))

        raw_x = (1.0 - ux) * self.screen_w
        raw_y =        uy  * self.screen_h

        # Velocity-adaptive alpha
        if self._e1x is not None:
            vel   = float(np.hypot(raw_x - self.ploc_x, raw_y - self.ploc_y))
            alpha = self.ALPHA_FAST if vel > self.SPEED_THRESH else self.ALPHA_BASE
        else:
            alpha = self.ALPHA_BASE

        sx, self._e1x, self._e2x = self._dema(raw_x, self._e1x, self._e2x, alpha)
        sy, self._e1y, self._e2y = self._dema(raw_y, self._e1y, self._e2y, alpha)

        # Dead-zone jitter gate
        if (abs(sx - self.ploc_x) < self.DEAD_ZONE and
                abs(sy - self.ploc_y) < self.DEAD_ZONE):
            return

        # Edge snap
        if sx < self.EDGE_SNAP_PX:         sx = 0
        elif sx > self.screen_w - self.EDGE_SNAP_PX: sx = self.screen_w - 1
        if sy < self.EDGE_SNAP_PX:         sy = 0
        elif sy > self.screen_h - self.EDGE_SNAP_PX: sy = self.screen_h - 1

        pyautogui.moveTo(int(sx), int(sy))
        self.ploc_x, self.ploc_y = sx, sy

    def reset_smooth(self) -> None:
        """Clear DEMA history — call when switching into mouse mode."""
        self._e1x = self._e2x = self._e1y = self._e2y = None

    # ── Cooldown helper ─────────────────────────────────────
    def _cooldown(self, key: str, seconds: float = 0.6) -> bool:
        now = time.time()
        if now - self._cd.get(key, 0.0) >= seconds:
            self._cd[key] = now
            return True
        return False

    @staticmethod
    def _dist(lm, a: int, b: int, fw: int, fh: int) -> float:
        ax, ay = lm[a].x * fw, lm[a].y * fh
        bx, by = lm[b].x * fw, lm[b].y * fh
        return float(np.hypot(ax-bx, ay-by))

    # ── Main handler — called every frame ───────────────────
    def handle(self, fingers, hand_landmarks, frame_w: int, frame_h: int) -> str:
        """
        fingers       : [thumb, index, middle, ring, pinky]
        hand_landmarks: MediaPipe hand landmark object
        Returns short status string for the HUD.
        """
        lm = hand_landmarks.landmark

        # Always update cursor to index fingertip
        self.move(lm[8].x, lm[8].y)

        thumb, idx, mid, ring, pinky = (bool(f) for f in fingers)

        d_ti = self._dist(lm, 4, 8,  frame_w, frame_h)
        d_im = self._dist(lm, 8, 12, frame_w, frame_h)

        # ── 1. DRAG — index+middle tips close (hysteresis) ───
        if idx and mid:
            if d_im < self.DRAG_ENGAGE and not self._drag_active:
                pyautogui.mouseDown()
                self._drag_active = self.drag_active = True
            elif d_im > self.DRAG_RELEASE and self._drag_active:
                pyautogui.mouseUp()
                self._drag_active = self.drag_active = False
            if self._drag_active:
                return "DRAG HOLD ✊"
        else:
            if self._drag_active:
                pyautogui.mouseUp()
                self._drag_active = self.drag_active = False

        # ── 2. LEFT / DOUBLE CLICK — thumb+index pinch ────────
        if d_ti < self.PINCH_ENGAGE and not self._pinch_active:
            self._pinch_active = True
            now = time.time()
            if now - self._lclick_time < 0.40:
                pyautogui.doubleClick()
                self._lclick_time = 0.0
                return "DOUBLE CLICK 🖱🖱"
            else:
                pyautogui.click()
                self._lclick_time = now
                return "LEFT CLICK 🖱"
        elif d_ti > self.PINCH_RELEASE:
            self._pinch_active = False

        # ── 3. RIGHT CLICK — ring only ────────────────────────
        if ring and not idx and not mid and not pinky and not thumb:
            if self._cooldown("rclick", 0.70):
                pyautogui.rightClick()
                return "RIGHT CLICK 🖱"

        # ── 4. MIDDLE CLICK — idx+thumb+mid ──────────────────
        if idx and thumb and mid and not ring and not pinky:
            if self._cooldown("mclick", 0.70):
                pyautogui.middleClick()
                return "MIDDLE CLICK"

        # ── 5. SCROLL UP — all 5 open ─────────────────────────
        if thumb and idx and mid and ring and pinky:
            if self._cooldown("scr_up", 0.09):
                pyautogui.scroll(5)
                return "SCROLL UP ▲"

        # ── 6. SCROLL DOWN — thumb+pinky only ─────────────────
        if thumb and pinky and not idx and not mid and not ring:
            if self._cooldown("scr_dn", 0.09):
                pyautogui.scroll(-5)
                return "SCROLL DOWN ▼"

        # ── 7. VOLUME UP — index+ring, no middle ──────────────
        if idx and ring and not mid and not pinky and not thumb:
            if self._cooldown("vol_up", 0.15):
                pyautogui.press("volumeup")
                return "VOLUME UP 🔊"

        # ── 8. VOLUME DOWN — middle+ring, no index ────────────
        if mid and ring and not idx and not pinky and not thumb:
            if self._cooldown("vol_dn", 0.15):
                pyautogui.press("volumedown")
                return "VOLUME DOWN 🔉"

        # ── 9. SCREENSHOT — pinky only ────────────────────────
        if pinky and not idx and not mid and not ring and not thumb:
            if self._cooldown("shot", 1.50):
                pyautogui.hotkey("win", "prtscr")
                return "SCREENSHOT 📸"

        # ── Default labels ────────────────────────────────────
        if idx and mid:
            return "Hover ✌"
        if idx:
            return "Move ☝"
        return "Mouse Active 🖱"

    # ── Legacy back-compat ───────────────────────────────────
    def execute_shortcuts(self, fingers):
        if fingers[4] == 1 and all(f == 0 for f in fingers[1:4]):
            pyautogui.hotkey("win", "prtscr")
            return "SCREENSHOT SAVED"
        if fingers[3] == 1 and fingers[1] == 0:
            pyautogui.rightClick()
            return "RIGHT CLICK"
        return None