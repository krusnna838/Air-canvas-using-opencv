
import cv2
import mediapipe as mp
import math
import numpy as np
import settings


# ── EMA smoother for one landmark position ──────────────────────
class _LMSmoother:
    ALPHA = 0.28   # weight of new measurement; lower = smoother, higher = snappier

    def __init__(self):
        self._ex: float | None = None
        self._ey: float | None = None

    def update(self, x: float, y: float):
        if self._ex is None:
            self._ex, self._ey = float(x), float(y)
        else:
            self._ex = self.ALPHA * x + (1 - self.ALPHA) * self._ex
            self._ey = self.ALPHA * y + (1 - self.ALPHA) * self._ey
        return int(self._ex), int(self._ey)

    def reset(self):
        self._ex = self._ey = None


# ════════════════════════════════════════════════════════════════
class HandTracker:
# ════════════════════════════════════════════════════════════════

    # Pinch hysteresis (engage tighter than release → stable clicking)
    PINCH_ENGAGE  = settings.CLICK_DISTANCE - 2
    PINCH_RELEASE = settings.CLICK_DISTANCE + 20

    def __init__(self):
        self.mp_hands  = mp.solutions.hands
        self.hands     = self.mp_hands.Hands(
            static_image_mode       = False,
            max_num_hands           = settings.MAX_HANDS,
            model_complexity        = 1,
            min_detection_confidence = settings.HAND_DETECTION_CONF,
            min_tracking_confidence  = settings.HAND_TRACKING_CONF,
        )
        self.draw_utils = mp.solutions.drawing_utils

        # Per-hand, per-landmark smoothers  (up to 2 hands × 21 landmarks)
        self._smoothers: list[list[_LMSmoother]] = [
            [_LMSmoother() for _ in range(21)],
            [_LMSmoother() for _ in range(21)],
        ]

        # Internal landmark store  [hand_idx] → list of [id, sx, sy]
        self._all_lms: list[list[list]] = []

        # Raw mediapipe results (needed for AirMouse)
        self._mp_results = None

        # Per-hand pinch state for hysteresis
        self._pinch_active = [False, False]

    # ── Process a frame → return smoothed landmarks ─────────────
    def process(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = self.hands.process(rgb)
        self._mp_results = res
        self._all_lms    = []

        if res.multi_hand_landmarks:
            h, w = frame.shape[:2]
            for hi, hand_lms in enumerate(res.multi_hand_landmarks):
                if hi >= 2:
                    break
                sm_list = self._smoothers[hi]
                current = []
                for lm_id, lm in enumerate(hand_lms.landmark):
                    raw_x = lm.x * w
                    raw_y = lm.y * h
                    sx, sy = sm_list[lm_id].update(raw_x, raw_y)
                    current.append([lm_id, sx, sy])
                self._all_lms.append(current)

                # ── Draw skeleton ──────────────────────────────
                HAND_COLOR = (0, 220, 80)  if hi == 0 else (80, 180, 255)
                CONN_COLOR = (0, 255, 200) if hi == 0 else (100, 200, 255)
                self.draw_utils.draw_landmarks(
                    frame, hand_lms, self.mp_hands.HAND_CONNECTIONS,
                    self.draw_utils.DrawingSpec(
                        color=HAND_COLOR, thickness=2, circle_radius=4),
                    self.draw_utils.DrawingSpec(
                        color=CONN_COLOR, thickness=2),
                )

                # Index-finger tip glow ring
                ix, iy = current[8][1], current[8][2]
                cv2.circle(frame, (ix, iy), 10, HAND_COLOR, 2, cv2.LINE_AA)
                cv2.circle(frame, (ix, iy), 4,  HAND_COLOR, -1, cv2.LINE_AA)

        else:
            # No hands detected — reset smoothers so re-entry has no ghost jump
            for hi in range(2):
                for sm in self._smoothers[hi]:
                    sm.reset()

        return self._all_lms

    # ── Accessors ─────────────────────────────────────────────
    def get_tip(self, hand_idx: int, lm_id: int):
        if len(self._all_lms) <= hand_idx:
            return None
        lms = self._all_lms[hand_idx]
        return lms[lm_id][1], lms[lm_id][2]

    def is_clicking(self, hand_idx: int) -> bool:
        """Hysteresis pinch: engages at PINCH_ENGAGE, releases at PINCH_RELEASE."""
        tip8 = self.get_tip(hand_idx, 8)
        tip4 = self.get_tip(hand_idx, 4)
        if not tip8 or not tip4:
            self._pinch_active[hand_idx] = False
            return False

        dist = math.hypot(tip8[0]-tip4[0], tip8[1]-tip4[1])
        if not self._pinch_active[hand_idx]:
            if dist < self.PINCH_ENGAGE:
                self._pinch_active[hand_idx] = True
        else:
            if dist > self.PINCH_RELEASE:
                self._pinch_active[hand_idx] = False
        return self._pinch_active[hand_idx]

    def get_fingers_up(self, hand_idx: int) -> list:
        """
        Returns [thumb, index, middle, ring, pinky] — 1=up, 0=down.
        Works on mirrored frames (flipped webcam).
        """
        if len(self._all_lms) <= hand_idx:
            return [0, 0, 0, 0, 0]
        lms = self._all_lms[hand_idx]
        fingers = []

        # Thumb: horizontal comparison (mirrored frame)
        fingers.append(1 if lms[4][1] > lms[3][1] else 0)

        # Four fingers: tip y < pip y  (up = smaller y value)
        for tip_id, pip_id in [(8,6), (12,10), (16,14), (20,18)]:
            fingers.append(1 if lms[tip_id][2] < lms[pip_id][2] else 0)

        return fingers

    def pinch_distance(self, hand_idx: int) -> float:
        """Raw pixel distance between thumb tip (4) and index tip (8)."""
        t4 = self.get_tip(hand_idx, 4)
        t8 = self.get_tip(hand_idx, 8)
        if not t4 or not t8:
            return 999.0
        return math.hypot(t8[0]-t4[0], t8[1]-t4[1])

    def palm_center(self, hand_idx: int):
        """
        Returns (x, y) of the palm centre (average of wrist + 5 knuckles).
        Useful for detecting large open-palm gestures.
        """
        if len(self._all_lms) <= hand_idx:
            return None
        lms   = self._all_lms[hand_idx]
        ids   = [0, 5, 9, 13, 17]   # wrist + MCPs
        xs    = [lms[i][1] for i in ids]
        ys    = [lms[i][2] for i in ids]
        return int(sum(xs)/len(xs)), int(sum(ys)/len(ys))

    def mp_hand_landmarks(self, hand_idx: int):
        """Return raw MediaPipe landmark object for use by AirMouse."""
        if (self._mp_results and
                self._mp_results.multi_hand_landmarks and
                hand_idx < len(self._mp_results.multi_hand_landmarks)):
            return self._mp_results.multi_hand_landmarks[hand_idx]
        return None

    def hand_count(self) -> int:
        return len(self._all_lms)