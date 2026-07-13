

import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import cv2
import numpy as np
import time
import datetime
import os
import math
from collections import deque

import settings
from Whiteboard import MS_Whiteboard
from mouse_mode import AirMouse
from camera_engine import CameraEngine
from hand_tracker import HandTracker


# ═══════════════════════════════════════════════════════════════
#  Finger helpers
# ═══════════════════════════════════════════════════════════════

def is_thumb_only(fingers):
    return fingers[0] and not any(fingers[1:])


# ═══════════════════════════════════════════════════════════════
#  HUD drawing helpers
# ═══════════════════════════════════════════════════════════════

# Rolling FPS buffer
_fps_buf: deque = deque(maxlen=20)
_fps_prev_t: float = time.time()


def smooth_fps() -> int:
    global _fps_prev_t
    now = time.time()
    dt  = now - _fps_prev_t
    _fps_prev_t = now
    if dt > 0:
        _fps_buf.append(1.0 / dt)
    return int(sum(_fps_buf) / len(_fps_buf)) if _fps_buf else 0


def draw_fps_badge(frame, fps: int):
    h, w = frame.shape[:2]
    col  = (80, 220, 80) if fps >= 25 else (80, 180, 255) if fps >= 15 else (50, 50, 255)
    cv2.rectangle(frame, (w-72, 0), (w, 18), (14, 14, 22), -1)
    cv2.putText(frame, f"FPS {fps}", (w-68, 13),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1, cv2.LINE_AA)


def draw_mode_badge(frame, mode: str):
    h, w   = frame.shape[:2]
    COLORS = {"canvas": (60, 220, 100), "mouse": (60, 200, 255), "present": (60, 60, 255)}
    LABELS = {"canvas": "✏  CANVAS", "mouse": "🖱  MOUSE", "present": "🔴 PRESENT"}
    col = COLORS.get(mode, (180, 180, 180))
    lbl = LABELS.get(mode, mode.upper())
    (tw, _), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
    tx = w // 2 - tw // 2 - 4
    # Badge background
    cv2.rectangle(frame, (tx-8, 2), (tx+tw+8, 20), (14, 14, 22), -1)
    cv2.rectangle(frame, (tx-8, 2), (tx+tw+8, 20), col, 1)
    cv2.putText(frame, lbl, (tx, 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, col, 1, cv2.LINE_AA)


def draw_status_bar(frame, wb: MS_Whiteboard, gesture: str):
    h, w  = frame.shape[:2]
    y_bar = settings.MENU_H
    info  = (f"  Tool:{wb.tool}  Fill:{'ON' if wb.filled else 'OFF'}"
             f"  Size:{wb.thickness}  Gesture:{gesture}"
             f"  Undo:{len(wb._undo)}  Redo:{len(wb._redo)}")
    cv2.rectangle(frame, (0, y_bar), (w, y_bar+20), (12, 14, 22), -1)
    cv2.putText(frame, info, (6, y_bar+14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, (160, 200, 160), 1)
    # Active-color swatch
    sw_x = w - 44
    cv2.rectangle(frame, (sw_x, y_bar+2), (w-4, y_bar+18), wb.color, -1)
    cv2.rectangle(frame, (sw_x, y_bar+2), (w-4, y_bar+18), (200, 210, 230), 1)


def draw_cursor(frame, x, y, wb: MS_Whiteboard, drawing: bool):
    if wb.tool == "Eraser":
        cv2.circle(frame, (x,y), settings.ERASER_RADIUS, (180,190,210), 2, cv2.LINE_AA)
        cv2.circle(frame, (x,y), 2, (180,190,210), -1, cv2.LINE_AA)
    elif wb.tool == "Spray":
        cv2.circle(frame, (x,y), settings.SPRAY_RADIUS, (150,180,255), 1, cv2.LINE_AA)
        cv2.circle(frame, (x,y), 3, wb.color, -1, cv2.LINE_AA)
    elif drawing:
        r = wb.thickness//2 + 3
        cv2.circle(frame, (x,y), r, wb.color, -1, cv2.LINE_AA)
        cv2.circle(frame, (x,y), r+1, (255,255,255), 1, cv2.LINE_AA)
    else:
        cv2.circle(frame, (x,y), 8, wb.color, 2, cv2.LINE_AA)
        cv2.circle(frame, (x,y), 3, wb.color, -1, cv2.LINE_AA)
        cv2.circle(frame, (x,y), 9, (255,255,255), 1, cv2.LINE_AA)


def draw_osd(frame, msg: str, elapsed: float, duration: float = 2.8):
    """Centred banner with smooth fade in/out."""
    if elapsed < 0 or elapsed >= duration:
        return
    if elapsed < 0.25:
        alpha = elapsed / 0.25
    elif elapsed > duration - 0.45:
        alpha = (duration - elapsed) / 0.45
    else:
        alpha = 1.0
    alpha = float(np.clip(alpha, 0.0, 1.0))

    h, w  = frame.shape[:2]
    cx, cy = w//2, h//2
    ov     = frame.copy()
    # Panel
    cv2.rectangle(ov, (cx-270, cy-46), (cx+270, cy+46), (10, 14, 28), -1)
    cv2.rectangle(ov, (cx-270, cy-46), (cx+270, cy+46), (0, 200, 120), 2)
    # Glow line
    cv2.line(ov, (cx-268, cy-44), (cx+268, cy-44), (0, 130, 80), 1)
    cv2.putText(ov, msg, (cx-250, cy+10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.76, (60, 255, 180), 2, cv2.LINE_AA)
    cv2.addWeighted(ov, alpha, frame, 1.0-alpha, 0, frame)


def draw_hold_bar(frame, hold: int, total: int,
                  label: str, color=(0, 210, 255)):
    if hold <= 0:
        return
    h, w  = frame.shape[:2]
    bw    = 230
    bx    = w//2 - bw//2
    by    = h - 32
    pct   = min(1.0, hold / total)
    filled = int(bw * pct)
    cv2.rectangle(frame, (bx, by), (bx+bw, by+12), (35, 40, 60), -1)
    cv2.rectangle(frame, (bx, by), (bx+filled, by+12), color, -1)
    cv2.rectangle(frame, (bx, by), (bx+bw, by+12), (80, 90, 120), 1)
    cv2.putText(frame, label, (bx, by-5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)


def draw_laser(frame, x: int, y: int, tick: int):
    """Pulsing red laser dot for presentation mode."""
    pulse = int(14 + 7 * math.sin(tick * 0.18))
    rings = [(pulse+8,(0,0,50),1),(pulse,(0,0,130),1),
             (pulse-5,(0,0,220),1),(7,(0,0,255),-1),(3,(140,100,255),-1)]
    for r, col, th in rings:
        if r > 0:
            cv2.circle(frame, (x,y), r, col, th, cv2.LINE_AA)


def draw_present_hud(frame, gesture: str):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0,0), (w,40), (8,6,18), -1)
    cv2.line(frame, (0,40), (w,40), (160,40,40), 1)
    cv2.putText(frame, "PRESENTATION MODE  |  Index = laser pointer",
                (10,16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200,100,100), 1)
    cv2.putText(frame, "Thumb (hold) → Canvas  |  Both thumbs → Canvas",
                (10,32), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (160,80,80), 1)
    cv2.putText(frame, f"Gesture: {gesture}", (w-270,16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.37, (160,160,200), 1)


def draw_mouse_hud(frame, gesture: str):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0,0), (w,44), (8,10,24), -1)
    cv2.line(frame, (0,44), (w,44), (0,150,200), 1)
    cv2.putText(frame, "MOUSE MODE  |  Thumb (hold) → Canvas",
                (10,18), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (60,200,255), 1)
    cv2.putText(frame, gesture, (10,36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (120,215,255), 1)


def draw_violation_badge(frame, viol: int):
    if viol == 0:
        return
    h, w = frame.shape[:2]
    col  = (60,60,255) if viol >= 3 else (0,120,255) if viol == 2 else (0,180,255)
    cv2.rectangle(frame, (0, h-20), (200, h), (10,10,20), -1)
    cv2.putText(frame, f"Violations: {viol}/3",
                (6, h-5), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1)


# ═══════════════════════════════════════════════════════════════
#  Window management
# ═══════════════════════════════════════════════════════════════

def _open_canvas_wins():
    for nm, sz in [("Air Canvas – Webcam",(920,580)),
                   ("Air Canvas – Whiteboard",(980,620))]:
        cv2.namedWindow(nm, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(nm, *sz)

def _close_canvas_wins():
    for nm in ("Air Canvas – Webcam","Air Canvas – Whiteboard"):
        try: cv2.destroyWindow(nm)
        except: pass

def _open_mouse_win():
    cv2.namedWindow("Air Canvas – Mouse", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Air Canvas – Mouse", 680, 420)

def _close_mouse_win():
    try: cv2.destroyWindow("Air Canvas – Mouse")
    except: pass

def _open_present_win():
    cv2.namedWindow("Air Canvas – Present", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Air Canvas – Present", 980, 620)

def _close_present_win():
    try: cv2.destroyWindow("Air Canvas – Present")
    except: pass


# ═══════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    print("\n  ╔══════════════════════════════════╗")
    print("  ║      AIR  CANVAS  PRO  v2.0      ║")
    print("  ╚══════════════════════════════════╝\n")

    # ── Hand Tracker (EMA-smoothed, draws skeleton) ──────────
    tracker = HandTracker()

    # ── Camera ───────────────────────────────────────────────
    cam = CameraEngine()
    ok, test_frame = cam.get_frame()
    if not ok:
        print("  ✘ Cannot read camera. Exiting.")
        return
    h, w = test_frame.shape[:2]
    print(f"  Frame size: {w}×{h}")

    # ── Whiteboard + AirMouse ────────────────────────────────
    wb        = MS_Whiteboard()
    wb.init_canvas(test_frame.shape)
    air_mouse = AirMouse()

    # ── Save directory ───────────────────────────────────────
    save_dir = "canvas_saves"
    os.makedirs(save_dir, exist_ok=True)

    # ── Mode state ───────────────────────────────────────────
    mode        = "canvas"   # "canvas" | "mouse" | "present"
    MODES       = ["canvas", "mouse", "present"]
    CONFIRM     = settings.MODE_CONFIRM_FRAMES

    _thumb1_frames = 0    # single-hand thumb hold counter
    _thumb2_frames = 0    # two-hand thumb hold counter

    # ── OSD ──────────────────────────────────────────────────
    _osd_msg   = ""
    _osd_start = -99.0

    def osd(msg):
        nonlocal _osd_msg, _osd_start
        _osd_msg   = msg
        _osd_start = time.time()

    # ── Misc state ───────────────────────────────────────────
    tick          = 0
    mouse_status  = "Mouse Active"
    gesture       = "—"
    is_drawing    = False
    cx, cy        = -1, -1

    # Open initial windows
    _open_canvas_wins()

    print("  ✔ Ready!  Press Q or Esc to quit.\n")

    # ══════════════════════════════════════════════════════════
    #  Main loop
    # ══════════════════════════════════════════════════════════
    while True:
        ok, frame = cam.get_frame()
        if not ok:
            continue
        tick += 1
        fps = smooth_fps()

        # ── Hand detection (EMA-smoothed via HandTracker) ──
        tracker.process(frame)   # draws skeleton + smooths landmarks

        n_hands      = tracker.hand_count()
        cx, cy       = -1, -1
        fingers      = [0]*5
        is_drawing   = False
        all_thumbs   = False
        hl_primary   = None

        if n_hands > 0:
            tip8 = tracker.get_tip(0, 8)
            if tip8:
                cx, cy = tip8

            fingers    = tracker.get_fingers_up(0)
            hl_primary = tracker.mp_hand_landmarks(0)

            # ── Two-hand thumb check ───────────────────────
            if n_hands >= 2:
                f2        = tracker.get_fingers_up(1)
                all_thumbs = is_thumb_only(fingers) and is_thumb_only(f2)
            else:
                all_thumbs = False

            # ══════════════════════════════════════════════
            #  MODE-SWITCH HOLD GESTURE
            #  Single thumb → cycle mode
            #  Both thumbs  → go straight to canvas
            # ══════════════════════════════════════════════
            if all_thumbs:
                _thumb2_frames += 1
                _thumb1_frames  = 0
                gesture         = "Both thumbs  (→ Canvas…)"
                if _thumb2_frames >= CONFIRM:
                    _thumb2_frames = 0
                    if mode != "canvas":
                        if mode == "mouse":
                            _close_mouse_win()
                        elif mode == "present":
                            _close_present_win()
                        mode = "canvas"
                        _open_canvas_wins()
                        air_mouse.reset_smooth()
                        osd("✏  Canvas Mode")

            elif is_thumb_only(fingers):
                _thumb1_frames += 1
                _thumb2_frames  = 0
                gesture         = "Thumb  (hold to switch…)"
                if _thumb1_frames >= CONFIRM:
                    _thumb1_frames = 0
                    idx_mode = MODES.index(mode)
                    new_mode = MODES[(idx_mode + 1) % len(MODES)]
                    # Close old windows
                    if mode == "canvas":
                        _close_canvas_wins()
                    elif mode == "mouse":
                        _close_mouse_win()
                    elif mode == "present":
                        _close_present_win()
                    # Open new windows
                    mode = new_mode
                    if mode == "canvas":
                        _open_canvas_wins()
                    elif mode == "mouse":
                        _open_mouse_win()
                        air_mouse.reset_smooth()
                    elif mode == "present":
                        _open_present_win()
                    labels = {"canvas":"✏  Canvas Mode","mouse":"🖱  Mouse Mode",
                              "present":"🔴  Presentation Mode"}
                    osd(labels[mode])

            else:
                _thumb1_frames = 0
                _thumb2_frames = 0

                # ══════════════════════════════════════════
                #  PER-MODE GESTURE LOGIC
                # ══════════════════════════════════════════
                if mode == "canvas":
                    n_up = sum(fingers)
                    if fingers[1] and not fingers[2]:      # index only → draw
                        is_drawing = True
                        gesture    = "Draw ✏"
                    elif fingers[1] and fingers[2] and not fingers[3]:
                        is_drawing = False
                        gesture    = "Hover ✌"
                    elif n_up >= 4:
                        is_drawing = False
                        gesture    = "Pause ✋"
                        wb.reset_prev()
                    else:
                        is_drawing = False
                        gesture    = f"{n_up} finger(s)"
                        wb.reset_prev()

                elif mode == "mouse":
                    mouse_status = air_mouse.handle(
                        fingers, hl_primary, w, h)
                    gesture = f"MOUSE: {mouse_status}"

                elif mode == "present":
                    n_up    = sum(fingers)
                    gesture = f"Laser ({n_up} finger{'s' if n_up!=1 else ''})"

        else:
            # No hands
            _thumb1_frames = 0
            _thumb2_frames = 0
            gesture        = "No hand detected"
            wb.reset_prev()

        # ══════════════════════════════════════════════════════
        #  CANVAS DRAWING
        # ══════════════════════════════════════════════════════
        if mode == "canvas" and cx >= 0 and cy >= 0:
            wb.process_drawing(cx, cy, is_drawing)

        # ══════════════════════════════════════════════════════
        #  TEXT PREVIEW (overlaid on frame, not baked into canvas)
        # ══════════════════════════════════════════════════════
        wb.draw_text_preview(frame)

        # ══════════════════════════════════════════════════════
        #  BUILD & SHOW FRAMES
        # ══════════════════════════════════════════════════════
        elapsed_osd = time.time() - _osd_start

        # ─────────────────────────────────────────────────────
        if mode == "canvas":
        # ─────────────────────────────────────────────────────
            canvas_disp = wb.get_display_canvas()

            # Blend ink onto webcam
            if wb.bg_color == settings.C_BLACK:
                gray     = cv2.cvtColor(canvas_disp, cv2.COLOR_BGR2GRAY)
                _, mask  = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
                mask3    = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                combined = cv2.add(cv2.bitwise_and(frame, cv2.bitwise_not(mask3)),
                                   cv2.bitwise_and(canvas_disp, mask3))
            else:
                combined = cv2.addWeighted(frame, 0.28, canvas_disp, 0.72, 0)

            # HUD on blended image
            wb.draw_ms_dashboard(combined)
            draw_status_bar(combined, wb, gesture)
            if cx >= 0 and cy >= 0:
                draw_cursor(combined, cx, cy, wb, is_drawing)
            draw_mode_badge(combined, mode)
            draw_fps_badge(combined, fps)
            draw_hold_bar(combined, _thumb1_frames, CONFIRM,
                          "Hold Thumb → Mouse Mode", (0,200,255))
            draw_osd(combined, _osd_msg, elapsed_osd)
            cv2.imshow("Air Canvas – Webcam", combined)

            # Standalone whiteboard window (clean canvas + minimal HUD)
            board = canvas_disp.copy()
            cv2.rectangle(board, (0,0), (w,28), (16,18,28), -1)
            cv2.putText(board,
                        f"  {wb.tool}  "
                        f"Fill:{'ON' if wb.filled else 'OFF'}  "
                        f"Size:{wb.thickness}   {gesture}   S=Save",
                        (6,19), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (160,210,160), 1)
            # Live text preview on board too
            wb.draw_text_preview(board)
            cv2.imshow("Air Canvas – Whiteboard", board)

        # ─────────────────────────────────────────────────────
        elif mode == "mouse":
        # ─────────────────────────────────────────────────────
            draw_mouse_hud(frame, gesture)
            draw_mode_badge(frame, mode)
            draw_fps_badge(frame, fps)
            draw_hold_bar(frame, _thumb1_frames, CONFIRM,
                          "Hold Thumb → Canvas Mode", (0,200,255))
            draw_osd(frame, _osd_msg, elapsed_osd)
            cv2.imshow("Air Canvas – Mouse", frame)

        # ─────────────────────────────────────────────────────
        elif mode == "present":
        # ─────────────────────────────────────────────────────
            pf = frame.copy()
            draw_present_hud(pf, gesture)
            if cx >= 0 and cy >= 0:
                draw_laser(pf, cx, cy, tick)
            draw_fps_badge(pf, fps)
            draw_hold_bar(pf, _thumb1_frames, CONFIRM,
                          "Hold Thumb → Canvas", (80,80,255))
            draw_hold_bar(pf, _thumb2_frames, CONFIRM,
                          "Both Thumbs → Canvas", (200,80,200))
            draw_osd(pf, _osd_msg, elapsed_osd)
            cv2.imshow("Air Canvas – Present", pf)

        # ══════════════════════════════════════════════════════
        #  KEYBOARD SHORTCUTS
        # ══════════════════════════════════════════════════════
        key = cv2.waitKey(1) & 0xFF

        # Let text tool intercept keys first
        if wb.handle_key_text(key):
            continue

        if key in (ord('q'), 27):     # Quit
            break

        elif key == ord('z'):         # Undo
            wb.undo(); osd("↩ Undo")
        elif key == ord('y'):         # Redo
            wb.redo(); osd("↪ Redo")
        elif key == ord('f'):         # Toggle fill
            wb.filled = not wb.filled
            osd(f"Fill: {'ON' if wb.filled else 'OFF'}")
        elif key == ord('b'):         # Toggle background
            wb._push_undo()
            wb.bg_color = (settings.C_WHITE
                           if wb.bg_color == settings.C_BLACK
                           else settings.C_BLACK)
            wb.canvas[:] = wb.bg_color
            wb._preview  = wb.canvas.copy()
            osd("Background toggled")
        elif key == ord('c'):         # Clear
            wb._push_undo(); wb.clear_board(); osd("Canvas cleared")
        elif key == ord('s'):         # Save
            path = wb.save_canvas(save_dir)
            if path:
                osd(f"Saved!")
        elif key in (ord('+'), ord('=')):   # Size up
            presets = settings.THICKNESS_PRESETS
            idx = presets.index(wb.thickness) if wb.thickness in presets else 0
            if idx < len(presets)-1:
                wb.thickness = presets[idx+1]
        elif key == ord('-'):              # Size down
            presets = settings.THICKNESS_PRESETS
            idx = presets.index(wb.thickness) if wb.thickness in presets else 0
            if idx > 0:
                wb.thickness = presets[idx-1]
        elif key == 9:                     # Tab — cycle mode
            _thumb1_frames = CONFIRM       # trigger mode switch on next frame
        # Quick-select tools
        elif key == ord('1'): wb.tool = "Pencil"
        elif key == ord('2'): wb.tool = "Spray"
        elif key == ord('3'): wb.tool = "Calligraphy"
        elif key == ord('4'): wb.tool = "Eraser"
        elif key == ord('5'): wb.tool = "Fill"
        elif key == ord('6'): wb.tool = "Text"
        elif key == ord('7'): wb.tool = "Line"
        elif key == ord('8'): wb.tool = "Arrow"
        elif key == ord('9'): wb.tool = "Rect"
        elif key == ord('0'): wb.tool = "Ellipse"
        elif key == ord('r'): wb.tool = "Rect";     osd("Tool: Rect")
        elif key == ord('e'): wb.tool = "Ellipse";  osd("Tool: Ellipse")
        elif key == ord('t'): wb.tool = "Triangle"; osd("Tool: Triangle")
        elif key == ord('d'): wb.tool = "Diamond";  osd("Tool: Diamond")
        elif key == ord('h'): wb.tool = "Heart";    osd("Tool: Heart")
        elif key == ord('a'): wb.tool = "Arrow";    osd("Tool: Arrow")
        elif key == ord('l'): wb.tool = "Line";     osd("Tool: Line")

        # Opacity control  [ and ]
        elif key == ord('['):
            wb.opacity = max(0.1, round(wb.opacity - 0.1, 1))
            osd(f"Opacity: {int(wb.opacity*100)}%")
        elif key == ord(']'):
            wb.opacity = min(1.0, round(wb.opacity + 0.1, 1))
            osd(f"Opacity: {int(wb.opacity*100)}%")

    # ── Cleanup ─────────────────────────────────────────────
    # Auto-save on exit
    ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(save_dir, f"autosave_{ts}.png")
    if wb.canvas is not None:
        cv2.imwrite(path, wb.canvas)
        print(f"\n  ✔ Auto-saved → {path}")

    cam.release()
    print("  Air Canvas closed. Goodbye!\n")


if __name__ == "__main__":
    main()