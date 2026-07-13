
import cv2
import settings


class CameraEngine:

    WARMUP_FRAMES = 8   # discard first N frames for auto-exposure

    def __init__(self, cam_id: int = settings.CAM_ID):
        self.cap = self._open(cam_id)

        if self.cap and self.cap.isOpened():
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  settings.CAM_WIDTH)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.CAM_HEIGHT)

            # Report actual resolution
            actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"  ✔ Camera opened  (requested {settings.CAM_WIDTH}×{settings.CAM_HEIGHT}"
                  f",  got {actual_w}×{actual_h})")

            # Warm-up: drain first N frames
            for _ in range(self.WARMUP_FRAMES):
                self.cap.read()
        else:
            print("  ✘ No camera found. Check CAM_ID in settings.py")

    # ──────────────────────────────────────────────────────────
    @staticmethod
    def _open(cam_id: int):
        """Try cam_id first; fall back to 0, 1, 2 if it fails."""
        candidates = [cam_id] + [i for i in range(3) if i != cam_id]
        for cid in candidates:
            cap = cv2.VideoCapture(cid)
            if cap.isOpened():
                if cid != cam_id:
                    print(f"  ⚠  CAM_ID={cam_id} unavailable; opened camera {cid} instead.")
                return cap
            cap.release()
        return None

    # ──────────────────────────────────────────────────────────
    def get_frame(self):
        """
        Returns (True, flipped_frame) on success,
                (False, None)         on failure.
        """
        if self.cap is None or not self.cap.isOpened():
            return False, None
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return False, None
        return True, cv2.flip(frame, 1)   # mirror so it feels natural

    # ──────────────────────────────────────────────────────────
    def release(self):
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()