"""
AirDraw Pro - draw in the air with your index finger.

GESTURES
  1 finger  (index)               -> DRAW
  2 fingers (index + middle)      -> SELECT  (hover a toolbar button ~0.6s to press it)
  3 fingers (index+middle+ring)   -> ERASE
  Open palm                       -> PAUSE   (pen up)
  Fist (hold 1.5s)                -> CLEAR   (undoable)

KEYS
  Q/Esc quit | C clear | S save | Z undo | +/- brush | 1-8 colors
  B background (camera / white / black) | K skeleton | H help | F fullscreen
"""

import math
import os
import time
import urllib.request
from collections import Counter, deque
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np

# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")
SAVE_DIR = os.path.join(BASE_DIR, "AirDraw_Saves")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

CAMERA_INDEX = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720

BRUSH_DEFAULT = 8
BRUSH_MIN, BRUSH_MAX = 2, 40
DWELL_SECONDS = 0.6          # hover time to press a toolbar button
FIST_CLEAR_SECONDS = 1.5
UNDO_LEVELS = 25

# Active area of the camera that maps to the full screen (lets you reach edges)
MARGIN_X = 0.12
MARGIN_Y = 0.10

# One-Euro filter: lower MIN_CUTOFF = smoother when slow, higher BETA = less lag when fast
FILTER_MIN_CUTOFF = 1.2
FILTER_BETA = 0.02

# (name, BGR)
COLORS = [
    ("BLACK", (0, 0, 0)),
    ("RED", (0, 0, 255)),
    ("BLUE", (255, 80, 0)),
    ("GREEN", (0, 190, 0)),
    ("YELLOW", (0, 225, 255)),
    ("PINK", (180, 105, 255)),
    ("ORANGE", (0, 140, 255)),
    ("WHITE", (255, 255, 255)),
]

ACTIONS = [
    ("size-", "-"),
    ("size+", "+"),
    ("undo", "UNDO"),
    ("clear", "CLEAR"),
    ("save", "SAVE"),
    ("bg", "BG"),
]
REPEAT_ACTIONS = {"size-", "size+"}

WHITE = (255, 255, 255)
GREEN = (0, 255, 0)
YELLOW = (0, 255, 255)
CYAN = (255, 255, 0)
RED = (0, 0, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]

# =========================================================
# MODEL
# =========================================================


def ensure_model():
    if os.path.exists(MODEL_PATH):
        return
    print("hand_landmarker.task not found - downloading...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Model downloaded.")
    except Exception as e:  # noqa: BLE001
        raise FileNotFoundError(
            "Could not download hand_landmarker.task. Download it manually from:\n"
            f"{MODEL_URL}\nand put it next to this script."
        ) from e


# =========================================================
# GESTURE RECOGNITION
# =========================================================


def _vec(a, b):
    return np.array([a.x - b.x, a.y - b.y, a.z - b.z])


def _angle(a, b, c):
    """Angle at point b (degrees) formed by a-b-c."""
    v1, v2 = _vec(a, b), _vec(c, b)
    cosv = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
    return math.degrees(math.acos(float(np.clip(cosv, -1, 1))))


def _dist2d(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def finger_extended(hand, mcp, pip, tip):
    """Rotation-invariant: finger is straight AND tip is farther from wrist than PIP."""
    straight = _angle(hand[mcp], hand[pip], hand[tip]) > 140
    farther = _dist2d(hand[0], hand[tip]) > _dist2d(hand[0], hand[pip])
    return straight and farther


def recognize_gesture(hand):
    idx = finger_extended(hand, 5, 6, 8)
    mid = finger_extended(hand, 9, 10, 12)
    rng = finger_extended(hand, 13, 14, 16)
    pnk = finger_extended(hand, 17, 18, 20)

    if not (idx or mid or rng or pnk):
        return "FIST"
    if idx and mid and rng and pnk:
        return "PALM"
    if idx and not mid and not rng and not pnk:
        return "DRAW"
    if idx and mid and not rng and not pnk:
        return "SELECT"
    if idx and mid and rng and not pnk:
        return "ERASE"
    return "PAUSE"


# =========================================================
# SMOOTHING (One-Euro filter)
# =========================================================


class OneEuro:
    def __init__(self, min_cutoff=FILTER_MIN_CUTOFF, beta=FILTER_BETA, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        if self.x is None:
            self.x, self.dx, self.t = x, 0.0, t
            return x
        dt = max(t - self.t, 1e-3)
        dx = (x - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        cutoff = self.min_cutoff + self.beta * abs(self.dx)
        a = self._alpha(cutoff, dt)
        self.x = a * x + (1 - a) * self.x
        self.t = t
        return self.x

    def reset(self):
        self.x = self.dx = self.t = None


class PointFilter:
    def __init__(self):
        self.fx, self.fy = OneEuro(), OneEuro()

    def __call__(self, p, t):
        return int(self.fx(p[0], t)), int(self.fy(p[1], t))

    def reset(self):
        self.fx.reset()
        self.fy.reset()


# =========================================================
# PAINT LAYER (premultiplication-free, alpha mask, undo)
# =========================================================


class Painter:
    def __init__(self, width, height):
        self.canvas = np.zeros((height, width, 3), np.uint8)
        self.mask = np.zeros((height, width), np.uint8)
        self.history = deque(maxlen=UNDO_LEVELS)

    def snapshot(self):
        self.history.append((self.canvas.copy(), self.mask.copy()))

    def undo(self):
        if not self.history:
            return False
        self.canvas, self.mask = self.history.pop()
        return True

    def is_empty(self):
        return not self.mask.any()

    def clear(self):
        if self.is_empty():
            return False
        self.snapshot()
        self.canvas[:] = 0
        self.mask[:] = 0
        return True

    def stroke(self, p0, p1, color, size):
        h, w = self.mask.shape
        pad = size // 2 + 3
        x0, x1 = max(min(p0[0], p1[0]) - pad, 0), min(max(p0[0], p1[0]) + pad + 1, w)
        y0, y1 = max(min(p0[1], p1[1]) - pad, 0), min(max(p0[1], p1[1]) + pad + 1, h)
        if x1 <= x0 or y1 <= y0:
            return

        seg = np.zeros((y1 - y0, x1 - x0), np.uint8)
        o0 = (p0[0] - x0, p0[1] - y0)
        o1 = (p1[0] - x0, p1[1] - y0)
        cv2.line(seg, o0, o1, 255, size, cv2.LINE_AA)
        cv2.circle(seg, o1, max(size // 2, 1), 255, -1, cv2.LINE_AA)  # round cap

        m = self.mask[y0:y1, x0:x1]
        c = self.canvas[y0:y1, x0:x1]

        a = seg.astype(np.float32) / 255.0
        # Previously empty pixels take the brush color fully (no dark fringes)
        a_eff = np.where(m == 0, (seg > 0).astype(np.float32), a)[..., None]
        col = np.array(color, np.float32)
        c[:] = np.clip(c + (col - c) * a_eff + 0.5, 0, 255).astype(np.uint8)
        m[:] = np.maximum(m, seg)

    def erase(self, p0, p1, radius):
        for img in (self.canvas, self.mask):
            val = 0
            cv2.line(img, p0, p1, val, radius * 2)
            cv2.circle(img, p1, radius, val, -1)

    def composite(self, base):
        """Alpha-blend the drawing over `base`, only inside its bounding box."""
        x, y, w, h = cv2.boundingRect(self.mask)
        if w == 0 or h == 0:
            return base
        out = base.copy()
        a = (self.mask[y:y + h, x:x + w].astype(np.float32) / 255.0)[..., None]
        roi = out[y:y + h, x:x + w].astype(np.float32)
        cv2.convertScaleAbs(roi * (1 - a) + self.canvas[y:y + h, x:x + w] * a, dst=out[y:y + h, x:x + w])
        return out

    def render_on(self, color_bg):
        base = np.full_like(self.canvas, color_bg)
        return self.composite(base)

    def transparent(self):
        bgra = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2BGRA)
        bgra[..., 3] = self.mask
        return bgra


# =========================================================
# TOOLBAR
# =========================================================


@dataclass
class Button:
    kind: str       # "color" or an action name
    value: int
    rect: tuple     # x, y, w, h
    label: str

    def contains(self, x, y):
        bx, by, bw, bh = self.rect
        return bx <= x <= bx + bw and by <= y <= by + bh


def build_toolbar(width):
    gap = 10
    n = len(COLORS) + len(ACTIONS)
    size = int(min(64, (width - gap * (n + 3)) / n))
    y = gap
    x = gap
    buttons = []
    for i, (name, _) in enumerate(COLORS):
        buttons.append(Button("color", i, (x, y, size, size), name))
        x += size + gap
    x += gap * 2
    for kind, label in ACTIONS:
        buttons.append(Button(kind, 0, (x, y, size, size), label))
        x += size + gap
    return buttons, size + gap * 2


def put_text(img, text, org, scale=0.6, color=WHITE, thick=1):
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


# =========================================================
# APPLICATION
# =========================================================


class AirDraw:
    def __init__(self):
        self.selected_color = 1
        self.brush = BRUSH_DEFAULT
        self.bg_mode = 0  # 0 camera, 1 white, 2 black
        self.show_skeleton = False
        self.show_help = True
        self.fullscreen = False

        self.painter = None
        self.buttons = []
        self.toolbar_h = 90

        self.hover_idx = None
        self.hover_start = 0.0
        self.hover_fired = False

        self.toast_text = ""
        self.toast_until = 0.0

    # ---------- helpers ----------
    @property
    def eraser_radius(self):
        return 22 + self.brush * 2

    def toast(self, text, seconds=1.8):
        self.toast_text = text
        self.toast_until = time.monotonic() + seconds

    def map_point(self, nx, ny, w, h):
        x = np.interp(nx, [MARGIN_X, 1 - MARGIN_X], [0, w - 1])
        y = np.interp(ny, [MARGIN_Y, 1 - MARGIN_Y], [0, h - 1])
        return int(np.clip(x, 0, w - 1)), int(np.clip(y, 0, h - 1))

    def hit_test(self, p):
        for i, b in enumerate(self.buttons):
            if b.contains(*p):
                return i
        return None

    def save(self):
        if self.painter.is_empty():
            self.toast("Nothing to save")
            return
        os.makedirs(SAVE_DIR, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        p1 = os.path.join(SAVE_DIR, f"AirDraw_{stamp}_transparent.png")
        p2 = os.path.join(SAVE_DIR, f"AirDraw_{stamp}_white.png")
        cv2.imwrite(p1, self.painter.transparent())
        cv2.imwrite(p2, self.painter.render_on(255))
        print("Saved:", p1, "and", p2)
        self.toast("Saved to AirDraw_Saves")

    def do_button(self, b):
        if b.kind == "color":
            self.selected_color = b.value
            self.toast(COLORS[b.value][0])
        elif b.kind == "size-":
            self.brush = max(BRUSH_MIN, self.brush - 2)
        elif b.kind == "size+":
            self.brush = min(BRUSH_MAX, self.brush + 2)
        elif b.kind == "undo":
            self.toast("Undo" if self.painter.undo() else "Nothing to undo")
        elif b.kind == "clear":
            self.toast("Cleared (Z to undo)" if self.painter.clear() else "Already empty")
        elif b.kind == "save":
            self.save()
        elif b.kind == "bg":
            self.bg_mode = (self.bg_mode + 1) % 3
            self.toast(["Camera", "Whiteboard", "Blackboard"][self.bg_mode])

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and self.painter is not None:
            i = self.hit_test((x, y))
            if i is not None:
                self.do_button(self.buttons[i])

    # ---------- drawing the UI ----------
    def draw_toolbar(self, out, progress):
        h = self.toolbar_h
        dark = np.full_like(out[:h], 30)
        out[:h] = cv2.addWeighted(out[:h], 0.35, dark, 0.65, 0)

        for i, b in enumerate(self.buttons):
            x, y, w, hh = b.rect
            if b.kind == "color":
                cv2.rectangle(out, (x, y), (x + w, y + hh), COLORS[b.value][1], -1)
                cv2.rectangle(out, (x, y), (x + w, y + hh), (200, 200, 200), 1)
                if b.value == self.selected_color:
                    cv2.rectangle(out, (x - 4, y - 4), (x + w + 4, y + hh + 4), WHITE, 3)
            else:
                cv2.rectangle(out, (x, y), (x + w, y + hh), (70, 70, 70), -1)
                cv2.rectangle(out, (x, y), (x + w, y + hh), (200, 200, 200), 1)
                scale = 0.9 if len(b.label) == 1 else 0.45
                (tw, th), _ = cv2.getTextSize(b.label, FONT, scale, 2)
                cv2.putText(out, b.label, (x + (w - tw) // 2, y + (hh + th) // 2),
                            FONT, scale, WHITE, 2, cv2.LINE_AA)
            if i == self.hover_idx:
                cv2.rectangle(out, (x - 2, y - 2), (x + w + 2, y + hh + 2), CYAN, 2)
                bar = int(w * min(progress, 1.0))
                cv2.rectangle(out, (x, y + hh + 3), (x + bar, y + hh + 7), YELLOW, -1)

    def draw_hud(self, out, gesture, fps):
        h, w = out.shape[:2]
        y = self.toolbar_h + 24
        label = {
            "DRAW": "DRAW", "SELECT": "SELECT (hover a button)", "ERASE": "ERASE",
            "PALM": "PAUSED", "PAUSE": "PAUSED", "FIST": "FIST - hold to clear",
        }.get(gesture, "NO HAND")
        put_text(out, f"Mode: {label}", (15, y), 0.6, YELLOW)
        put_text(out, f"Brush: {self.brush}   FPS: {fps:.0f}", (15, y + 26), 0.5)

        if self.show_help:
            put_text(out, "1 finger: DRAW | 2 fingers: SELECT | 3 fingers: ERASE | "
                          "Palm: PAUSE | Fist (hold): CLEAR", (15, h - 38), 0.5)
            put_text(out, "Q quit | C clear | S save | Z undo | +/- brush | 1-8 color | "
                          "B background | K skeleton | H help | F fullscreen", (15, h - 14), 0.5)

        if time.monotonic() < self.toast_until:
            (tw, _), _ = cv2.getTextSize(self.toast_text, FONT, 0.9, 2)
            put_text(out, self.toast_text, ((w - tw) // 2, self.toolbar_h + 60), 0.9, GREEN, 2)

    def draw_skeleton(self, out, hand, w, h):
        pts = [self.map_point(p.x, p.y, w, h) for p in hand]
        for a, b in HAND_CONNECTIONS:
            cv2.line(out, pts[a], pts[b], (0, 200, 0), 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(out, p, 3, GREEN, -1)

    def draw_cursor(self, out, cursor, gesture):
        color = COLORS[self.selected_color][1]
        if gesture == "DRAW":
            r = max(self.brush // 2, 2)
            cv2.circle(out, cursor, r + 4, WHITE, 2, cv2.LINE_AA)
            cv2.circle(out, cursor, r, color, -1, cv2.LINE_AA)
        elif gesture == "ERASE":
            cv2.circle(out, cursor, self.eraser_radius, RED, 2, cv2.LINE_AA)
        elif gesture == "SELECT":
            cv2.circle(out, cursor, 14, CYAN, 2, cv2.LINE_AA)
            cv2.circle(out, cursor, 3, CYAN, -1, cv2.LINE_AA)
        else:
            cv2.circle(out, cursor, 7, (160, 160, 160), 2, cv2.LINE_AA)

    # ---------- main loop ----------
    def run(self):
        ensure_model()

        BaseOptions = mp.tasks.BaseOptions
        Vision = mp.tasks.vision
        options = Vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=Vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        cap = cv2.VideoCapture(CAMERA_INDEX)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            print("Camera could not be opened")
            return

        win = "AirDraw Pro"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(win, self.on_mouse)

        point_filter = PointFilter()
        history = deque(maxlen=6)
        stable = "NONE"
        draw_miss = erase_miss = 0
        prev_draw = None
        prev_erase = None
        fist_start = None
        fist_done = False
        last_ts = 0
        fps, t_prev = 0.0, time.monotonic()

        print(__doc__)

        with Vision.HandLandmarker.create_from_options(options) as detector:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Camera frame unavailable")
                    break
                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]

                if self.painter is None or self.painter.mask.shape != (h, w):
                    self.painter = Painter(w, h)
                    self.buttons, self.toolbar_h = build_toolbar(w)

                now = time.monotonic()
                fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
                t_prev = now

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts = max(int(now * 1000), last_ts + 1)  # must strictly increase
                last_ts = ts
                result = detector.detect_for_video(image, ts)

                gesture = "NONE"
                cursor = None
                hand = None
                hover_progress = 0.0

                if result.hand_landmarks:
                    hand = result.hand_landmarks[0]
                    raw = recognize_gesture(hand)
                    history.append(raw)
                    gname, votes = Counter(history).most_common(1)[0]
                    if votes >= 4 or len(history) < 4:
                        stable = gname
                    gesture = stable

                    tip = hand[8]
                    cursor = point_filter(self.map_point(tip.x, tip.y, w, h), now)
                    in_toolbar = cursor[1] <= self.toolbar_h
                    color = COLORS[self.selected_color][1]

                    draw_miss = 0 if raw == "DRAW" else draw_miss + 1
                    erase_miss = 0 if raw == "ERASE" else erase_miss + 1

                    # ---- DRAW ----
                    if stable == "DRAW" and draw_miss < 2 and not in_toolbar:
                        if prev_draw is None:
                            self.painter.snapshot()
                            prev_draw = cursor
                        self.painter.stroke(prev_draw, cursor, color, self.brush)
                        prev_draw = cursor
                    else:
                        prev_draw = None

                    # ---- ERASE ----
                    if stable == "ERASE" and erase_miss < 2 and not in_toolbar:
                        if prev_erase is None:
                            self.painter.snapshot()
                            prev_erase = cursor
                        self.painter.erase(prev_erase, cursor, self.eraser_radius)
                        prev_erase = cursor
                    else:
                        prev_erase = None

                    # ---- FIST -> CLEAR ----
                    if stable == "FIST":
                        if fist_start is None:
                            fist_start = now
                        if now - fist_start >= FIST_CLEAR_SECONDS and not fist_done:
                            if self.painter.clear():
                                self.toast("Cleared (Z to undo)")
                            fist_done = True
                    else:
                        fist_start = None
                        fist_done = False

                    # ---- SELECT -> dwell on toolbar buttons ----
                    idx = self.hit_test(cursor) if stable == "SELECT" else None
                    if idx is not None:
                        if idx != self.hover_idx:
                            self.hover_idx, self.hover_start, self.hover_fired = idx, now, False
                        hover_progress = (now - self.hover_start) / DWELL_SECONDS
                        if hover_progress >= 1 and not self.hover_fired:
                            btn = self.buttons[idx]
                            self.do_button(btn)
                            if btn.kind in REPEAT_ACTIONS:
                                self.hover_start = now
                            else:
                                self.hover_fired = True
                    else:
                        self.hover_idx = None
                else:
                    # hand lost
                    history.clear()
                    stable = "NONE"
                    point_filter.reset()
                    prev_draw = prev_erase = None
                    fist_start, fist_done = None, False
                    self.hover_idx = None

                # ---------- render ----------
                if self.bg_mode == 0:
                    base = frame
                else:
                    base = np.full_like(frame, 255 if self.bg_mode == 1 else 20)
                out = self.painter.composite(base)

                if hand is not None and self.show_skeleton:
                    self.draw_skeleton(out, hand, w, h)
                if cursor is not None:
                    self.draw_cursor(out, cursor, gesture)

                if fist_start is not None and not fist_done:
                    prog = min((now - fist_start) / FIST_CLEAR_SECONDS, 1.0)
                    bx, by = w // 2 - 120, h // 2
                    cv2.rectangle(out, (bx, by), (bx + 240, by + 18), (50, 50, 50), -1)
                    cv2.rectangle(out, (bx, by), (bx + int(240 * prog), by + 18), RED, -1)
                    put_text(out, "HOLD TO CLEAR", (bx + 40, by - 10), 0.7, RED, 2)

                self.draw_toolbar(out, hover_progress)
                self.draw_hud(out, gesture, fps)
                cv2.imshow(win, out)

                # ---------- keyboard ----------
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord("c"):
                    self.toast("Cleared (Z to undo)" if self.painter.clear() else "Already empty")
                elif key == ord("s"):
                    self.save()
                elif key == ord("z"):
                    self.toast("Undo" if self.painter.undo() else "Nothing to undo")
                elif key in (ord("+"), ord("=")):
                    self.brush = min(BRUSH_MAX, self.brush + 2)
                elif key in (ord("-"), ord("_")):
                    self.brush = max(BRUSH_MIN, self.brush - 2)
                elif key == ord("b"):
                    self.bg_mode = (self.bg_mode + 1) % 3
                elif key == ord("k"):
                    self.show_skeleton = not self.show_skeleton
                elif key == ord("h"):
                    self.show_help = not self.show_help
                elif key == ord("f"):
                    self.fullscreen = not self.fullscreen
                    cv2.setWindowProperty(
                        win, cv2.WND_PROP_FULLSCREEN,
                        cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL)
                elif ord("1") <= key <= ord("8"):
                    self.selected_color = key - ord("1")

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    AirDraw().run()
