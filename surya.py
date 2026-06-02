# -*- coding: utf-8 -*-
"""
Hand Mouse Controller - Simple & Smooth Edition
================================================
Python 3.x + MediaPipe 0.10.x

Features:
  - Mouse Move (index finger)
  - Left Click (quick pinch)
  - Right Click (index + middle up, close together)
  - Drag & Drop (pinch hold ~0.8s)
  - Scroll (fist gesture, move hand up/down)

Install:
    pip install mediapipe opencv-python pyautogui numpy

Run:
    python surya.py

Keys:
    Q = Quit
"""

import cv2
import pyautogui
import math
import os
import sys
import time
import json
import numpy as np
from collections import deque

# ── Config ────────────────────────────────────────────────────────────────────
SMOOTH        = 0.6      # EMA smoothing (0=raw, 1=frozen). Higher = smoother
DEAD_ZONE     = 6        # Pixels: ignore tiny tremors
PINCH_THRESH  = 0.048    # Thumb-Index distance to detect pinch
DRAG_FRAMES   = 22       # Hold pinch this many frames to start drag (~0.7s)
MARGIN        = 0.12     # Camera edge margin (inactive zone)
SCROLL_SPEED  = 400      # Scroll multiplier (lower = slower scroll)
CAM_W, CAM_H  = 640, 480
FIST_FRAMES   = 8        # Frames fist must be held before scroll activates
FIST_EDGE     = 0.80     # If palm Y > this value, ignore fist (hand near bottom edge → taskbar zone)

# Hand landmark connections for drawing
CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]
TIPS = {4, 8, 12, 16, 20}

# ── Model ─────────────────────────────────────────────────────────────────────
MODEL_FILE = "hand_landmarker.task"
MODEL_URL  = ("https://storage.googleapis.com/mediapipe-models/"
              "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")

if not os.path.exists(MODEL_FILE):
    print("Downloading model (~8MB)...")
    try:
        import urllib.request
        urllib.request.urlretrieve(MODEL_URL, MODEL_FILE)
        print("Download complete!")
    except Exception as e:
        print(f"Download failed: {e}")
        sys.exit(1)

# ── MediaPipe ─────────────────────────────────────────────────────────────────
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision

_opts = mp_vision.HandLandmarkerOptions(
    base_options=mp_tasks.BaseOptions(model_asset_path=MODEL_FILE),
    running_mode=mp_vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.6,
)
detector = mp_vision.HandLandmarker.create_from_options(_opts)
print("Hand detector ready!")

# ── PyAutoGUI ─────────────────────────────────────────────────────────────────
pyautogui.FAILSAFE = True
pyautogui.PAUSE    = 0
SW, SH = pyautogui.size()
print(f"Screen: {SW}x{SH}")

# ── Camera ────────────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Camera not found!")
    sys.exit(1)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
cap.set(cv2.CAP_PROP_FPS, 30)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

print("\nGESTURES:")
print("  Index finger up       -> Move mouse")
print("  Quick pinch           -> Left click")
print("  Pinch hold ~0.7s      -> Drag & Drop")
print("  Index + Middle up     -> Right click")
print("  Fist (move up/down)   -> Scroll")
print("  Q key                 -> Quit\n")


# ── Helpers ───────────────────────────────────────────────────────────────────
def dist2d(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)

def fingers_up(lms):
    """Returns [thumb, index, middle, ring, pinky] as True/False."""
    tips  = [4, 8, 12, 16, 20]
    bends = [3, 6, 10, 14, 18]
    up = [lms[tips[0]].x < lms[bends[0]].x]  # Thumb
    for i in range(1, 5):
        up.append(lms[tips[i]].y < lms[bends[i]].y)
    return up

def map_to_screen(val):
    """Map camera coord [margin, 1-margin] -> [0, 1] screen coord."""
    return float(np.clip((val - MARGIN) / (1.0 - 2 * MARGIN), 0.0, 1.0))

def draw_panel(img, x1, y1, x2, y2, color=(10, 14, 28), alpha=0.78, radius=8):
    """Draw semi-transparent rounded rectangle."""
    H, W = img.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W, x2), min(H, y2)
    if x2 <= x1 or y2 <= y1:
        return
    ov = img.copy()
    r  = min(radius, (x2-x1)//2, (y2-y1)//2)
    cv2.rectangle(ov, (x1+r, y1), (x2-r, y2), color, -1)
    cv2.rectangle(ov, (x1, y1+r), (x2, y2-r), color, -1)
    for cx, cy in [(x1+r,y1+r),(x2-r,y1+r),(x1+r,y2-r),(x2-r,y2-r)]:
        cv2.circle(ov, (cx, cy), r, color, -1)
    cv2.addWeighted(ov, alpha, img, 1-alpha, 0, img)

def draw_hand(frame, lms, fw, fh, drag=False):
    pts      = [(int(lm.x*fw), int(lm.y*fh)) for lm in lms]
    bone_col = (255, 160, 50) if drag else (60, 180, 255)
    for a, b in CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], bone_col, 2, cv2.LINE_AA)
    for i, pt in enumerate(pts):
        if i in TIPS:
            tip_col = (255, 200, 60) if drag else (0, 240, 255)
            cv2.circle(frame, pt, 7, tip_col, -1, cv2.LINE_AA)
            cv2.circle(frame, pt, 7, (255,255,255), 1, cv2.LINE_AA)
        else:
            cv2.circle(frame, pt, 3, (170, 170, 240), -1, cv2.LINE_AA)

def label(frame, text, x, y, color=(200, 255, 180)):
    tw = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)[0][0]
    draw_panel(frame, x-6, y-20, x+tw+8, y+6, alpha=0.82)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)


# ── State ─────────────────────────────────────────────────────────────────────
# Smoothed cursor position (EMA)
cx_smooth, cy_smooth = SW / 2.0, SH / 2.0
initialized = False

# Click / drag
click_cd      = 0      # Left click cooldown (frames)
click_flash   = 0      # Visual feedback timer
rclick_cd     = 0      # Right click cooldown
drag_active   = False
drag_cnt      = 0      # Count frames pinch held
pinch_buf     = deque(maxlen=4)  # Smooth pinch detection

# Scroll
scroll_active = False
prev_palm_y   = 0.5
scroll_delta  = 0.0
fist_cnt      = 0    # Frames fist has been held (prevents false triggers)

# FPS
fps_hist  = deque(maxlen=60)
prev_time = time.time()
frame_ts  = 0

# Landmark buffer for smoothing (simple moving average)
lm_buf = [deque(maxlen=4) for _ in range(21)]

def smooth_landmarks(raw_lms):
    """Smooth 21 hand landmarks using a small moving average buffer."""
    for i, lm in enumerate(raw_lms):
        lm_buf[i].append((lm.x, lm.y, lm.z))
    out = []
    for i in range(21):
        xs = [p[0] for p in lm_buf[i]]
        ys = [p[1] for p in lm_buf[i]]
        zs = [p[2] for p in lm_buf[i]]
        out.append(type('LM', (), {
            'x': float(np.mean(xs)),
            'y': float(np.mean(ys)),
            'z': float(np.mean(zs)),
        })())
    return out

def reset_lm_buf():
    for b in lm_buf:
        b.clear()


# ── Main Loop ─────────────────────────────────────────────────────────────────
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame    = cv2.flip(frame, 1)
    fh, fw   = frame.shape[:2]
    frame_ts += 33  # Advance timestamp ~30fps

    # ── Detect ────────────────────────────────────────────────────────────────
    rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect_for_video(mp_img, frame_ts)

    # ── FPS ───────────────────────────────────────────────────────────────────
    now       = time.time()
    fps       = 1.0 / max(now - prev_time, 0.001)
    prev_time = now
    fps_hist.append(fps)
    avg_fps   = int(np.mean(fps_hist))

    # ── Cooldowns ─────────────────────────────────────────────────────────────
    if click_cd    > 0: click_cd    -= 1
    if click_flash > 0: click_flash -= 1
    if rclick_cd   > 0: rclick_cd   -= 1

    # ── Top HUD ───────────────────────────────────────────────────────────────
    draw_panel(frame, 0, 0, fw, 48, color=(8, 12, 24), radius=0, alpha=0.82)

    # Title
    cv2.putText(frame, "Hand Mouse", (10, 19),
                cv2.FONT_HERSHEY_DUPLEX, 0.6, (70, 215, 255), 1, cv2.LINE_AA)

    # FPS counter
    fps_col = (60, 220, 90) if avg_fps >= 25 else (60, 180, 255) if avg_fps >= 15 else (80, 80, 255)
    cv2.putText(frame, f"{avg_fps} fps", (fw - 68, 19),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, fps_col, 1, cv2.LINE_AA)

    # Active zone rectangle (visual guide)
    z_x1 = int(fw * MARGIN);   z_y1 = int(fh * MARGIN)
    z_x2 = int(fw * (1-MARGIN)); z_y2 = int(fh * (1-MARGIN))
    cv2.rectangle(frame, (z_x1, z_y1), (z_x2, z_y2), (50, 200, 120), 1, cv2.LINE_AA)
    cv2.putText(frame, "Active Zone", (z_x1+4, z_y1-4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (50, 200, 120), 1)

    # ── Hand Processing ───────────────────────────────────────────────────────
    if result.hand_landmarks:
        raw_lms = result.hand_landmarks[0]
        lms     = smooth_landmarks(raw_lms)

        draw_hand(frame, lms, fw, fh, drag=drag_active)

        f   = fingers_up(lms)
        idx = lms[8]   # Index tip
        thb = lms[4]   # Thumb tip
        mid = lms[12]  # Middle tip
        plm = lms[9]   # Palm center

        # ── Mouse Move — only index finger up ─────────────────────────────────
        if f[1] and not f[2] and not f[3] and not f[4] and not drag_active:
            # Map hand position to screen
            rx = map_to_screen(idx.x)
            ry = map_to_screen(idx.y)
            tx = rx * SW
            ty = ry * SH

            # EMA smoothing
            if not initialized:
                cx_smooth, cy_smooth = tx, ty
                initialized = True
            else:
                cx_smooth = SMOOTH * cx_smooth + (1 - SMOOTH) * tx
                cy_smooth = SMOOTH * cy_smooth + (1 - SMOOTH) * ty

            nx, ny = int(cx_smooth), int(cy_smooth)

            # Dead zone — only move if cursor moved enough
            cur_x, cur_y = pyautogui.position()
            if abs(nx - cur_x) > DEAD_ZONE or abs(ny - cur_y) > DEAD_ZONE:
                pyautogui.moveTo(nx, ny)

            # Cursor highlight on hand
            ix, iy = int(idx.x*fw), int(idx.y*fh)
            cv2.circle(frame, (ix, iy), 18, (0, 255, 130), 1, cv2.LINE_AA)
            label(frame, "MOVE", ix-20, iy-24, (0, 255, 130))

        elif not drag_active:
            initialized = False

        # ── Pinch Detection ───────────────────────────────────────────────────
        pinch_dist = dist2d(thb, idx)
        pinch_buf.append(pinch_dist)
        avg_pinch  = sum(pinch_buf) / len(pinch_buf)

        if avg_pinch < PINCH_THRESH:
            drag_cnt += 1

            # Activate drag after holding pinch long enough
            if drag_cnt >= DRAG_FRAMES and not drag_active:
                drag_active = True
                pyautogui.mouseDown()

            if drag_active:
                # Move while dragging
                rx = map_to_screen(idx.x)
                ry = map_to_screen(idx.y)
                cx_smooth = SMOOTH * cx_smooth + (1 - SMOOTH) * (rx * SW)
                cy_smooth = SMOOTH * cy_smooth + (1 - SMOOTH) * (ry * SH)
                pyautogui.moveTo(int(cx_smooth), int(cy_smooth))

                ix, iy = int(idx.x*fw), int(idx.y*fh)
                cv2.circle(frame, (ix, iy), 22, (255, 150, 40), 2, cv2.LINE_AA)
                label(frame, "DRAG", ix-20, iy-30, (255, 150, 40))

        else:
            if drag_active:
                # Release drag
                drag_active = False
                drag_cnt    = 0
                pyautogui.mouseUp()
                initialized = False
                label(frame, "DROP", int(idx.x*fw)-20, int(idx.y*fh)-30, (100, 255, 100))

            elif 0 < drag_cnt < DRAG_FRAMES and click_cd == 0:
                # Quick pinch = left click
                pyautogui.click()
                click_cd    = 18
                click_flash = 14

            drag_cnt = 0

        # Click visual feedback
        if click_flash > 0:
            ix, iy = int(idx.x*fw), int(idx.y*fh)
            r = int(28 * click_flash / 14)
            cv2.circle(frame, (ix, iy), r, (0, 100, 255), 2, cv2.LINE_AA)
            label(frame, "CLICK!", ix-30, iy-36, (0, 130, 255))

        # ── Right Click — index + middle up, close together ───────────────────
        if (f[1] and f[2] and not f[3] and not f[4]
                and dist2d(idx, mid) < 0.04
                and rclick_cd == 0
                and not drag_active):
            pyautogui.rightClick()
            rclick_cd = 22
            ix, iy    = int(idx.x*fw), int(idx.y*fh)
            cv2.circle(frame, (ix, iy), 26, (200, 0, 255), 2, cv2.LINE_AA)
            label(frame, "RIGHT CLICK", ix-55, iy-34, (200, 0, 255))

        # ── Scroll — fist (all fingers down) move hand up/down ────────────────
        is_fist = not any(f[1:])

        # Ignore fist when hand/palm is near bottom camera edge
        # (fingers disappear below frame → false fist near taskbar)
        near_bottom_edge = plm.y > FIST_EDGE

        if is_fist and not near_bottom_edge:
            fist_cnt += 1
        else:
            # Reset fist counter when gesture breaks or near edge
            fist_cnt = 0

        # Only activate scroll after fist held for FIST_FRAMES (avoids flicker)
        if fist_cnt >= FIST_FRAMES:
            palm_y = plm.y
            if scroll_active:
                scroll_delta = palm_y - prev_palm_y
                if abs(scroll_delta) > 0.005:
                    pyautogui.scroll(int(scroll_delta * -SCROLL_SPEED))
            scroll_active = True
            prev_palm_y   = palm_y
            arrow = "UP" if scroll_delta < 0 else "DOWN"
            px_, py_ = int(plm.x*fw), int(plm.y*fh)
            label(frame, f"SCROLL {arrow}", px_-50, py_-30, (255, 210, 50))
        else:
            scroll_active = False
            scroll_delta  = 0.0

        # ── Bottom status bar ─────────────────────────────────────────────────
        lbls = ["THB", "IDX", "MID", "RNG", "PNK"]
        bx, by = 5, fh - 30
        draw_panel(frame, bx-2, by-18, bx + len(lbls)*52, fh-4, radius=6, alpha=0.80)
        for i, (lbl, on) in enumerate(zip(lbls, f)):
            col = (50, 230, 140) if on else (55, 55, 85)
            cv2.putText(frame, lbl, (bx+8+i*52, by),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.37, col, 1)

    else:
        # ── No hand detected ──────────────────────────────────────────────────
        initialized   = False
        scroll_active = False
        scroll_delta  = 0.0
        reset_lm_buf()
        if drag_active:
            pyautogui.mouseUp()
            drag_active = False
            drag_cnt    = 0

        draw_panel(frame, fw//2-170, fh//2-18, fw//2+170, fh//2+14, radius=10, alpha=0.82)
        cv2.putText(frame, "Show hand in camera...",
                    (fw//2-155, fh//2+4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (100, 150, 255), 1, cv2.LINE_AA)

    # ── Gesture Guide (bottom-right) ──────────────────────────────────────────
    guide_lines = [
        "Index up    -> Move",
        "Pinch quick -> Click",
        "Pinch hold  -> Drag",
        "2 fingers   -> RClick",
        "Fist up/dn  -> Scroll",
    ]
    gx = fw - 195
    draw_panel(frame, gx-4, fh-118, fw-4, fh-4, radius=8, alpha=0.75)
    for i, g in enumerate(guide_lines):
        cv2.putText(frame, g, (gx, fh-100+i*19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.31, (130, 160, 210), 1)

    # ── Status line ───────────────────────────────────────────────────────────
    status = ""
    if drag_active:
        status = "DRAGGING..."
    elif click_flash > 0:
        status = "CLICKED"
    if status:
        tw = cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)[0][0]
        draw_panel(frame, 5, 50, tw+24, 76, radius=6, alpha=0.82)
        cv2.putText(frame, status, (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 255, 180), 1, cv2.LINE_AA)

    cv2.imshow("Hand Mouse  |  Q = Quit", frame)

    key = cv2.waitKey(1) & 0xFF
    if key in [ord('q'), ord('Q')]:
        break

# ── Cleanup ───────────────────────────────────────────────────────────────────
if drag_active:
    pyautogui.mouseUp()
cap.release()
detector.close()
cv2.destroyAllWindows()
print("Closed. Bye!")