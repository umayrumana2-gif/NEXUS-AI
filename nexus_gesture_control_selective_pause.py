import os
# Reduce noisy native MediaPipe/Glog warnings before importing the runtime.
os.environ["GLOG_" + "minloglevel"] = "2"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import time
import math
import subprocess
import threading
import urllib.request
import urllib.error
import ctypes
import cv2
import mediapipe as mp
import numpy as np
import pyautogui

# ---------------- SETTINGS ----------------

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/"
    "hand_landmarker.task"
)
MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "hand_landmarker.task"
)

CAMERA_INDEX = 0
CAMERA_WIDTH = 960
CAMERA_HEIGHT = 540
CAMERA_FULLSCREEN = False  # Compact preview so the real mouse can rest on your document / browser

# Cursor / pinch click copied from the supplied gesture-control code
MOUSE_SMOOTHING = 0.65
PINCH_DISTANCE = 0.085
CLICK_COOLDOWN = 0.20
DOUBLE_CLICK_WINDOW = 0.65

# Scroll – prefer smooth document scroll; slap needs a clear fast flick
SCROLL_DEAD_ZONE = 0.0015
SCROLL_SENSITIVITY = 1600
SCROLL_MAX_STEP = 6

# Slap (app / desktop switch) – easier thresholds so left/right/up/down work reliably
SLAP_DISTANCE = 0.14  # smaller movement needed
SLAP_MIN_SPEED = 0.40  # lower speed required
SLAP_COOLDOWN = 0.70
SLAP_WINDOW = 0.60  # slightly longer recognition window

# Fist (switch back)
FIST_HOLD = 0.55
FIST_COOLDOWN = 0.90

# Volume
VOLUME_HOLD = 0.40
VOLUME_COOLDOWN = 0.55

# Brightness – ✌🏻 peace sign + move hand up/down
BRIGHTNESS_DEAD_ZONE = 0.022
BRIGHTNESS_COOLDOWN = 0.40
BRIGHTNESS_STEP = 10

MIRROR_CAMERA = True

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0
SCREEN_WIDTH, SCREEN_HEIGHT = pyautogui.size()


# ---------------- MODEL ----------------

def ensure_model():
    if os.path.isfile(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 1_000_000:
        return True
    if os.path.exists(MODEL_PATH):
        try:
            os.remove(MODEL_PATH)
        except OSError:
            pass
    temp_path = MODEL_PATH + ".download"
    print("Downloading MediaPipe hand model (first run only)...")
    try:
        urllib.request.urlretrieve(MODEL_URL, temp_path)
        if not os.path.isfile(temp_path) or os.path.getsize(temp_path) < 1_000_000:
            raise RuntimeError("Downloaded model is missing or too small.")
        os.replace(temp_path, MODEL_PATH)
        print("Model downloaded successfully.")
        return True
    except (OSError, RuntimeError, ValueError, urllib.error.URLError) as exc:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass
        print(f"MODEL ERROR: {exc}")
        return False


# ---------------- BRIGHTNESS ----------------

_brightness: dict = {
    "backend": None,
    "value": 50,
    "last_set": 0.0,
    "busy": False,
}


def _init_brightness():
    # Method 1: screen_brightness_control (best)
    try:
        import screen_brightness_control as brightness_ctl  # type: ignore
        levels = brightness_ctl.get_brightness()
        if isinstance(levels, (list, tuple)):
            levels = levels[0] if levels else 50
        _brightness["backend"] = "sbc"
        _brightness["value"] = int(levels) if levels is not None else 50
        print(f"[OK] Brightness backend: screen_brightness_control ({_brightness['value']}%)")
        return
    except ImportError:
        print("[!] screen_brightness_control not installed.")
        print("    Run:  pip install screen_brightness_control")
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        print(f"[!] screen_brightness_control failed: {exc}")

    # Method 2: Windows WMI (laptop built-in screen only)
    if os.name == "nt":
        try:
            out = subprocess.check_output(
                [
                    "powershell", "-NoProfile", "-Command",
                    "$b = Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightness "
                    "-ErrorAction Stop; $b.CurrentBrightness"
                ],
                stderr=subprocess.STDOUT,
                timeout=4,
                text=True,
            )
            lines = [ln.strip() for ln in out.strip().splitlines() if ln.strip().isdigit()]
            if not lines:
                raise RuntimeError(out.strip()[:200] or "empty WMI response")
            val = int(lines[-1])
            _brightness["backend"] = "wmi"
            _brightness["value"] = val
            print(f"[OK] Brightness backend: Windows WMI ({val}%)")
            return
        except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as exc:
            print(f"[!] Windows WMI brightness failed: {exc}")

    _brightness["backend"] = None
    print("[X] Brightness unavailable. Install with:")
    print("    pip install screen_brightness_control")
    print("    Then restart this program.")


def _apply_brightness(level):
    level = max(0, min(100, int(level)))
    backend = _brightness["backend"]
    try:
        if backend == "sbc":
            import screen_brightness_control as brightness_ctl
            # force=True helps on some hardware
            try:
                brightness_ctl.set_brightness(level, force=True)
            except TypeError:
                brightness_ctl.set_brightness(level)
            _brightness["value"] = level
        elif backend == "wmi":
            subprocess.check_call(
                [
                    "powershell", "-NoProfile", "-Command",
                    "$m = Get-CimInstance -Namespace root/WMI "
                    "-ClassName WmiMonitorBrightnessMethods -ErrorAction Stop; "
                    f"$m.WmiSetBrightness(1, {level})"
                ],
                stderr=subprocess.DEVNULL,
                timeout=4,
            )
            _brightness["value"] = level
    except (OSError, RuntimeError, ValueError, TypeError, subprocess.SubprocessError) as exc:
        print(f"Brightness set error: {exc}")
    finally:
        _brightness["busy"] = False


def change_brightness(delta):
    if _brightness["backend"] is None:
        return None
    now = time.monotonic()
    if _brightness["busy"] or now - _brightness["last_set"] < BRIGHTNESS_COOLDOWN:
        return None

    new_level = max(0, min(100, _brightness["value"] + delta))
    if new_level == _brightness["value"]:
        return new_level

    _brightness["busy"] = True
    _brightness["last_set"] = now
    _brightness["value"] = new_level
    threading.Thread(target=_apply_brightness, args=(new_level,), daemon=True).start()
    return new_level


# ---------------- HELPERS ----------------

def finger_is_up(hand, tip, pip):
    return hand[tip].y < hand[pip].y


def fingers_state(hand):
    return (
        finger_is_up(hand, 8, 6),  # index
        finger_is_up(hand, 12, 10),  # middle
        finger_is_up(hand, 16, 14),  # ring
        finger_is_up(hand, 20, 18),  # pinky
    )


def is_open_palm(hand):
    return all(fingers_state(hand))


def is_fist(hand):
    return not any(fingers_state(hand))


def is_brightness_pose(hand):
    """Index + middle extended, ring + pinky folded."""
    i, m, r, p = fingers_state(hand)
    return i and m and not r and not p


def thumb_volume(hand):
    i, m, r, p = fingers_state(hand)
    if any((i, m, r, p)):
        return None
    if hand[4].y < hand[3].y - 0.045:
        return "up"
    if hand[4].y > hand[3].y + 0.045:
        return "down"
    return None


def pinch_dist(hand):
    return math.hypot(hand[4].x - hand[8].x, hand[4].y - hand[8].y)


def palm_center(hand):
    ids = (0, 5, 9, 13, 17)
    return (
        sum(hand[i].x for i in ids) / 5.0,
        sum(hand[i].y for i in ids) / 5.0,
    )


def move_cursor(hand, state):
    """Simple EMA-smoothed cursor (extracted from the second gesture script)."""
    # Frame is already mirrored, so landmarks match screen orientation.
    # Map full [0,1] normalized coordinates directly to screen pixels.
    target_x = np.interp(hand[8].x, [0.0, 1.0], [0, SCREEN_WIDTH - 1])
    target_y = np.interp(hand[8].y, [0.0, 1.0], [0, SCREEN_HEIGHT - 1])

    if state["smooth_x"] is None:
        state["smooth_x"], state["smooth_y"] = target_x, target_y
    else:
        state["smooth_x"] += (target_x - state["smooth_x"]) * MOUSE_SMOOTHING
        state["smooth_y"] += (target_y - state["smooth_y"]) * MOUSE_SMOOTHING

    pyautogui.moveTo(
        int(max(0, min(SCREEN_WIDTH - 1, state["smooth_x"]))),
        int(max(0, min(SCREEN_HEIGHT - 1, state["smooth_y"]))),
        _pause=False,
    )


def get_handedness(results, index):
    try:
        if results.handedness and index < len(results.handedness):
            cats = results.handedness[index]
            if cats:
                return cats[0].category_name
    except (AttributeError, IndexError, TypeError):
        pass
    return None


# ---------------- TWO-HAND AIR TYPING (PHONE-STYLE KEYBOARD) ----------------
# Phone-like layout with two pages:
#   LETTERS page (default):
#     QWERTY rows + bottom action bar:  123 | SPACE | BACKSPACE | ENTER
#   NUMBERS / SYMBOLS page (tap 123):
#     1-0 + specials  ? ! ; : " ' * ) ( + - & _ $ # @
#     bottom:  ABC | SPACE | BACKSPACE | ENTER
# Pinch / click / slap / volume / brightness are fully disabled while typing.
# CLOSE GESTURE: hold BOTH fists for ~0.9 s  →  exit air typing instantly.

AIR_TYPE_ENTER_HOLD = 0.45
AIR_TYPE_EXIT_HOLD = 1.20
AIR_KEY_COOLDOWN = 0.18
AIR_FINGER_COOLDOWN = 0.25
# Only INDEX aims; only PINCH types. Other fingers ignored.
AIR_PINCH_DISTANCE = 0.085
AIR_CLOSE_FIST_HOLD = 0.90
_AIR_TARGET_HWND = None

# Special symbols shown on the numbers page
AIR_SYMBOLS = list("?!;:\"'*()(+-&_$#@")


def _key_from_row(x, row, x0=0.04, x1=0.96, gap_ratio=0.22):
    """
    Map x to a letter in `row` with explicit gaps between keys.
    gap_ratio = fraction of each slot that is dead-zone (so spread fingers
    land on different letters instead of the same crowded middle).
    """
    n = len(row)
    usable = x1 - x0
    slot_w = usable / n
    # active portion of each slot (centred)
    active = slot_w * (1.0 - gap_ratio)
    pad = (slot_w - active) / 2.0
    rel = x - x0
    if rel < 0 or rel > usable:
        return None
    idx = int(rel / slot_w)
    idx = max(0, min(n - 1, idx))
    # check we are inside the active centre of the slot, not the gap
    local = rel - idx * slot_w
    if local < pad or local > pad + active:
        return None
    return row[idx]


def _air_key_at_position(x, y, page="letters"):
    """
    Phone-style keyboard with large keys and finger-spacing gaps.

    LETTERS page:
      Row1  0.10-0.26  Q W E R T Y U I O P
      Row2  0.30-0.46  A S D F G H J K L
      Row3  0.50-0.66  Z X C V B N M  (SHIFT left, CAPS right)
      Bottom (0.74 to 0.97): 123, SPACE, BACKSPACE and ENTER.

    SYMBOLS page (after tapping 123):
      Row1  0.10-0.26  1 2 3 4 5 6 7 8 9 0
      Row2  0.30-0.46  ? ! ; : quotes star and parentheses
      Row3  0.50-0.66  + - and _ $ # @
      Bottom (0.74 to 0.97): ABC, SPACE, BACKSPACE and ENTER.
    """
    x0, x1 = 0.03, 0.97
    if not (x0 <= x <= x1):
        return None

    # ---------- BOTTOM ACTION BAR (same on both pages) ----------
    if 0.74 <= y <= 0.97:
        # Four clear buttons: switch | SPACE | BACKSPACE | ENTER
        if x < 0.18:
            return "123" if page == "letters" else "ABC"
        if x < 0.62:
            return "space"
        if x < 0.81:
            return "backspace"
        return "enter"

    if page == "letters":
        # ---------- LETTERS PAGE ----------
        # Row 1: Q–P
        if 0.10 <= y < 0.26:
            return _key_from_row(x, list("qwertyuiop"), x0, x1, gap_ratio=0.22)
        # Row 2: A–L
        if 0.30 <= y < 0.46:
            return _key_from_row(x, list("asdfghjkl"), 0.06, 0.94, gap_ratio=0.24)
        # Row 3: Z–M + SHIFT / CAPS on the sides
        if 0.50 <= y < 0.66:
            if x < 0.12:
                return "SHIFT"
            if x > 0.88:
                return "CAPS"
            return _key_from_row(x, list("zxcvbnm"), 0.14, 0.86, gap_ratio=0.26)
        return None

    else:
        # ---------- NUMBERS / SYMBOLS PAGE ----------
        # Row 1: 1–0
        if 0.10 <= y < 0.26:
            return _key_from_row(x, list("1234567890"), x0, x1, gap_ratio=0.18)
        # Row 2: common punctuation
        if 0.30 <= y < 0.46:
            return _key_from_row(x, list("?!;:\"'*()"), 0.05, 0.95, gap_ratio=0.20)
        # Row 3: more symbols
        if 0.50 <= y < 0.66:
            return _key_from_row(x, list("+-&_$#@"), 0.12, 0.88, gap_ratio=0.22)
        return None


def _is_our_window_title(title: str) -> bool:
    t = (title or "").lower()
    return any(
        s in t
        for s in (
            "nexus ai gesture control",
            "python",
        )
    )


def _capture_target_window():
    """
    Remember the last real application the user was using
    (PyCharm, Word, WhatsApp, Explorer rename box, browser, etc.).
    Never stores the camera / gesture control window.
    """
    global _AIR_TARGET_HWND
    if os.name != "nt":
        return
    try:
        user32 = ctypes.windll.user32
        fg = user32.GetForegroundWindow()
        if not fg:
            return
        title_len = user32.GetWindowTextLengthW(fg)
        title_buf = ctypes.create_unicode_buffer(title_len + 1)
        user32.GetWindowTextW(fg, title_buf, title_len + 1)
        if _is_our_window_title(title_buf.value):
            return
        _AIR_TARGET_HWND = fg
    except (OSError, AttributeError, ValueError):
        pass


def _force_focus_target():
    """
    Force the last real app to the foreground so keystrokes go there.
    Works for Word, Excel, PowerPoint, PyCharm, WhatsApp, Explorer
    (folder rename), browser login fields, Notepad, etc.
    """
    global _AIR_TARGET_HWND
    if os.name != "nt" or not _AIR_TARGET_HWND:
        return False
    try:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        hwnd = _AIR_TARGET_HWND
        if not user32.IsWindow(hwnd):
            _AIR_TARGET_HWND = None
            return False

        # Restore if minimised
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE

        # AttachThreadInput trick – more reliable than bare SetForegroundWindow
        fg = user32.GetForegroundWindow()
        if fg == hwnd:
            return True

        current_thread = kernel32.GetCurrentThreadId()
        fg_thread = user32.GetWindowThreadProcessId(fg, None) if fg else 0
        target_thread = user32.GetWindowThreadProcessId(hwnd, None)

        attached_fg = False
        attached_tg = False
        if fg_thread and fg_thread != current_thread:
            attached_fg = bool(user32.AttachThreadInput(current_thread, fg_thread, True))
        if target_thread and target_thread != current_thread and target_thread != fg_thread:
            attached_tg = bool(user32.AttachThreadInput(current_thread, target_thread, True))

        user32.BringWindowToTop(hwnd)
        user32.SetForegroundWindow(hwnd)
        user32.SetFocus(hwnd)

        if attached_fg:
            user32.AttachThreadInput(current_thread, fg_thread, False)
        if attached_tg:
            user32.AttachThreadInput(current_thread, target_thread, False)

        time.sleep(0.025)
        return user32.GetForegroundWindow() == hwnd
    except (OSError, AttributeError, ValueError):
        try:
            ctypes.windll.user32.SetForegroundWindow(_AIR_TARGET_HWND)
            time.sleep(0.02)
        except (OSError, AttributeError):
            pass
        return False


def _paste_text(text):
    """Paste Unicode (emojis / math) via clipboard – works in almost every app."""
    try:
        _force_focus_target()
        import tkinter as _tk
        r = _tk.Tk()
        r.withdraw()
        r.clipboard_clear()
        r.clipboard_append(text)
        r.update()
        r.destroy()
        pyautogui.hotkey("ctrl", "v")
        return True
    except (OSError, RuntimeError, ValueError, ImportError):
        try:
            pyautogui.write(text, interval=0)
            return True
        except (OSError, RuntimeError, ValueError, pyautogui.FailSafeException):
            return False


def _emit_air_key(key, shift=False, caps=False):
    """
    Send a keystroke into whatever app the user was last using:
    PyCharm, WhatsApp, Word, Excel, PowerPoint, folder rename, login fields, etc.
    """
    try:
        _force_focus_target()

        if key == "space":
            pyautogui.press("space")
        elif key == "backspace":
            pyautogui.press("backspace")
        elif key == "enter":
            pyautogui.press("enter")
        elif key == "copy":
            pyautogui.hotkey("ctrl", "c")
        elif key == "paste":
            pyautogui.hotkey("ctrl", "v")
        elif key == "undo":
            pyautogui.hotkey("ctrl", "z")
        elif key == "redo":
            pyautogui.hotkey("ctrl", "y")
        elif len(key) == 1 and key.isalpha():
            char = key.upper() if (shift or caps) else key.lower()
            pyautogui.write(char, interval=0)
        else:
            # Numbers, punctuation and symbols
            try:
                pyautogui.write(key, interval=0)
            except (OSError, RuntimeError, ValueError):
                _paste_text(key)
        return True
    except (OSError, RuntimeError, ValueError, pyautogui.FailSafeException) as exc:
        print(f"[AIR TYPING] Could not send key {key!r}: {exc}")
        return False


def process_air_typing(hands, results, state, now):
    """
    Reliable two-hand air typing with pure fingertip TAP.
    - Both hands visible ≥ 0.6 s  → enter typing mode
    - Downward tap of any fingertip over the 3-zone keyboard → type that key
    - Both fists held ≥ 0.9 s    → CLOSE / exit typing immediately
    - Hide one hand ≥ 1.2 s      → also exit (backup)
    While active or entering, ALL other gestures (pinch, click, slap, volume…)
    are completely suppressed so you never get accidental clicks.
    """
    typing = state["air_typing"]
    n_hands = len(hands)

    # ---------- CLOSE GESTURE: both fists ----------
    if n_hands >= 2 and typing.get("active"):
        both_fists = all(is_fist(h) for h in hands[:2])
        if both_fists:
            if typing.get("close_fist_since") is None:
                typing["close_fist_since"] = now
            elif now - typing["close_fist_since"] >= AIR_CLOSE_FIST_HOLD:
                typing["active"] = False
                typing["previous_y"] = {}
                typing["finger_last_key"] = {}
                typing["close_fist_since"] = None
                typing["both_since"] = None
                typing["missing_since"] = None
                print("[AIR TYPING] Closed by both-fists gesture — gesture controls restored.")
                return False
        else:
            typing["close_fist_since"] = None
    else:
        typing["close_fist_since"] = None

    if n_hands >= 2:
        typing["missing_since"] = None
        if not typing["active"]:
            if typing["both_since"] is None:
                typing["both_since"] = now
            elif now - typing["both_since"] >= AIR_TYPE_ENTER_HOLD:
                typing["active"] = True
                typing["previous_y"] = {}
                typing["finger_last_key"] = {}
                typing["last_key"] = 0.0
                typing["last_typed"] = None
                typing["word_buffer"] = ""
                typing["shift"] = False
                typing["caps"] = False
                typing["page"] = "letters"
                _capture_target_window()
                _force_focus_target()
                # Bring the webcam overlay keyboard back if the user minimized it
                try:
                    cv2.setWindowProperty(
                        "NEXUS AI Gesture Control",
                        cv2.WND_PROP_TOPMOST,
                        1,
                    )
                    # On Windows this also restores a minimized window
                    if os.name == "nt":
                        import ctypes
                        hwnd = ctypes.windll.user32.FindWindowW(None, "NEXUS AI Gesture Control")
                        if hwnd:
                            ctypes.windll.user32.ShowWindow(hwnd, 9)  # SW_RESTORE
                            ctypes.windll.user32.SetWindowPos(
                                hwnd, -1, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0040
                            )
                except (OSError, AttributeError, ValueError):
                    pass
                print(
                    "[AIR TYPING] ACTIVE — INDEX aims, PINCH types. Other fingers rest. Both fists close.")
        if typing["active"]:
            # INDEX finger aims at the key; PINCH (thumb+index) types it.
            # Middle / ring / pinky are ignored — they can rest freely.
            prev_pinch = typing.setdefault("pinch_was", {})
            finger_last = typing.setdefault("finger_last_key", {})

            current_page = typing.get("page", "letters")

            for index, hand in enumerate(hands[:2]):
                side = get_handedness(results, index) or ("Left" if index == 0 else "Right")
                ident = f"{side}:index"
                tip = hand[8]  # INDEX only
                key = _air_key_at_position(tip.x, tip.y, page=current_page)
                pinching = pinch_dist(hand) < AIR_PINCH_DISTANCE
                was = prev_pinch.get(ident, False)
                last_finger = finger_last.get(ident, 0.0)

                if (pinching and not was and key is not None
                        and now - last_finger >= AIR_FINGER_COOLDOWN
                        and now - typing["last_key"] >= AIR_KEY_COOLDOWN):

                    if key == "SHIFT":
                        typing["shift"] = not typing.get("shift", False)
                        typing["last_typed"] = "SHIFT ON" if typing["shift"] else "SHIFT OFF"
                    elif key == "CAPS":
                        typing["caps"] = not typing.get("caps", False)
                        typing["last_typed"] = "CAPS ON" if typing["caps"] else "CAPS OFF"
                    elif key == "123":
                        typing["page"] = "symbols"
                        typing["last_typed"] = "→ 123"
                    elif key == "ABC":
                        typing["page"] = "letters"
                        typing["last_typed"] = "→ ABC"
                    else:
                        shift_on = typing.get("shift", False)
                        caps_on = typing.get("caps", False)
                        _emit_air_key(key, shift=shift_on, caps=caps_on)
                        if shift_on and len(key) == 1 and key.isalpha():
                            typing["shift"] = False
                        wb = typing.setdefault("word_buffer", "")
                        if key in ("space", "enter"):
                            typing["word_buffer"] = ""
                            typing["last_typed"] = key
                        elif key == "backspace":
                            typing["word_buffer"] = wb[:-1]
                            typing["last_typed"] = "BACK"
                        elif key in ("copy", "paste", "undo", "redo"):
                            typing["last_typed"] = key.upper()
                        elif len(key) == 1:
                            ch = key.upper() if (shift_on or caps_on) and key.isalpha() else key
                            typing["word_buffer"] = (wb + ch)[-24:]
                            typing["last_typed"] = ch
                        else:
                            typing["last_typed"] = key

                    typing["last_key"] = now
                    finger_last[ident] = now
                    print("[AIR TYPING]", typing.get("last_typed"))

                prev_pinch[ident] = pinching

            return True
        # While waiting to enter, still block all other gestures
        return True
    else:
        # One or zero hands → start exit timer
        typing["both_since"] = None
        if typing["active"]:
            if typing["missing_since"] is None:
                typing["missing_since"] = now
            elif now - typing["missing_since"] >= AIR_TYPE_EXIT_HOLD:
                typing["active"] = False
                typing["previous_y"] = {}
                typing["finger_last_key"] = {}
                typing["missing_since"] = None
                print("[AIR TYPING] Off (hand left view) — gesture controls restored.")
        return typing["active"]


# ---------------- MAIN ----------------

def main():
    if not ensure_model():
        return

    print()
    _init_brightness()
    camera = None
    landmarker = None

    try:
        if os.name == "nt":
            camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
        else:
            camera = cv2.VideoCapture(CAMERA_INDEX)
        if not camera.isOpened():
            camera.release()
            camera = cv2.VideoCapture(CAMERA_INDEX)
        if not camera.isOpened():
            raise RuntimeError(
                "Webcam could not be opened. Close other camera apps "
                "and check privacy settings."
            )

        camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # Compact always-on-top preview so the real mouse can sit on documents / browsers.
        # Air-typing still works because the zones are relative to the camera image.
        cv2.namedWindow("NEXUS AI Gesture Control", cv2.WINDOW_NORMAL)
        if CAMERA_FULLSCREEN:
            try:
                cv2.setWindowProperty(
                    "NEXUS AI Gesture Control",
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN,
                )
            except cv2.error:
                try:
                    cv2.setWindowProperty(
                        "NEXUS AI Gesture Control",
                        cv2.WND_PROP_TOPMOST,
                        1,
                    )
                except cv2.error:
                    pass
        else:
            # Larger preview so the full-frame keyboard is comfortable to aim at
            try:
                # Small corner preview so your document stays fully visible while typing
                win_w, win_h = 640, 360
                cv2.resizeWindow("NEXUS AI Gesture Control", win_w, win_h)
                mx = max(10, SCREEN_WIDTH - win_w - 16)
                my = 10
                cv2.moveWindow("NEXUS AI Gesture Control", mx, my)
                cv2.setWindowProperty(
                    "NEXUS AI Gesture Control",
                    cv2.WND_PROP_TOPMOST,
                    1,
                )
            except (cv2.error, OSError, AttributeError):
                pass

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.60,
            min_hand_presence_confidence=0.60,
            min_tracking_confidence=0.60,
        )
        landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)

        state = {
            "air_typing": {
                "active": False,
                "both_since": None,
                "missing_since": None,
                "close_fist_since": None,
                "previous_y": {},
                "finger_last_key": {},
                "last_key": 0.0,
                "last_typed": None,
                "word_buffer": "",
                "shift": False,
                "caps": False,
                "page": "letters",
            },
            "smooth_x": None, "smooth_y": None,
            "pinch_was_active": False,
            "gesture_paused": False,
            "last_click": 0.0,
            "last_single_click": 0.0,
            "awaiting_double": False,
            "last_slap": 0.0,
            "scroll_buffer": [0.0, 0.0],
            "last_fist": 0.0,
            "fist_since": None,
            "fist_fired": False,
            "last_vol": 0.0,
            "vol_cand": None,
            "vol_since": 0.0,
            "bright_y": None,
            "last_bright": 0.0,
            "slap": [
                {"ox": None, "oy": None, "ot": 0.0, "px": None, "py": None},
                {"ox": None, "oy": None, "ot": 0.0, "px": None, "py": None},
            ],
            "last_ts": 0,
        }

        print("\n══════════════════════════════════════════")
        print("  NEXUS AI – PRACTICAL GESTURE CONTROL")
        print("══════════════════════════════════════════")
        print("  EITHER hand       → cursor + pinch click")
        print("  BOTH hands 0.6 s  → AIR TYPING (phone-style keyboard)")
        print("    LETTERS page : QWERTY + SHIFT/CAPS")
        print("                   bottom: 123 | SPACE | BACKSPACE | ENTER")
        print("    NUMBERS page : 1-0 + ? ! ; : \" ' * ) ( + - & _ $ # @")
        print("                   bottom: ABC | SPACE | BACKSPACE | ENTER")
        print("    Tap 123 to switch to numbers/symbols, ABC to return")
        print("    Camera is a compact top-right preview – mouse stays free")
        print("    Types into ANY app: Word, Excel, PPT, PyCharm, WhatsApp,")
        print("    browser login, folder rename, Notepad — wherever you last clicked")
        print("    INDEX finger aims at key  |  PINCH to type  |  other fingers rest")
        print("    BOTH FISTS 0.9s → CLOSE keyboard / exit typing")
        print("    (or hide one hand 1.2 s)")
        print("  EITHER hand (when NOT typing):")
        print("    Pinch           → click  |  double-pinch → open (desktop icons/apps)")
        print("    Open palm ↑↓ (moderate) → smooth scroll on the window under mouse")
        print("    Fast open-palm flick ← → previous window")
        print("    Fast open-palm flick → → next window")
        print("    Fast open-palm flick ↑ → Task View   ↓ → show desktop")
        print("    Fist hold       → switch back")
        print("    Thumb ↑↓        → volume")
        print("    ✌🏻 peace + ↑/↓  → brightness")
        print("  P                 → pause/resume scroll, volume, swipes, fist and brightness")
        print("                      cursor + pinch + air typing stay active")
        print("  Q / Esc           → quit")
        print("══════════════════════════════════════════\n")

        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                print("CAMERA ERROR: no frame")
                break

            if MIRROR_CAMERA:
                frame = cv2.flip(frame, 1)

            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            ts = time.monotonic_ns() // 1_000_000
            ts = max(ts, state["last_ts"] + 1)
            state["last_ts"] = ts

            results = landmarker.detect_for_video(mp_img, ts)
            hands = results.hand_landmarks or []
            now = time.monotonic()
            status = "Show your hand"

            key_ids = (0, 4, 8, 12, 16, 20)
            for hand in hands:
                for kid in key_ids:
                    pt = hand[kid]
                    cv2.circle(frame, (int(pt.x * w), int(pt.y * h)), 4, (0, 220, 120), -1)

            # Two hands held in view enter air-typing mode. While typing,
            # existing gesture actions pause to prevent accidental clicks/swipes.
            typing_active = process_air_typing(hands, results, state, now)
            if len(hands) >= 2 or typing_active:
                # Phone-style keyboard with page switching
                current_page = state["air_typing"].get("page", "letters")
                zx0, zx1 = int(w * 0.03), int(w * 0.97)

                # Vertical layout matching _air_key_at_position
                r1_top, r1_bot = int(h * 0.10), int(h * 0.26)
                r2_top, r2_bot = int(h * 0.30), int(h * 0.46)
                r3_top, r3_bot = int(h * 0.50), int(h * 0.66)
                z3_top, z3_bot = int(h * 0.74), int(h * 0.97)

                overlay = frame.copy()
                cv2.rectangle(overlay, (zx0, r1_top), (zx1, r3_bot), (50, 30, 90), -1)
                cv2.rectangle(overlay, (zx0, z3_top), (zx1, z3_bot), (20, 90, 60), -1)
                cv2.addWeighted(overlay, 0.22, frame, 0.78, 0, frame)

                def draw_key_row(row, y0, y1, x_left=0.03, x_right=0.97, gap_ratio=0.22):
                    """Draw individual key rectangles with visible gaps between them."""
                    n = len(row)
                    usable = x_right - x_left
                    slot_w = usable / n
                    active = slot_w * (1.0 - gap_ratio)
                    pad = (slot_w - active) / 2.0
                    for ki, ch in enumerate(row):
                        kx0 = int(w * (x_left + ki * slot_w + pad))
                        kx1 = int(w * (x_left + ki * slot_w + pad + active))
                        cv2.rectangle(frame, (kx0, y0), (kx1, y1), (180, 120, 220), 2)
                        text = str(ch).upper() if len(str(ch)) == 1 else str(ch)
                        text_w = max(10, int((kx1 - kx0) * 0.50))
                        tx = (kx0 + kx1) // 2 - text_w // 2
                        ty = (y0 + y1) // 2 + 7
                        cv2.putText(frame, text, (tx, ty),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 230, 255), 2, cv2.LINE_AA)

                cv2.rectangle(frame, (zx0, r1_top), (zx1, r3_bot), (200, 120, 255), 2)
                cv2.rectangle(frame, (zx0, z3_top), (zx1, z3_bot), (80, 255, 140), 2)

                if current_page == "letters":
                    draw_key_row(list("qwertyuiop"), r1_top, r1_bot, 0.03, 0.97, 0.22)
                    draw_key_row(list("asdfghjkl"), r2_top, r2_bot, 0.06, 0.94, 0.24)
                    draw_key_row(list("zxcvbnm"), r3_top, r3_bot, 0.14, 0.86, 0.26)
                    cv2.putText(frame, "SHIFT", (zx0 + 6, r3_bot - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 255, 255), 1, cv2.LINE_AA)
                    cv2.putText(frame, "CAPS", (zx1 - 55, r3_bot - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 255, 255), 1, cv2.LINE_AA)
                    switch_label = "123"
                else:
                    draw_key_row(list("1234567890"), r1_top, r1_bot, 0.03, 0.97, 0.18)
                    draw_key_row(list("?!;:\"'*()"), r2_top, r2_bot, 0.05, 0.95, 0.20)
                    draw_key_row(list("+-&_$#@"), r3_top, r3_bot, 0.12, 0.88, 0.22)
                    switch_label = "ABC"

                # Bottom action bar: switch | SPACE | BACKSPACE | ENTER
                btn_h = z3_bot - z3_top
                bx0, bx1 = int(w * 0.03), int(w * 0.18)
                cv2.rectangle(frame, (bx0, z3_top + 4), (bx1, z3_bot - 4), (0, 180, 255), 2)
                cv2.putText(frame, switch_label, (bx0 + 12, z3_top + btn_h // 2 + 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.70, (0, 220, 255), 2, cv2.LINE_AA)
                sx0, sx1 = int(w * 0.20), int(w * 0.60)
                cv2.rectangle(frame, (sx0, z3_top + 4), (sx1, z3_bot - 4), (100, 255, 160), 2)
                cv2.putText(frame, "SPACE", (sx0 + 40, z3_top + btn_h // 2 + 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.70, (100, 255, 160), 2, cv2.LINE_AA)
                bk0, bk1 = int(w * 0.63), int(w * 0.80)
                cv2.rectangle(frame, (bk0, z3_top + 4), (bk1, z3_bot - 4), (80, 140, 255), 2)
                cv2.putText(frame, "BACK", (bk0 + 18, z3_top + btn_h // 2 + 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.60, (100, 180, 255), 2, cv2.LINE_AA)
                en0, en1 = int(w * 0.82), int(w * 0.97)
                cv2.rectangle(frame, (en0, z3_top + 4), (en1, z3_bot - 4), (80, 255, 120), 2)
                cv2.putText(frame, "ENTER", (en0 + 10, z3_top + btn_h // 2 + 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 255, 140), 2, cv2.LINE_AA)

                last = state["air_typing"].get("last_typed")
                word_buf = state["air_typing"].get("word_buffer", "")
                if typing_active:
                    mods = []
                    if state["air_typing"].get("shift"):
                        mods.append("SHIFT")
                    if state["air_typing"].get("caps"):
                        mods.append("CAPS")
                    page_tag = "ABC" if current_page == "letters" else "123"
                    mods.append(page_tag)
                    mod_str = "  [" + "+".join(mods) + "]"
                    if word_buf:
                        cv2.putText(frame, f"WORD: {word_buf}", (w // 2 - 140, 36),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 220), 2, cv2.LINE_AA)
                    msg = f"LAST: {last}{mod_str}" if last else mod_str.strip()
                    if msg:
                        cv2.putText(frame, msg, (w // 2 - 120, 64),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 180), 2, cv2.LINE_AA)

            if typing_active:
                status = "INDEX on key + PINCH to type  |  other fingers rest  |  FISTS=close"
                tip_ids = (8,)
                cur_page = state["air_typing"].get("page", "letters")
                for hand in hands:
                    for tip_id in tip_ids:
                        pt = hand[tip_id]
                        px, py = int(pt.x * w), int(pt.y * h)
                        target = _air_key_at_position(pt.x, pt.y, page=cur_page)
                        cv2.circle(frame, (px, py), 8, (0, 255, 255), -1)
                        cv2.circle(frame, (px, py), 11, (255, 255, 0), 2)
                        if target:
                            label = target
                            if target == "backspace":
                                label = "BACK"
                            elif target == "space":
                                label = "SPC"
                            elif target == "enter":
                                label = "ENT"
                            elif target in ("123", "ABC"):
                                label = target
                            if (len(target) == 1 and target.isalpha()
                                    and (state["air_typing"].get("shift")
                                         or state["air_typing"].get("caps"))):
                                label = target.upper()
                            bubble_w = max(28, len(str(label)) * 14)
                            cv2.rectangle(frame, (px - bubble_w // 2, py - 42),
                                          (px + bubble_w // 2, py - 18), (20, 20, 20), -1)
                            cv2.rectangle(frame, (px - bubble_w // 2, py - 42),
                                          (px + bubble_w // 2, py - 18), (0, 255, 200), 1)
                            cv2.putText(frame, str(label), (px - bubble_w // 2 + 4, py - 24),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 200), 2, cv2.LINE_AA)
            else:
                # BOTH-HAND CURSOR: either physical hand can control the mouse.
                # Use the first detected hand as the active pointer for this frame,
                # so two hands do not fight over the cursor position.
                for hand_idx, hand in enumerate(hands):
                    hand_side = get_handedness(results, hand_idx)
                    hi = 0 if hand_side == "Left" else 1

                    # Either left or right hand moves the cursor. Since the camera
                    # image is mirrored, the fingertip coordinates follow the preview.
                    if hand_idx == 0:
                        move_cursor(hand, state)
                        is_pinching = pinch_dist(hand) < PINCH_DISTANCE
                        if (is_pinching
                                and not state["pinch_was_active"]
                                and now - state["last_click"] >= CLICK_COOLDOWN):
                            # Double-pinch within window → double-click (opens desktop icons/apps)
                            # Single pinch → normal left click
                            if (now - state.get("last_single_click", 0.0) <= DOUBLE_CLICK_WINDOW
                                    and state.get("awaiting_double", False)):
                                pyautogui.doubleClick()
                                state["awaiting_double"] = False
                                state["last_click"] = now
                                state["last_single_click"] = 0.0
                                status = "PINCH → DOUBLE-CLICK (OPEN)"
                            else:
                                pyautogui.click()
                                state["last_click"] = now
                                state["last_single_click"] = now
                                state["awaiting_double"] = True
                                status = "PINCH → CLICK"
                        state["pinch_was_active"] = is_pinching
                    if not state["gesture_paused"]:
                        open_p = is_open_palm(hand)
                        fist = is_fist(hand)
                        bright_pose = is_brightness_pose(hand)
                        slap_st = state["slap"][hi]

                        # --- VOLUME ---
                        vol = thumb_volume(hand)
                        if vol is not None:
                            if vol != state["vol_cand"]:
                                state["vol_cand"] = vol
                                state["vol_since"] = now
                            if (
                                    now - state["vol_since"] >= VOLUME_HOLD
                                    and now - state["last_vol"] >= VOLUME_COOLDOWN
                            ):
                                pyautogui.press(("volume" + "up") if vol == "up" else ("volume" + "down"))
                                status = "VOLUME UP" if vol == "up" else "VOLUME DOWN"
                                state["last_vol"] = now
                                state["vol_since"] = now

                        # --- BRIGHTNESS: peace sign (index+middle), move hand up/down ---
                        if bright_pose and not fist and not open_p:
                            _, cy = palm_center(hand)
                            if state.get("bright_y") is None:
                                state["bright_y"] = cy
                                status = "✌🏻 BRIGHTNESS – move hand up/down"
                            else:
                                dy = cy - state["bright_y"]
                                if abs(dy) >= BRIGHTNESS_DEAD_ZONE:
                                    if _brightness["backend"] is None:
                                        status = "BRIGHTNESS OFF – pip install screen_brightness_control"
                                    elif now - state["last_bright"] >= BRIGHTNESS_COOLDOWN:
                                        # dy < 0 = hand moved up on screen → brighter
                                        if dy < 0:
                                            level = change_brightness(BRIGHTNESS_STEP)
                                            if level is not None:
                                                status = f"✌🏻 BRIGHTNESS UP ({level}%)"
                                                state["last_bright"] = now
                                        else:
                                            level = change_brightness(-BRIGHTNESS_STEP)
                                            if level is not None:
                                                status = f"✌🏻 BRIGHTNESS DOWN ({level}%)"
                                                state["last_bright"] = now
                                    state["bright_y"] = cy
                                else:
                                    status = "✌🏻 BRIGHTNESS – move hand up/down"

                            slap_st["ox"] = slap_st["oy"] = slap_st["px"] = slap_st["py"] = None
                            continue
                        else:
                            if not bright_pose:
                                state["bright_y"] = None

                        # --- FIST ---
                        if fist:
                            if state["fist_since"] is None:
                                state["fist_since"] = now
                            if (
                                    not state["fist_fired"]
                                    and now - state["fist_since"] >= FIST_HOLD
                                    and now - state["last_fist"] >= FIST_COOLDOWN
                            ):
                                pyautogui.hotkey("alt", "shift", "tab")
                                state["last_fist"] = now
                                state["fist_fired"] = True
                                status = "FIST → SWITCH BACK"
                            elif not state["fist_fired"]:
                                left = max(0.0, FIST_HOLD - (now - state["fist_since"]))
                                status = f"HOLD FIST… {left:.1f}s"
                            slap_st["ox"] = slap_st["oy"] = slap_st["px"] = slap_st["py"] = None
                            continue

                        # --- OPEN PALM: four-way app/desktop swipe or smooth document scroll ---
                        # Moderate vertical movement → scroll the window under the mouse.
                        # Fast deliberate flick → app switch / Task View / desktop.
                        if open_p:
                            cx, cy = palm_center(hand)
                            if slap_st["ox"] is None:
                                slap_st["ox"] = cx
                                slap_st["oy"] = cy
                                slap_st["ot"] = now
                                slap_st["px"] = cx
                                slap_st["py"] = cy
                            else:
                                dx = cx - slap_st["px"]
                                dy = cy - slap_st["py"]
                                total_dx = cx - slap_st["ox"]
                                total_dy = cy - slap_st["oy"]
                                elapsed = now - slap_st["ot"]
                                speed_x = abs(total_dx) / max(elapsed, 0.001)
                                speed_y = abs(total_dy) / max(elapsed, 0.001)

                                # Clear directional flicks – lower thresholds so swaps work reliably
                                horizontal_slap = (
                                        abs(total_dx) >= SLAP_DISTANCE
                                        and speed_x >= SLAP_MIN_SPEED
                                        and abs(total_dx) > abs(total_dy) * 1.20
                                        and elapsed <= SLAP_WINDOW
                                )
                                # Vertical still a bit stricter than horizontal so scroll is preferred
                                # for gentle up/down, but still easy enough for deliberate flicks
                                vertical_slap = (
                                        abs(total_dy) >= SLAP_DISTANCE * 1.05
                                        and speed_y >= SLAP_MIN_SPEED * 1.15
                                        and abs(total_dy) > abs(total_dx) * 1.25
                                        and elapsed <= SLAP_WINDOW
                                )

                                if (horizontal_slap or vertical_slap) and now - state["last_slap"] >= SLAP_COOLDOWN:
                                    if horizontal_slap:
                                        # swipe LEFT  → previous window
                                        # swipe RIGHT → next window
                                        if total_dx < 0:
                                            pyautogui.hotkey("alt", "shift", "tab")
                                            status = "SLAP ← PREVIOUS WINDOW"
                                        else:
                                            pyautogui.hotkey("alt", "tab")
                                            status = "SLAP → NEXT WINDOW"
                                    else:
                                        if total_dy < 0:
                                            if os.name == "nt":
                                                pyautogui.hotkey("win", "tab")
                                                status = "SLAP ↑ TASK VIEW"
                                            else:
                                                pyautogui.hotkey("alt", "tab")
                                                status = "SLAP ↑ APP SWITCHER"
                                        else:
                                            if os.name == "nt":
                                                pyautogui.hotkey("win", "d")
                                                status = "SLAP ↓ SHOW DESKTOP"
                                            else:
                                                pyautogui.hotkey("win", "d")
                                                status = "SLAP ↓ SHOW DESKTOP"
                                    state["last_slap"] = now
                                    slap_st["ox"] = cx
                                    slap_st["oy"] = cy
                                    slap_st["ot"] = now
                                    state["scroll_buffer"][hi] = 0.0
                                elif (
                                        abs(dy) > SCROLL_DEAD_ZONE
                                        and abs(dy) > abs(dx) * 1.10
                                        and not horizontal_slap
                                        and not vertical_slap
                                ):
                                    # Smooth document scroll – works on whatever is under the mouse cursor
                                    state["scroll_buffer"][hi] += -dy * SCROLL_SENSITIVITY
                                    amount = int(state["scroll_buffer"][hi])
                                    amount = max(-SCROLL_MAX_STEP, min(SCROLL_MAX_STEP, amount))
                                    if amount:
                                        pyautogui.scroll(amount)
                                        state["scroll_buffer"][hi] -= amount
                                        status = "SCROLL UP" if amount > 0 else "SCROLL DOWN"

                                slap_st["px"] = cx
                                slap_st["py"] = cy
                                if elapsed > SLAP_WINDOW:
                                    slap_st["ox"] = cx
                                    slap_st["oy"] = cy
                                    slap_st["ot"] = now
                        else:
                            slap_st["ox"] = slap_st["oy"] = slap_st["px"] = slap_st["py"] = None

            if hands and not any(is_fist(hand) for hand in hands):
                state["fist_since"] = None
                state["fist_fired"] = False

            if not hands:
                state["pinch_was_active"] = False
                state["smooth_x"] = state["smooth_y"] = None
                state["fist_since"] = None
                state["fist_fired"] = False
                state["vol_cand"] = None
                state["bright_y"] = None
                for s in state["slap"]:
                    s["ox"] = s["oy"] = s["px"] = s["py"] = None
                status = "No hand detected"

            cv2.rectangle(frame, (0, 0), (w, 58), (20, 20, 20), -1)
            cv2.putText(
                frame, "NEXUS AI  |  RIGHT=CURSOR  |  BOTH HANDS=AIR TYPE  |  BOTH FISTS=CLOSE", (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2,
            )
            cv2.putText(
                frame, status, (10, 46),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (100, 255, 150), 1,
            )
            pause_label = "P = RESUME OTHER GESTURES" if state["gesture_paused"] else "P = PAUSE OTHER GESTURES"
            cv2.putText(
                frame, pause_label + "  |  Q / ESC = QUIT", (10, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1,
            )
            # Continuously remember the last real app (Word, PyCharm, WhatsApp,
            # Explorer rename, login field, etc.) so every typed key goes there.
            _capture_target_window()
            cv2.imshow("NEXUS AI Gesture Control", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("p"):
                state["gesture_paused"] = not state["gesture_paused"]
                print("Other gestures PAUSED" if state["gesture_paused"] else "Other gestures RESUMED")
            elif key in (ord("q"), 27):
                print("Stopped by user.")
                break

    except pyautogui.FailSafeException:
        print("Failsafe: mouse in top-left corner – stopped.")
    except KeyboardInterrupt:
        print("Stopped by keyboard.")
    except (OSError, RuntimeError, ValueError, cv2.error) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}")
    finally:
        if camera is not None:
            camera.release()
        cv2.destroyAllWindows()
        if landmarker is not None:
            landmarker.close()
        print("NEXUS AI stopped.")


if __name__ == "__main__":
    main()
