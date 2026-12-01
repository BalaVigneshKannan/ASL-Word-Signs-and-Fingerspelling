"""Resizable OpenCV window with a full-screen toggle (F key)."""
import cv2


def open_window(name, width=1280, height=720, fullscreen=False):
    cv2.namedWindow(name, cv2.WINDOW_NORMAL)          # image scales with the window
    try:
        cv2.setWindowProperty(name, cv2.WND_PROP_ASPECT_RATIO, cv2.WINDOW_KEEPRATIO)
    except Exception:
        pass
    cv2.resizeWindow(name, width, height)
    if fullscreen:
        set_fullscreen(name, True)


def set_fullscreen(name, on):
    cv2.setWindowProperty(name, cv2.WND_PROP_FULLSCREEN,
                          cv2.WINDOW_FULLSCREEN if on else cv2.WINDOW_NORMAL)


def is_fullscreen(name):
    try:
        return cv2.getWindowProperty(name, cv2.WND_PROP_FULLSCREEN) == cv2.WINDOW_FULLSCREEN
    except Exception:
        return False


def toggle_fullscreen(name):
    set_fullscreen(name, not is_fullscreen(name))
