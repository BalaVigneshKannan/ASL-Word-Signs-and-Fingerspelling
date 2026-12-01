"""Small drawing / speech helpers shared by the demos."""
import threading

import cv2


def put(img, text, org, scale=0.6, color=(235, 235, 235), thick=1, font=cv2.FONT_HERSHEY_SIMPLEX):
    cv2.putText(img, text, org, font, scale, color, thick, cv2.LINE_AA)


def speak(text):
    """Read text aloud in the background (needs pyttsx3)."""
    def run():
        try:
            import pyttsx3
            eng = pyttsx3.init(); eng.say(text); eng.runAndWait()
        except Exception as e:
            print(f"(text-to-speech unavailable: {e}; pip install pyttsx3)")
    if text.strip():
        threading.Thread(target=run, daemon=True).start()


def conf_bar(img, x, y, w, conf, threshold):
    cv2.rectangle(img, (x, y), (x + w, y + 18), (70, 70, 70), -1)
    cv2.rectangle(img, (x, y), (x + int(w * max(0.0, min(conf, 1.0))), y + 18),
                  (0, 200, 120) if conf >= threshold else (0, 160, 230), -1)
    tx = x + int(w * threshold)
    cv2.line(img, (tx, y - 4), (tx, y + 22), (255, 255, 255), 1)
