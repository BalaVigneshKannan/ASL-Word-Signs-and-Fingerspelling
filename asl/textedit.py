"""Editable text for the demos: a cursor, Backspace / Delete / arrow keys / Home / End,
typing corrections on the keyboard, undo, and drawing the text with a cursor.

Recognised letters and words are inserted *at the cursor*, so you can move the cursor
back into a sentence and sign a missing word there.
"""
from __future__ import annotations

import cv2

# Key codes returned by cv2.waitKeyEx on Windows / macOS / Linux
KEY_LEFT = {2424832, 63234, 65361}
KEY_RIGHT = {2555904, 63235, 65363}
KEY_UP = {2490368, 63232, 65362}
KEY_DOWN = {2621440, 63233, 65364}
KEY_HOME = {2359296, 63273, 65360}
KEY_END = {2293760, 63275, 65367}
KEY_DELETE = {3014656, 63272, 65535}
KEY_BACKSPACE = {8, 127, 65288}
KEY_ENTER = {13, 10, 65293, 65421}
KEY_TAB = {9, 65289}
KEY_ESC = {27}
KEY_F11 = {7995392, 63246, 65480}
KEY_UNDO = {26}                       # Ctrl+Z
TYPABLE = set(" ,.?!'-:;\"")


class TextBuffer:
    def __init__(self, text: str = ""):
        self.text = text
        self.cursor = len(text)
        self._undo: list[tuple[str, int]] = []

    # ---------------------------------------------------------------- editing
    def _save(self):
        self._undo.append((self.text, self.cursor))
        if len(self._undo) > 200:
            self._undo.pop(0)

    def undo(self):
        if self._undo:
            self.text, self.cursor = self._undo.pop()

    def insert(self, s: str):
        if not s:
            return
        self._save()
        self.text = self.text[:self.cursor] + s + self.text[self.cursor:]
        self.cursor += len(s)

    def insert_letter(self, ch: str):
        self.insert(ch.upper())

    def insert_space(self):
        """A space, unless the cursor already follows a space / line start."""
        if self.cursor == 0 or self.text[self.cursor - 1] in " \n":
            return False
        self.insert(" ")
        return True

    def insert_word(self, word: str):
        """Insert a whole word with spaces around it as needed."""
        word = word.upper()
        before = "" if self.cursor == 0 or self.text[self.cursor - 1] in " \n" else " "
        after = "" if self.cursor < len(self.text) and self.text[self.cursor] in " \n" else " "
        self.insert(before + word + after)

    def backspace(self):
        if self.cursor > 0:
            self._save()
            self.text = self.text[:self.cursor - 1] + self.text[self.cursor:]
            self.cursor -= 1

    def delete(self):
        if self.cursor < len(self.text):
            self._save()
            self.text = self.text[:self.cursor] + self.text[self.cursor + 1:]

    def clear(self):
        if self.text:
            self._save()
        self.text, self.cursor = "", 0

    # ---------------------------------------------------------------- cursor
    def left(self):
        self.cursor = max(0, self.cursor - 1)

    def right(self):
        self.cursor = min(len(self.text), self.cursor + 1)

    def home(self):
        self.cursor = self.text.rfind("\n", 0, self.cursor) + 1

    def end(self):
        k = self.text.find("\n", self.cursor)
        self.cursor = len(self.text) if k < 0 else k

    def word_left(self):
        i = self.cursor
        while i > 0 and self.text[i - 1] in " \n":
            i -= 1
        while i > 0 and self.text[i - 1] not in " \n":
            i -= 1
        self.cursor = i

    def word_right(self):
        i, n = self.cursor, len(self.text)
        while i < n and self.text[i] not in " \n":
            i += 1
        while i < n and self.text[i] in " \n":
            i += 1
        self.cursor = i

    # ---------------------------------------------------------------- keys
    def handle_key(self, key: int, allow_typing: bool = True) -> bool:
        """Apply an editing key. Returns True if the key was used."""
        if key in KEY_BACKSPACE:
            self.backspace()
        elif key in KEY_DELETE:
            self.delete()
        elif key in KEY_LEFT:
            self.left()
        elif key in KEY_RIGHT:
            self.right()
        elif key in KEY_UP:
            self.word_left()
        elif key in KEY_DOWN:
            self.word_right()
        elif key in KEY_HOME:
            self.home()
        elif key in KEY_END:
            self.end()
        elif key in KEY_UNDO:
            self.undo()
        elif allow_typing and 0 <= key < 128 and (chr(key).isalpha() or chr(key) in TYPABLE):
            ch = chr(key).upper()
            if ch in ",.?!;:" and self.cursor > 0 and self.text[self.cursor - 1] == " ":
                self.backspace()                     # "NOODLES ," -> "NOODLES,"
                self.insert(ch + " ")
            else:
                self.insert(ch)
        else:
            return False
        return True


# ---------------------------------------------------------------- drawing
def layout(text: str, max_w: int, font=cv2.FONT_HERSHEY_DUPLEX, scale=0.8, thick=2):
    """Word-wrap text to max_w pixels. Returns lines as (start_index, end_index)."""
    def width(s):
        return cv2.getTextSize(s, font, scale, thick)[0][0]
    lines = []
    start = 0
    for para in text.split("\n"):
        s = 0
        while True:
            rest = para[s:]
            if width(rest) <= max_w:
                lines.append((start + s, start + len(para)))
                break
            # longest prefix that fits, preferring to break after a space
            lo, hi = 1, len(rest)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if width(rest[:mid]) <= max_w:
                    lo = mid
                else:
                    hi = mid - 1
            cut = rest.rfind(" ", 0, lo + 1)
            n = cut + 1 if cut > 0 else max(lo, 1)
            lines.append((start + s, start + s + n))
            s += n
        start += len(para) + 1
    return lines


def draw_text_box(img, buf: TextBuffer, x, y, w, h, title="Text", show_cursor=True,
                  font=cv2.FONT_HERSHEY_DUPLEX, scale=0.8, thick=2, line_h=32):
    """Draw the editable text with a blinking-free cursor; keeps the cursor line visible."""
    cv2.rectangle(img, (x, y), (x + w, y + h), (60, 56, 52), -1)
    cv2.putText(img, title, (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    lines = layout(buf.text, w - 24, font, scale, thick)
    cur_line = 0
    for i, (a, b) in enumerate(lines):
        if a <= buf.cursor <= b:
            cur_line = i
            if buf.cursor < b or i == len(lines) - 1:
                break
    visible = max(1, (h - 12) // line_h)
    first = max(0, min(cur_line - visible + 1, len(lines) - visible))
    for row, i in enumerate(range(first, min(len(lines), first + visible))):
        a, b = lines[i]
        ty = y + 12 + line_h * row + int(line_h * 0.7)
        cv2.putText(img, buf.text[a:b], (x + 12, ty), font, scale, (255, 255, 255), thick, cv2.LINE_AA)
        if show_cursor and i == cur_line:
            cx = x + 12 + cv2.getTextSize(buf.text[a:buf.cursor], font, scale, thick)[0][0]
            cv2.line(img, (cx, ty - int(line_h * 0.7)), (cx, ty + 6), (0, 220, 255), 2)
