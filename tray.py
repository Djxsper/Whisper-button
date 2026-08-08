"""System tray icon for the dictation app.

Kept in its own module so dictate.py still runs headless if pystray or
Pillow aren't installed.

All updates arrive from App's dedicated tray thread, never from the keyboard
hook thread - a single icon update measured ~12ms, which on the hook thread
would freeze every keystroke on the machine.
"""

import logging
import os
import threading

import pystray
from PIL import Image, ImageDraw

log = logging.getLogger("dictate")

# state -> (dot colour, tooltip verb)
STATES = {
    "loading": ((70, 110, 200), "starting up"),
    "idle": ((120, 120, 120), "idle"),
    "recording": ((220, 50, 50), "recording"),
    "busy": ((235, 165, 30), "transcribing"),
    "error": ((150, 40, 160), "error - see log"),
}

SIZE = 64


def _make_image(colour, label):
    """A filled circle plus the language label, drawn at icon size."""
    img = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse((4, 4, SIZE - 5, SIZE - 5), fill=colour)

    # Short label ("A" for AUTO, else EN/NL) centred in the dot.
    text = "A" if label == "AUTO" else label
    try:
        bbox = d.textbbox((0, 0), text)
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        d.text(((SIZE - w) / 2 - bbox[0], (SIZE - h) / 2 - bbox[1]), text,
               fill=(255, 255, 255))
    except Exception:
        pass
    return img


class TrayIcon:
    def __init__(self, app):
        self.app = app
        self._lock = threading.Lock()
        self._last = None

        # Pre-render every (state, language) combination once. Cheap insurance
        # against doing PIL work repeatedly on a hot path.
        from dictate import MODES

        self._images = {
            (state, lang): _make_image(colour, lang)
            for state, (colour, _verb) in STATES.items()
            for lang in MODES
        }

        self._icon = pystray.Icon(
            "whisper_dictate",
            self._images[("loading", MODES[0])],
            "Whisper dictation - starting up",
            menu=self._build_menu(),
        )

    # -- menu ---------------------------------------------------------------
    def _build_menu(self):
        return pystray.Menu(
            pystray.MenuItem(lambda _: f"Language: {self.app.lang_mode.name}",
                             self._cycle_language),
            pystray.MenuItem(lambda _: f"Status: {self.app.status_detail}",
                             None, enabled=False),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Open log", self._open_log),
            pystray.MenuItem("Quit", self._quit),
        )

    def _cycle_language(self, *_):
        self.app.lang_mode.cycle()
        self.app.set_state(self.app.state)

    def _open_log(self, *_):
        # Path comes from the app rather than `from dictate import LOG_PATH`:
        # dictate.py runs as __main__, so importing it by name would execute
        # the whole module a second time under a different name.
        try:
            os.startfile(self.app.log_path)  # noqa: S606 - our own log file
        except Exception:
            log.exception("could not open log")

    def _quit(self, *_):
        self.app.quit()

    # -- state --------------------------------------------------------------
    def update(self, state, language, detail=""):
        key = (state, language)
        with self._lock:
            if self._icon is None:
                return
            img = self._images.get(key)
            if img is None:
                colour = STATES.get(state, STATES["idle"])[0]
                img = _make_image(colour, language)
                self._images[key] = img
            verb = STATES.get(state, STATES["idle"])[1]
            title = f"Whisper dictation - {verb} [{language}]"
            if detail:
                title = f"{title}\n{detail}"
            # Skip no-op updates; each real one costs ~12ms of Shell_NotifyIcon.
            if self._last == (key, title):
                return
            self._last = (key, title)
            self._icon.icon = img
            self._icon.title = title[:127]  # Shell_NotifyIcon tooltip limit
            try:
                self._icon.update_menu()
            except Exception:
                pass

    def run(self):
        self._icon.run()

    def stop(self):
        with self._lock:
            icon, self._icon = self._icon, None
        if icon is not None:
            try:
                icon.stop()
            except Exception:
                pass
