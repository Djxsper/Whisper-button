"""
F11 push-to-talk local dictation, English + Dutch.

Hold F11, speak, release -> the transcribed text is inserted wherever your
cursor is focused. Runs fully offline.

F10 cycles the language mode: AUTO -> EN -> NL -> AUTO.
In AUTO the language is detected per utterance, restricted to English and
Dutch so it can never wander off into German or Afrikaans.

Two inference backends, selected by BACKEND below (or --backend):
  * "cuda"     - faster-whisper / CTranslate2 on the NVIDIA GPU. The default,
                 and the fastest, but it holds ~2.2GB of VRAM for as long as
                 the app runs.
  * "openvino" - OpenVINO GenAI on Intel silicon: the AI Boost NPU, the
                 integrated Arc GPU, or the CPU. Slower per utterance, but it
                 allocates nothing on the NVIDIA card, which is the point if
                 you want that VRAM back for a game or another model.

Threading model (important -- read before editing):
  * The `keyboard` low-level hook thread runs on_hotkey. With suppress=True
    that thread gates ALL keyboard input system-wide, so it must never do
    anything slow. It only flips flags and puts items on queues. Measured:
    a single pystray icon update costs ~12ms, which would freeze every
    keystroke on the machine twice per dictation.
  * The PortAudio callback thread only appends buffers.
  * A worker thread does audio assembly + transcription + insertion.
  * A tray thread does all icon updates.
  * A watchdog thread finalises an utterance whose KEY_UP never arrived.

See README.md for setup and startup installation.
"""

import os
import sys
import sysconfig


# ---------------------------------------------------------------------------
# CUDA DLL discovery - must happen before faster_whisper/ctranslate2 import
# ---------------------------------------------------------------------------
def _register_cuda_dlls():
    """Put the pip-installed NVIDIA runtime DLLs on the DLL search path.

    ctranslate2 needs cublas64_12.dll and the cuDNN 9 sub-libraries. The
    nvidia-cublas-cu12 / nvidia-cudnn-cu12 wheels drop them under
    site-packages/nvidia/*/bin, which Windows does not search by default.
    Without this you get "Library cublas64_12.dll is not found" at the first
    transcription - long after startup appeared to succeed.
    """
    found = []
    # Deterministic order with purelib first. A set() here would iterate in
    # arbitrary order, so on a machine with more than one nvidia/ directory on
    # sys.path the winner could differ between runs.
    roots, seen = [], set()
    for root in (sysconfig.get_paths()["purelib"], *sys.path):
        if isinstance(root, str) and root and root not in seen:
            seen.add(root)
            roots.append(root)

    for root in roots:
        if not isinstance(root, str):
            continue
        nvidia = os.path.join(root, "nvidia")
        if not os.path.isdir(nvidia):
            continue
        for sub in sorted(os.listdir(nvidia)):
            bindir = os.path.join(nvidia, sub, "bin")
            if os.path.isdir(bindir) and bindir not in found:
                try:
                    os.add_dll_directory(bindir)
                except OSError:
                    continue
                os.environ["PATH"] = bindir + os.pathsep + os.environ.get("PATH", "")
                found.append(bindir)
        if found:
            break
    return found


_CUDA_DLL_DIRS = _register_cuda_dlls()

import ctypes  # noqa: E402
import ctypes.wintypes as wintypes  # noqa: E402
import logging  # noqa: E402
import logging.handlers  # noqa: E402
import queue  # noqa: E402
import tempfile  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from collections import deque  # noqa: E402

import numpy as np  # noqa: E402
import sounddevice as sd  # noqa: E402
import keyboard  # noqa: E402

# faster_whisper and openvino_genai are deliberately NOT imported here. Each
# is imported inside the backend that needs it, so that (a) the ordering rule
# above holds by construction rather than by convention, and (b) running the
# OpenVINO backend does not require faster-whisper to be installed, or vice
# versa. Both are heavy: importing the one you are not using costs seconds of
# startup for nothing.


# ---------------------------------------------------------------------------
# Config - tweak these
# ---------------------------------------------------------------------------
HOTKEY = "f11"            # hold to dictate
LANG_HOTKEY = "f10"       # tap to cycle AUTO -> EN -> NL

# Swallow the hotkey so it never reaches the focused app. Without this, every
# dictation in a browser or VS Code also toggles fullscreen.
SUPPRESS_HOTKEY = True

# Which inference engine to use. Also settable without editing this file, via
# the WHISPER_DICTATE_BACKEND environment variable or --backend on the command
# line, so the scheduled task can be pointed at either one.
#   "openvino" - Intel integrated GPU / NPU / CPU. Costs no dGPU VRAM at all.
#   "cuda"     - faster-whisper on the NVIDIA GPU. Marginally faster per
#                utterance; costs ~2.2GB of VRAM for as long as the app runs.
# "npu", "igpu" and "cpu" are accepted as shorthand for openvino on that
# device, because that is how people actually think about the choice.
#
# Default is openvino-on-the-iGPU: it measured 0.35-0.43s on a short clip
# against CUDA's 0.31s -- a difference you cannot feel while reading the
# result -- and hands back 2.2GB of VRAM permanently. Switch to "cuda" if you
# want the last tenth of a second, or better Dutch (BEAM_SIZE only applies
# there; see the note on greedy decoding in OpenVINOBackend).
BACKEND = "openvino"

# -- faster-whisper (BACKEND = "cuda") --------------------------------------

# "large-v3-turbo" is the sweet spot on an 8GB card: ~2.2GB resident, sub-second
# on short clips, and measurably as good as large-v3 on Dutch. large-v3 costs
# ~4GB resident and ~2.5x the latency for no accuracy gain worth having.
MODEL_SIZE = "large-v3-turbo"

DEVICE = "cuda"

# IMPORTANT: keep this "float16". Do NOT use "int8" or "default".
# CTranslate2 has a known crash (CUBLAS_STATUS_NOT_SUPPORTED) on Blackwell
# GPUs -- including the RTX PRO 1000 Blackwell -- with int8 quantization.
COMPUTE_TYPE = "float16"

# -- OpenVINO (BACKEND = "openvino") ----------------------------------------

# Which Intel device to compile for. Measured on this machine (Core Ultra 7
# 255H) with the int8 turbo model, steady state, 5.3s clip / 24.9s clip:
#   "GPU" - Intel Arc iGPU.  0.4s / 1.0s.  First compile ~13s, 1.5GB RAM, 841MB cache.
#   "NPU" - Intel AI Boost.  1.8s / 2.6s.  First compile ~360s, 3.9GB RAM, 2193MB cache.
#   "CPU" - works anywhere, no accelerator needed.
# The iGPU wins on every axis measured here -- ~4x the speed, a compile in
# seconds rather than six minutes, and far less RAM and disk -- so it is the
# default. The NPU's remaining argument is that it leaves the iGPU free for
# display work, and lower power draw (not measured). Neither one allocates
# anything on the NVIDIA card, which is the reason this backend exists.
OPENVINO_DEVICE = "GPU"

# A Hugging Face repo id, or a path to a local OpenVINO IR directory. int8 is
# 818MB on disk against 1.6GB for fp16 and transcribed identically in testing;
# the NPU only advertises INT8 and FP16 anyway.
OPENVINO_MODEL = "OpenVINO/whisper-large-v3-turbo-int8-ov"

# (OPENVINO_CACHE_DIR is defined further down, next to LOG_DIR, which it
# lives inside.)

# OpenVINO's Whisper pipeline computes a 400-point FFT and asserts the input
# is longer than half a window, so anything shorter raises instead of
# returning "". MIN_RECORD_SECONDS makes that unreachable in normal use, but
# the backend guards it anyway rather than turning a stray tap into a crash.
OPENVINO_MIN_SAMPLES = 400

# Languages AUTO mode is allowed to choose between. Detection is argmax over
# just these, so a mumbled "ja" can't come back as Afrikaans.
LANGUAGES = ("en", "nl")

# Beam width. 5 is the faster-whisper default. 1 (greedy) shaves ~0.15s but
# measurably degraded Dutch compound words in testing.
BEAM_SIZE = 5

SAMPLE_RATE = 16000
MIN_RECORD_SECONDS = 0.3   # ignore accidental taps shorter than this

# Hard ceiling on one utterance. Windows does not deliver KEY_UP to a
# low-level hook if input is redirected mid-press (UAC secure desktop, Win+L,
# fast user switching). Without this the recorder would capture forever and
# the app would look permanently dead.
MAX_RECORD_SECONDS = 120

# Keep the input stream open continuously and capture a rolling pre-roll
# buffer. This is what stops the first syllable getting clipped: opening a
# stream on keypress costs 100-300ms, and you are already talking by then.
# Cost: the mic counts as in-use, so Windows shows its microphone indicator
# permanently. Set False to open the device only while F11 is held.
KEEP_MIC_OPEN = True
PREROLL_SECONDS = 0.4      # audio retained from *before* the keypress

# Very short clips carry too little signal for reliable language detection,
# so they inherit whatever language the previous utterance resolved to.
SHORT_CLIP_REUSE_SECONDS = 1.5

# Skip transcription entirely below this RMS. Whisper hallucinates confident
# text on near-silence ("Thank you.", "Ondertiteld door...") and this tool
# auto-pastes its output, so a silence gate matters more here than usual.
# Measured on this machine: room noise ~0.0015 RMS, speech 0.053-0.095. This
# sits ~2.6x above the noise floor and ~13x below quiet speech. Lower it if a
# genuinely quiet utterance ever gets dropped.
SILENCE_RMS_THRESHOLD = 0.004

# "paste" copies to the clipboard and sends Ctrl+V (fast, and the only method
# that reliably survives accented characters like e-diaeresis). "type"
# synthesises individual keystrokes - slower, but works in the rare app that
# blocks paste.
OUTPUT_MODE = "paste"
RESTORE_CLIPBOARD = True
CLIPBOARD_RESTORE_DELAY = 0.6   # grace period before putting the old value back
TRAILING_SPACE = True

BEEP_FEEDBACK = True
TRAY_ICON = True

# Retry model loading at startup. At logon the GPU driver may still be
# enumerating, or a game may still hold VRAM.
MODEL_LOAD_ATTEMPTS = 5
MODEL_LOAD_BACKOFF = 20    # seconds between attempts

LOG_DIR = os.path.join(
    os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "WhisperDictate"
)
LOG_PATH = os.path.join(LOG_DIR, "dictate.log")

# Compiled-blob cache for BACKEND = "openvino". Not a nice-to-have on the NPU:
# the first compile of the turbo model measured 358s against 8.2s on every run
# afterwards. Delete this directory and you pay the six minutes again, at
# logon, with no window to explain why. Budget the disk too -- measured 2193MB
# of blobs for the NPU and 841MB for the iGPU, and each device needs its own.
OPENVINO_CACHE_DIR = os.path.join(LOG_DIR, "ov-cache")

# ---------------------------------------------------------------------------

log = logging.getLogger("dictate")


def _apply_env_overrides():
    """Let the environment override the backend choice.

    The app normally runs from a scheduled task, where editing this file is
    the only other way to change anything. These four are the settings someone
    actually wants to flip without touching source -- everything else stays a
    constant.
    """
    global BACKEND, OPENVINO_DEVICE, OPENVINO_MODEL, OPENVINO_CACHE_DIR
    BACKEND = os.environ.get("WHISPER_DICTATE_BACKEND", BACKEND)
    OPENVINO_DEVICE = os.environ.get("WHISPER_DICTATE_OV_DEVICE", OPENVINO_DEVICE)
    OPENVINO_MODEL = os.environ.get("WHISPER_DICTATE_OV_MODEL", OPENVINO_MODEL)
    OPENVINO_CACHE_DIR = os.environ.get("WHISPER_DICTATE_OV_CACHE",
                                        OPENVINO_CACHE_DIR)


_apply_env_overrides()


def _setup_logging():
    """Configure logging, degrading rather than dying.

    A logon task can start before a redirected/OneDrive-backed LOCALAPPDATA is
    mounted. An exception here would kill the process before it produced any
    artifact at all, which is the worst possible failure for a background app.
    Returns the path actually in use, or None if only in-memory logging works.
    """
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")

    # pythonw.exe has no usable stdout/stderr; only add a console handler when
    # one actually exists, otherwise writes raise on a closed handle.
    try:
        if sys.stderr is not None and sys.stderr.isatty():
            sh = logging.StreamHandler(sys.stderr)
            sh.setFormatter(fmt)
            log.addHandler(sh)
    except Exception:
        pass

    for path in (LOG_PATH,
                 os.path.join(tempfile.gettempdir(), "WhisperDictate",
                              "dictate.log")):
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            fh = logging.handlers.RotatingFileHandler(
                path, maxBytes=512 * 1024, backupCount=2, encoding="utf-8",
                delay=True,
            )
            fh.setFormatter(fmt)
            log.addHandler(fh)
            return path
        except Exception:
            continue

    log.addHandler(logging.NullHandler())
    return None


# ---------------------------------------------------------------------------
# Single instance guard
# ---------------------------------------------------------------------------
ERROR_ALREADY_EXISTS = 183
_mutex_handle = None


def _acquire_single_instance():
    """Return True if we are the only instance.

    Matters because this gets installed as a logon task: without the guard, a
    manual run alongside the scheduled one means two processes both grab F11
    and you get every utterance transcribed twice.
    """
    global _mutex_handle
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.restype = wintypes.HANDLE
    kernel32.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
    # "Local\\" (per-session), not "Global\\": creating a global kernel object
    # needs SeCreateGlobalPrivilege, so an unelevated manual run would fail to
    # create it and wrongly conclude it was the only instance.
    _mutex_handle = kernel32.CreateMutexW(None, False, "Local\\WhisperDictateF11")
    return ctypes.get_last_error() != ERROR_ALREADY_EXISTS


# ---------------------------------------------------------------------------
# Clipboard (ctypes, so we don't add another native dependency)
# ---------------------------------------------------------------------------
CF_UNICODETEXT = 13
GMEM_MOVEABLE = 0x0002

_user32 = ctypes.WinDLL("user32", use_last_error=True)
_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

_user32.OpenClipboard.argtypes = [wintypes.HWND]
_user32.OpenClipboard.restype = wintypes.BOOL
_user32.CloseClipboard.argtypes = []
_user32.CloseClipboard.restype = wintypes.BOOL
_user32.EmptyClipboard.argtypes = []
_user32.EmptyClipboard.restype = wintypes.BOOL
_user32.GetClipboardData.argtypes = [wintypes.UINT]
_user32.GetClipboardData.restype = wintypes.HANDLE
_user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
_user32.SetClipboardData.restype = wintypes.HANDLE
_kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
_kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
_kernel32.GlobalFree.argtypes = [wintypes.HGLOBAL]
_kernel32.GlobalFree.restype = wintypes.HGLOBAL
_kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
_kernel32.GlobalLock.restype = wintypes.LPVOID
_kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
_kernel32.GlobalUnlock.restype = wintypes.BOOL

# Serialises the whole copy -> paste -> restore sequence. Two dictations
# finishing close together would otherwise interleave and paste each other's
# text, or restore a "previous" value that was actually the other dictation.
_clipboard_lock = threading.RLock()


def _open_clipboard(retries=10, delay=0.02):
    """Open the clipboard, retrying briefly.

    Another process can hold it open; failing on the first attempt would drop
    the user's dictated text on the floor.
    """
    for _ in range(retries):
        if _user32.OpenClipboard(None):
            return True
        time.sleep(delay)
    return False


def _clipboard_get_text():
    if not _open_clipboard():
        return None
    try:
        handle = _user32.GetClipboardData(CF_UNICODETEXT)
        if not handle:
            return None
        ptr = _kernel32.GlobalLock(handle)
        if not ptr:
            return None
        try:
            return ctypes.c_wchar_p(ptr).value
        finally:
            _kernel32.GlobalUnlock(handle)
    except Exception:
        log.exception("clipboard read failed")
        return None
    finally:
        _user32.CloseClipboard()


def _clipboard_set_text(text):
    if not _open_clipboard():
        return False
    handle = None
    try:
        _user32.EmptyClipboard()
        buf = ctypes.create_unicode_buffer(text)
        size = ctypes.sizeof(buf)
        handle = _kernel32.GlobalAlloc(GMEM_MOVEABLE, size)
        if not handle:
            return False
        ptr = _kernel32.GlobalLock(handle)
        if not ptr:
            _kernel32.GlobalFree(handle)
            return False
        ctypes.memmove(ptr, buf, size)
        _kernel32.GlobalUnlock(handle)
        # Ownership of the block transfers to the system on success; only free
        # it ourselves if SetClipboardData rejected it.
        if not _user32.SetClipboardData(CF_UNICODETEXT, handle):
            _kernel32.GlobalFree(handle)
            return False
        return True
    except Exception:
        log.exception("clipboard write failed")
        if handle:
            try:
                _kernel32.GlobalFree(handle)
            except Exception:
                pass
        return False
    finally:
        _user32.CloseClipboard()


def insert_text(text):
    """Put text into the focused window.

    Runs on the worker thread, never the keyboard hook thread.
    """
    if OUTPUT_MODE == "type":
        keyboard.write(text)
        return

    with _clipboard_lock:
        previous = _clipboard_get_text() if RESTORE_CLIPBOARD else None
        if not _clipboard_set_text(text):
            log.warning("clipboard set failed, falling back to keystrokes")
            keyboard.write(text)
            return

        # Let the hotkey's own key-up finish propagating first, otherwise the
        # modifier state can smear into the synthetic Ctrl+V.
        time.sleep(0.05)
        keyboard.send("ctrl+v")

        if previous is None:
            return

        # Give the target app time to service WM_PASTE before restoring. If the
        # clipboard no longer holds our text, something else (or the user) took
        # ownership in the meantime -- leave it alone rather than clobber it.
        time.sleep(CLIPBOARD_RESTORE_DELAY)
        if _clipboard_get_text() == text:
            _clipboard_set_text(previous)
        else:
            log.debug("clipboard changed after paste; not restoring")


# ---------------------------------------------------------------------------
# Feedback beeps
# ---------------------------------------------------------------------------
def _beep(freq, dur_ms):
    """Beep without blocking the caller.

    winsound.Beep is synchronous and holds the GIL in bursts (measured ~7ms
    stalls), so it always goes on its own thread.
    """
    if not BEEP_FEEDBACK:
        return

    def run():
        try:
            import winsound

            winsound.Beep(freq, dur_ms)
        except Exception:
            pass

    threading.Thread(target=run, daemon=True).start()


# ---------------------------------------------------------------------------
# Audio capture
# ---------------------------------------------------------------------------
def _resample_to_16k(audio, src_rate):
    """Linear-interpolation resample with a crude anti-alias pre-filter.

    Only used on the fallback path where the device refuses 16kHz.
    """
    if src_rate == SAMPLE_RATE:
        return audio
    if src_rate > SAMPLE_RATE:
        # Box-filter at the decimation ratio to knock down the worst aliasing.
        factor = int(src_rate // SAMPLE_RATE)
        if factor > 1:
            trim = (len(audio) // factor) * factor
            if trim:
                audio = audio[:trim].reshape(-1, factor).mean(axis=1)
                src_rate = src_rate / factor
    n_out = int(round(len(audio) * SAMPLE_RATE / src_rate))
    if n_out <= 1:
        return audio.astype(np.float32)
    x_old = np.linspace(0.0, 1.0, num=len(audio), endpoint=True)
    x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=True)
    return np.interp(x_new, x_old, audio).astype(np.float32)


class Recorder:
    """Captures mic audio, with an optional always-open stream + pre-roll.

    start()/stop() are deliberately cheap: they only touch flags and swap a
    list reference, because they run on the keyboard hook thread. All the
    expensive work (concatenate, resample) happens in finalize() on the worker.
    """

    def __init__(self):
        self._lock = threading.Lock()
        # Separate from _lock: opening a device takes 100-300ms and must never
        # be done while holding the lock the audio callback needs. This one
        # serialises _open/_close so a keypress and a mic-recovery thread
        # cannot each create a stream and leak one.
        self._stream_lock = threading.RLock()
        self._frames = []
        self._frame_samples = 0
        self._capturing = False
        self._stream = None
        self._rate = SAMPLE_RATE
        self._preroll = deque()
        self._preroll_max = 0
        self._preroll_len = 0
        self._start_time = 0.0
        self._max_samples = 0

    # -- stream lifecycle ---------------------------------------------------
    def _callback(self, indata, frames, time_info, status):
        if status:
            log.debug("audio status: %s", status)
        with self._lock:
            if self._capturing:
                # Hard cap so a lost KEY_UP cannot grow this without bound.
                # Counted in SAMPLES, not blocks: PortAudio picks the block
                # size per device (measured 416 frames here, but it varies),
                # so a block-count cap would truncate long dictations on any
                # device that happens to use small blocks.
                if self._max_samples and self._frame_samples >= self._max_samples:
                    return
                self._frames.append(indata.copy())
                self._frame_samples += len(indata)
            elif self._preroll_max:
                self._preroll.append(indata.copy())
                self._preroll_len += len(indata)
                while self._preroll and self._preroll_len > self._preroll_max:
                    self._preroll_len -= len(self._preroll.popleft())

    def _open(self):
        """Open an input stream, preferring 16kHz but tolerating a device
        that only offers its native rate. Serialised by _stream_lock."""
        last_error = None
        for rate in (SAMPLE_RATE, None):
            stream = None
            try:
                if rate is None:
                    dev = sd.default.device[0]
                    rate = int(sd.query_devices(dev)["default_samplerate"])
                stream = sd.InputStream(
                    samplerate=rate,
                    channels=1,
                    dtype="float32",
                    callback=self._callback,
                    blocksize=0,
                )
                stream.start()
            except Exception as e:  # device busy, unplugged, changed default...
                last_error = e
                # Never leak the half-built stream; on a broken mic this path
                # runs on every keypress.
                if stream is not None:
                    try:
                        stream.close(ignore_errors=True)
                    except Exception:
                        pass
                continue

            self._stream = stream
            self._rate = rate
            with self._lock:
                self._preroll.clear()
                self._preroll_len = 0
            self._preroll_max = int(PREROLL_SECONDS * rate) if KEEP_MIC_OPEN else 0
            self._max_samples = 0  # set per-utterance in start()
            log.info("audio stream open at %d Hz", rate)
            return True

        log.error("could not open microphone: %s", last_error)
        return False

    def _close(self):
        with self._stream_lock:
            stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close(ignore_errors=True)
            except Exception:
                log.exception("error closing audio stream")

    def is_alive(self):
        """True only if the stream object exists AND PortAudio still runs it.

        Checking `is None` alone is not enough: when the default input device
        disappears (AirPods connect, USB mic unplugged) the Python object stays
        put and only `active` goes False. Without this every subsequent
        dictation would silently record nothing.
        """
        # Read once into a local: another thread can null _stream between the
        # check and the attribute access.
        stream = self._stream
        if stream is None:
            return False
        try:
            return bool(stream.active)
        except Exception:
            return False

    def ensure_open(self):
        if not KEEP_MIC_OPEN:
            return True
        with self._stream_lock:
            if self.is_alive():
                return True
            self._close()
            return self._open()

    # -- capture ------------------------------------------------------------
    def start(self):
        """Begin capturing. Cheap: runs on the keyboard hook thread."""
        if not self.is_alive():
            # Opening a device takes 100-300ms, which is far too slow for the
            # hook thread, so this only happens when the stream is already
            # dead - and we accept the one-off cost to recover. The lock stops
            # this racing a concurrent _recover_mic and leaking a stream.
            with self._stream_lock:
                if not self.is_alive():
                    self._close()
                    if not self._open():
                        return False

        # Everything set inside the lock, so the callback can never observe a
        # half-initialised state (notably _max_samples == 0, which would skip
        # the cap entirely).
        self._start_time = time.time()
        with self._lock:
            if KEEP_MIC_OPEN:
                self._frames = list(self._preroll)
                self._frame_samples = self._preroll_len
                self._preroll.clear()
                self._preroll_len = 0
            else:
                self._frames = []
                self._frame_samples = 0
            self._max_samples = MAX_RECORD_SECONDS * self._rate
            self._capturing = True
        return True

    def stop(self):
        """Stop capturing. Returns (frames, rate, seconds) or (None, 0, 0).

        Cheap by design - just a reference swap. Call finalize() on a worker
        thread to turn the frames into audio.
        """
        with self._lock:
            if not self._capturing:
                return None, 0, 0.0
            self._capturing = False
            frames, self._frames = self._frames, []
            self._frame_samples = 0
        duration = max(0.0, time.time() - self._start_time)
        if not KEEP_MIC_OPEN:
            self._close()
        if not frames:
            return None, self._rate, duration
        return frames, self._rate, duration

    def capturing_for(self):
        """Seconds spent in the current capture, or 0 when idle."""
        with self._lock:
            if not self._capturing:
                return 0.0
        return max(0.0, time.time() - self._start_time)

    def finalize(self, frames, rate):
        """Turn captured blocks into 16kHz mono float32. Worker thread."""
        audio = np.concatenate(frames, axis=0).astype(np.float32).flatten()
        return _resample_to_16k(audio, rate)


# ---------------------------------------------------------------------------
# Language mode
# ---------------------------------------------------------------------------
MODES = ("AUTO",) + tuple(code.upper() for code in LANGUAGES)


class LanguageMode:
    def __init__(self):
        self._i = 0
        self._lock = threading.Lock()
        self.last_detected = LANGUAGES[0]
        self.on_change = lambda name: None

    @property
    def name(self):
        with self._lock:
            return MODES[self._i]

    def cycle(self):
        with self._lock:
            self._i = (self._i + 1) % len(MODES)
            name = MODES[self._i]
        log.info("language mode -> %s", name)
        try:
            self.on_change(name)
        except Exception:
            log.exception("language change callback failed")
        return name

    def forced(self):
        """The pinned language code, or None when in AUTO."""
        name = self.name
        return None if name == "AUTO" else name.lower()


# ---------------------------------------------------------------------------
# Inference backends
# ---------------------------------------------------------------------------
# The seam between the app and whichever engine is doing the work. It is one
# method wide on purpose:
#
#     transcribe(audio, language, fallback) -> (text, language_used, confidence)
#
# with language=None meaning "detect it yourself, and only ever come back with
# something in LANGUAGES". Detection is folded into transcription rather than
# exposed as its own call because the OpenVINO pipeline reports the language
# it detected on the result it already produces -- asking separately would
# cost a second full decode, which on the NPU is another 1.7 seconds.
#
# Backends are touched only from the model-load thread and the worker thread.
# Nothing here may be called from the keyboard hook thread.


class FasterWhisperBackend:
    """CTranslate2 on the NVIDIA GPU. The original path, and the default."""

    name = "cuda"

    def __init__(self, model_size=None, device=None, compute_type=None):
        self.model_size = model_size or MODEL_SIZE
        self.device = device or DEVICE
        self.compute_type = compute_type or COMPUTE_TYPE
        self._model = None

    def describe(self):
        return (f"faster-whisper '{self.model_size}' on {self.device} "
                f"({self.compute_type})")

    def load(self, progress=None):
        # Imported here, not at module scope, so it cannot possibly run before
        # _register_cuda_dlls(). Without those directories on the search path
        # the failure is "cublas64_12.dll is not found" at the first
        # transcription, long after startup looked healthy.
        from faster_whisper import WhisperModel

        self._model = WhisperModel(self.model_size, device=self.device,
                                   compute_type=self.compute_type)

    def warmup(self):
        # Also where a missing cuBLAS surfaces: at startup, rather than
        # halfway through the user's first sentence.
        list(self._model.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32),
                                    language=LANGUAGES[0])[0])

    def _detect(self, audio, fallback):
        try:
            _, _, all_probs = self._model.detect_language(audio=audio)
            probs = {k: v for k, v in dict(all_probs).items() if k in LANGUAGES}
            if probs:
                return max(probs.items(), key=lambda kv: kv[1])
        except Exception:
            log.exception("language detection failed")
        return fallback, 0.0

    def transcribe(self, audio, language, fallback):
        prob = 1.0
        if language is None:
            language, prob = self._detect(audio, fallback)
        segments, _ = self._model.transcribe(
            audio, language=language, beam_size=BEAM_SIZE, vad_filter=True
        )
        return "".join(seg.text for seg in segments).strip(), language, prob


class OpenVINOBackend:
    """OpenVINO GenAI on Intel silicon - the AI Boost NPU, the integrated Arc
    GPU, or the CPU.

    The reason to pick this over CUDA is memory, not speed: nothing here
    allocates on the NVIDIA card, so the ~2.2GB the CUDA path holds resident
    stays free. You pay for it in latency and in system RAM (measured ~3.9GB
    working set on NPU, ~1.5GB on the iGPU).

    Two behavioural differences from the CUDA path, both forced by the
    runtime rather than chosen:
      * Greedy decoding only. num_beams > 1 raises on both accelerators
        ("Cannot set a new bigger shape to this tensor" on NPU, "Not
        Implemented" on the iGPU), so BEAM_SIZE does not apply here.
      * No VAD pre-filter. The silence gate in Transcriber.run is what stands
        between near-silence and a hallucinated paste, and it matters at
        least as much here -- two seconds of digital silence transcribed to
        "you" on both devices in testing.
    """

    name = "openvino"

    def __init__(self, model=None, device=None, cache_dir=None):
        self.model_id = model or OPENVINO_MODEL
        self.device = device or OPENVINO_DEVICE
        self.cache_dir = cache_dir or OPENVINO_CACHE_DIR
        self._pipe = None

    def describe(self):
        return f"openvino '{self.model_id}' on {self.device}"

    @staticmethod
    def available_devices():
        import openvino

        return list(openvino.Core().available_devices)

    def resolve_model(self):
        """A local IR directory as given, otherwise fetch it from the Hub."""
        if os.path.isdir(self.model_id):
            return self.model_id

        # huggingface_hub's cache links snapshots to blobs with symlinks, and
        # Windows refuses those without Developer Mode or elevation. The
        # download then dies with WinError 1314 ("a required privilege is not
        # held by the client") after having fetched everything. setdefault, so
        # an explicit environment setting still wins.
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
        from huggingface_hub import snapshot_download

        return snapshot_download(self.model_id)

    def load(self, progress=None):
        import openvino_genai as ov_genai

        report = progress or (lambda msg: None)

        devices = self.available_devices()
        if self.device.split(".")[0] not in {d.split(".")[0] for d in devices}:
            raise RuntimeError(
                f"OpenVINO device {self.device!r} not available; this machine "
                f"offers {devices}"
            )

        report(f"fetching model for {self.device}")
        path = self.resolve_model()

        try:
            os.makedirs(self.cache_dir, exist_ok=True)
            warm = bool(os.listdir(self.cache_dir))
        except OSError:
            # A cache we cannot write is survivable, just slow every time.
            log.warning("openvino cache dir %s unusable; compiling each start",
                        self.cache_dir)
            self.cache_dir, warm = None, False

        if not warm:
            # 358s on the NPU, ~13s on the iGPU, once. The tray is the only UI
            # this app has, so say what it is doing before disappearing for
            # six minutes.
            log.info("no compiled blob cached for %s; first compile can take "
                     "several minutes", self.device)
            report(f"compiling for {self.device} - first run only, "
                   f"this can take several minutes")

        t0 = time.perf_counter()
        props = {"CACHE_DIR": self.cache_dir} if self.cache_dir else {}
        self._pipe = ov_genai.WhisperPipeline(path, self.device, **props)
        log.info("openvino pipeline compiled in %.1fs (cache %s)",
                 time.perf_counter() - t0, "warm" if warm else "cold")

    def warmup(self):
        self.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32),
                        LANGUAGES[0], LANGUAGES[0])

    def _generate(self, audio, language):
        result = self._pipe.generate(audio, language=f"<|{language}|>",
                                     task="transcribe")
        return "".join(result.texts).strip()

    def transcribe(self, audio, language, fallback):
        if len(audio) < OPENVINO_MIN_SAMPLES:
            return "", language or fallback, 0.0

        if language is not None:
            return self._generate(audio, language), language, 1.0

        # AUTO. One decode gives both the text and the language it decided on,
        # so the common case costs no more than a forced-language pass.
        result = self._pipe.generate(audio)
        detected = (result.language or "").strip("<|>")
        if detected in LANGUAGES:
            return "".join(result.texts).strip(), detected, 1.0

        # Whisper's detector spans 99 languages and will reach for any of them
        # on a short or noisy clip -- a 1.7s English sample came back as
        # Japanese, transcribed to kanji. This tool pastes straight into the
        # user's document, so anything outside LANGUAGES gets redone rather
        # than trusted.
        log.info("openvino detected %r, outside %s; redoing as %s",
                 detected or "nothing", "/".join(LANGUAGES), fallback)
        return self._generate(audio, fallback), fallback, 0.0


# Aliases people actually reach for. "npu" and "igpu" name a device rather
# than an engine, but they are what someone means when they say it, so map
# them onto the right pair instead of erroring.
BACKEND_ALIASES = {
    "cuda": ("cuda", None),
    "nvidia": ("cuda", None),
    "gpu": ("cuda", None),
    "faster-whisper": ("cuda", None),
    "faster_whisper": ("cuda", None),
    "openvino": ("openvino", None),
    "ov": ("openvino", None),
    "npu": ("openvino", "NPU"),
    "igpu": ("openvino", "GPU"),
    "intel-gpu": ("openvino", "GPU"),
    "cpu": ("openvino", "CPU"),
}


def resolve_backend(name=None, ov_device=None):
    """Normalise a backend name into (backend, openvino_device)."""
    key = (name if name is not None else BACKEND).strip().lower()
    if key not in BACKEND_ALIASES:
        raise ValueError(
            f"unknown backend {key!r}; expected one of "
            f"{', '.join(sorted(BACKEND_ALIASES))}"
        )
    backend, implied_device = BACKEND_ALIASES[key]
    device = implied_device or ov_device or OPENVINO_DEVICE
    return backend, device


def make_backend(name=None, ov_device=None):
    backend, device = resolve_backend(name, ov_device)
    if backend == "openvino":
        return OpenVINOBackend(device=device)
    return FasterWhisperBackend()


# ---------------------------------------------------------------------------
# Transcription
# ---------------------------------------------------------------------------
class Transcriber:
    def __init__(self, backend, lang_mode):
        self.backend = backend
        self.lang_mode = lang_mode

    def pick_language(self, duration):
        """The language to force, or None to let the backend detect it.

        Unlike the earlier version this does not look at the audio: detection
        itself now lives in the backend, for the reason given at the top of
        the backends section.
        """
        forced = self.lang_mode.forced()
        if forced:
            return forced
        if duration < SHORT_CLIP_REUSE_SECONDS:
            # Too little audio to detect reliably; reuse the previous result
            # rather than coin-flip between English and Dutch.
            return self.lang_mode.last_detected
        return None

    def run(self, audio, duration):
        # Silence gate before anything expensive. Guards against Whisper
        # inventing text from near-silence, and skips a pointless model pass.
        if len(audio):
            rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
            if rms < SILENCE_RMS_THRESHOLD:
                log.info("%.1fs audio below silence gate (rms=%.5f); skipping",
                         duration, rms)
                return ""

        requested = self.pick_language(duration)
        t0 = time.perf_counter()
        text, lang, prob = self.backend.transcribe(
            audio, requested, self.lang_mode.last_detected
        )
        if lang in LANGUAGES:
            self.lang_mode.last_detected = lang

        # Second half of the silence defence. The RMS gate above only catches
        # audio quieter than room noise; a fan or a hum sitting just over the
        # threshold still reaches the model, and Whisper answers it with a
        # lone "." or "...". On the CUDA path vad_filter=True drops those
        # before they ever become segments, but the OpenVINO pipeline has no
        # VAD (measured: a quiet 220Hz tone transcribes to "."), so the check
        # lives here for both. If nothing in the result is a letter or a
        # digit then nothing was said, and pasting punctuation into whatever
        # window happens to be focused is worse than pasting nothing.
        if text and not any(ch.isalnum() for ch in text):
            log.info("discarding punctuation-only result %r", text)
            text = ""

        log.info(
            "%.1fs audio -> %.2fs, lang=%s (p=%.2f), %d chars",
            duration, time.perf_counter() - t0, lang, prob, len(text),
        )
        return text


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------
class App:
    def __init__(self):
        self.recorder = Recorder()
        self.lang_mode = LanguageMode()
        self.transcriber = None
        self.tray = None
        self.log_path = LOG_PATH
        self.state = "loading"
        self.status_detail = "starting up"
        self._jobs = queue.Queue()
        self._tray_q = queue.Queue()
        self._stop = threading.Event()
        self._key_down = False
        self._ready = threading.Event()

    # -- state / tray -------------------------------------------------------
    def set_state(self, state, detail=None):
        """Record state and hand the icon update to the tray thread.

        Never touches pystray directly: a pystray icon update measured ~12ms,
        and this is called from the keyboard hook thread where that would
        freeze every keystroke on the machine.
        """
        self.state = state
        if detail is not None:
            self.status_detail = detail
        try:
            self._tray_q.put_nowait((state, self.lang_mode.name, self.status_detail))
        except Exception:
            pass

    def _tray_pump(self):
        while not self._stop.is_set():
            try:
                state, lang, detail = self._tray_q.get(timeout=0.25)
            except queue.Empty:
                continue
            # Coalesce: if several updates queued up, only render the last.
            while True:
                try:
                    state, lang, detail = self._tray_q.get_nowait()
                except queue.Empty:
                    break
            if self.tray is None:
                continue
            try:
                self.tray.update(state, lang, detail)
            except Exception:
                log.exception("tray update failed")

    # -- hotkey handlers ----------------------------------------------------
    def on_hotkey(self, event):
        # Runs on the keyboard hook thread. With suppress=True this thread
        # gates ALL keyboard input system-wide, so it does flags and queues
        # only - never device I/O, never tray rendering, never numpy.
        try:
            if event.event_type == keyboard.KEY_DOWN:
                if self._key_down:
                    return  # auto-repeat while held
                self._key_down = True
                self._begin()
            elif event.event_type == keyboard.KEY_UP:
                if not self._key_down:
                    return
                self._key_down = False
                self._end()
        except Exception:
            log.exception("hotkey handler failed")

    def _begin(self):
        if not self._ready.is_set():
            _beep(300, 120)  # model still loading or failed
            return
        if self.recorder.start():
            self.set_state("recording")
            _beep(880, 60)
        else:
            self.set_state("error", "microphone unavailable")
            _beep(300, 120)

    def _end(self):
        frames, rate, duration = self.recorder.stop()
        _beep(660, 60)
        if frames is None or duration < MIN_RECORD_SECONDS:
            if frames is None and duration >= MIN_RECORD_SECONDS:
                # Stream is up but delivered nothing - the device is gone.
                log.error("no audio captured in %.1fs; forcing reopen", duration)
                self.set_state("error", "no audio captured - check microphone")
                threading.Thread(target=self._recover_mic, daemon=True).start()
            else:
                self.set_state("idle")
            return
        self.set_state("busy")
        self._jobs.put((frames, rate, duration))

    def _recover_mic(self):
        self.recorder._close()
        if self.recorder.ensure_open():
            log.info("microphone reopened")
            self.set_state("idle", "ready")

    def on_lang_hotkey(self, event):
        if event.event_type != keyboard.KEY_DOWN:
            return
        try:
            self.lang_mode.cycle()
            self.set_state(self.state)
            _beep(1200, 40)
        except Exception:
            log.exception("language cycle failed")

    # -- watchdog -----------------------------------------------------------
    def _watchdog(self):
        """Finalise an utterance whose KEY_UP never arrived.

        Windows drops key-up for a low-level hook when input is redirected
        mid-press: UAC's secure desktop, Win+L, fast user switching. Without
        this the app would sit in 'recording' forever and F11 would appear
        permanently dead.
        """
        while not self._stop.wait(1.0):
            try:
                held = self.recorder.capturing_for()
                if held > MAX_RECORD_SECONDS:
                    log.warning("no KEY_UP after %.0fs; force-ending utterance", held)
                    self._key_down = False
                    self._end()
            except Exception:
                log.exception("watchdog error")

    # -- worker -------------------------------------------------------------
    def _worker(self):
        while not self._stop.is_set():
            try:
                frames, rate, duration = self._jobs.get(timeout=0.25)
            except queue.Empty:
                continue
            try:
                audio = self.recorder.finalize(frames, rate)
                # Use the real audio length, not the key-hold time: the
                # pre-roll buffer prepends ~0.4s, so a 1.2s press yields ~1.6s
                # of audio and should get real language detection rather than
                # falling into the short-clip reuse path.
                audio_seconds = len(audio) / SAMPLE_RATE
                text = self.transcriber.run(audio, audio_seconds)
                if text:
                    if TRAILING_SPACE:
                        text += " "
                    insert_text(text)
                    self.set_state("idle", "ready")
                else:
                    _beep(300, 80)  # heard audio, understood nothing
                    self.set_state("idle", "nothing recognised")
            except Exception as e:
                log.exception("transcription failed")
                _beep(250, 150)
                # Stay visibly in error: a persistent fault (a game took the
                # VRAM, the CUDA context died) must not look like normal idle.
                self.set_state("error", f"{type(e).__name__}: {e}"[:120])

    # -- lifecycle ----------------------------------------------------------
    def load_model(self):
        backend = make_backend()
        log.info("loading %s; cuda dll dirs=%s",
                 backend.describe(), _CUDA_DLL_DIRS or "none")
        t0 = time.perf_counter()
        backend.load(progress=lambda msg: self.set_state("loading", msg))
        # Warm up so the first real utterance isn't slowed by lazy init.
        backend.warmup()
        log.info("model ready in %.1fs", time.perf_counter() - t0)
        self.transcriber = Transcriber(backend, self.lang_mode)

    def _load_model_with_retry(self):
        """Load in the background, retrying transient logon-time failures.

        At logon the GPU driver may still be enumerating, or a game may still
        hold VRAM. Dying silently here is the worst outcome for an app the
        user cannot see, so failures stay visible in the tray.

        There is deliberately no fallback from one backend to the other. The
        whole reason to select OpenVINO is that the NVIDIA card's VRAM must
        stay free; quietly loading CUDA instead would take back the 2.2GB the
        user was trying to reclaim, and they would have no way to tell.
        """
        for attempt in range(1, MODEL_LOAD_ATTEMPTS + 1):
            try:
                self.set_state("loading", f"loading model (attempt {attempt})")
                self.load_model()
                if KEEP_MIC_OPEN and not self.recorder.ensure_open():
                    self.set_state("error", "microphone unavailable")
                else:
                    self.set_state("idle", "ready")
                self._ready.set()
                log.info("ready: hold %s to dictate, tap %s for language",
                         HOTKEY.upper(), LANG_HOTKEY.upper())
                return
            except Exception as e:
                log.exception("model load attempt %d/%d failed",
                              attempt, MODEL_LOAD_ATTEMPTS)
                self.set_state("error", f"{type(e).__name__}: {e}"[:120])
                if attempt < MODEL_LOAD_ATTEMPTS:
                    if self._stop.wait(MODEL_LOAD_BACKOFF):
                        return
        log.error("giving up loading the model after %d attempts",
                  MODEL_LOAD_ATTEMPTS)
        self.set_state("error", "model failed to load - see log")
        _beep(250, 400)

    def quit(self):
        log.info("shutting down")
        self._stop.set()
        try:
            keyboard.unhook_all()
        except Exception:
            pass
        self.recorder._close()
        if self.tray is not None:
            try:
                self.tray.stop()
            except Exception:
                pass

    def run(self):
        threading.Thread(target=self._worker, daemon=True).start()
        threading.Thread(target=self._tray_pump, daemon=True).start()
        threading.Thread(target=self._watchdog, daemon=True).start()

        # Hooks go in before the model is ready so the keys are never silently
        # inert; _begin() beeps if you press too early.
        keyboard.hook_key(HOTKEY, self.on_hotkey, suppress=SUPPRESS_HOTKEY)
        keyboard.hook_key(LANG_HOTKEY, self.on_lang_hotkey, suppress=SUPPRESS_HOTKEY)
        self.lang_mode.on_change = lambda name: self.set_state(self.state)

        # Model loads in the background so the tray appears immediately - a
        # failure is then visible instead of killing the process before any UI.
        threading.Thread(target=self._load_model_with_retry, daemon=True).start()

        backend, ov_device = resolve_backend()
        print(f"Starting. Hold {HOTKEY.upper()} to dictate, "
              f"tap {LANG_HOTKEY.upper()} to change language.")
        print("Backend: " + (f"openvino on {ov_device}" if backend == "openvino"
                             else f"faster-whisper on {DEVICE}"))
        print(f"Log: {self.log_path}")

        if TRAY_ICON:
            try:
                from tray import TrayIcon

                tray = TrayIcon(self)
                self.tray = tray
                self.set_state(self.state)
                tray.run()  # blocks on the Win32 message loop
                return
            except Exception:
                log.exception("tray icon unavailable, running headless")
                self.tray = None

        try:
            keyboard.wait()
        except KeyboardInterrupt:
            pass
        finally:
            self.quit()


def _selftest_cuda():
    """CUDA-specific checks: the DLL search path and CTranslate2's view of
    the card. Both fail silently in normal operation."""
    ok = True
    print(f"CUDA DLL dirs      : {len(_CUDA_DLL_DIRS)} registered")
    for d in _CUDA_DLL_DIRS:
        print(f"                     {d}")

    try:
        import ctranslate2

        n = ctranslate2.get_cuda_device_count()
        types = ctranslate2.get_supported_compute_types("cuda") if n else set()
        print(f"CUDA devices       : {n}")
        print(f"Compute types      : {sorted(types)}")
        if n == 0:
            print("  !! no CUDA device visible"); ok = False
        elif COMPUTE_TYPE not in types:
            print(f"  !! {COMPUTE_TYPE} unsupported here"); ok = False
    except Exception as e:
        print(f"  !! ctranslate2 unusable: {e}"); ok = False
    return ok


def _selftest_openvino(device):
    """OpenVINO-specific checks: is the runtime there, is the device really
    present, and is the compile cache warm? A cold cache is not a failure but
    it is the difference between an 8-second and a 6-minute startup."""
    ok = True
    try:
        import openvino

        core = openvino.Core()
        devices = core.available_devices
        print(f"OpenVINO           : {openvino.__version__}")
        print(f"Devices            : {devices}")

        family = device.split(".")[0]
        matches = [d for d in devices if d == device or d.split(".")[0] == family]
        if not matches:
            print(f"  !! requested device {device!r} is not present"); ok = False
        else:
            for d in matches:
                try:
                    print(f"                     {d}: "
                          f"{core.get_property(d, 'FULL_DEVICE_NAME')}")
                except Exception:
                    print(f"                     {d}")
    except ImportError:
        print("  !! openvino is not installed "
              "(pip install openvino-genai)"); ok = False
    except Exception as e:
        print(f"  !! openvino unusable: {e}"); ok = False

    try:
        import openvino_genai  # noqa: F401
    except ImportError:
        print("  !! openvino-genai is not installed "
              "(pip install openvino-genai)"); ok = False

    try:
        os.makedirs(OPENVINO_CACHE_DIR, exist_ok=True)
        blobs = os.listdir(OPENVINO_CACHE_DIR)
        print(f"Compile cache      : {OPENVINO_CACHE_DIR}")
        if blobs:
            size = sum(os.path.getsize(os.path.join(OPENVINO_CACHE_DIR, b))
                       for b in blobs) / 1e6
            print(f"                     warm, {len(blobs)} files, {size:.0f} MB")
        else:
            print("                     EMPTY - the load below is a first")
            print("                     compile: seconds on GPU, several")
            print("                     minutes on NPU. It is cached after.")
    except Exception as e:
        print(f"  !! cache dir unusable, will recompile every start: {e}")
    return ok


def selftest():
    """Verify the environment without needing anyone to press a key.

    Checks the things that historically fail silently: the accelerator and its
    libraries, model load, microphone open, clipboard round-trip, and that
    near-silence transcribes to nothing.
    """
    ok = True

    if not _acquire_single_instance():
        print("NOTE: the dictation app is already running. Loading a second")
        print("      copy of the model would use another ~2.2GB of VRAM.")
        print("      Quit it from the tray first.\n")
        return 2

    backend, ov_device = resolve_backend()
    if backend == "openvino":
        print(f"Backend            : openvino on {ov_device}")
        print(f"Model              : {OPENVINO_MODEL}")
        ok = _selftest_openvino(ov_device) and ok
    else:
        print(f"Backend            : faster-whisper on {DEVICE} ({COMPUTE_TYPE})")
        print(f"Model              : {MODEL_SIZE}")
        ok = _selftest_cuda() and ok

    try:
        rec = Recorder()
        if rec._open():
            print(f"Microphone         : OK at {rec._rate} Hz, "
                  f"active={rec.is_alive()}")
            time.sleep(0.3)
            rec._close()
        else:
            print("  !! microphone could not be opened"); ok = False
    except Exception as e:
        print(f"  !! microphone error: {e}"); ok = False

    try:
        marker = "whisper-dictate-selftest-ëéï"
        saved = _clipboard_get_text()
        if _clipboard_set_text(marker) and _clipboard_get_text() == marker:
            print("Clipboard          : OK (unicode round-trip)")
        else:
            print("  !! clipboard round-trip failed"); ok = False
        if saved is not None:
            _clipboard_set_text(saved)
    except Exception as e:
        print(f"  !! clipboard error: {e}"); ok = False

    try:
        app = App()
        t0 = time.perf_counter()
        app.load_model()
        print(f"Model load         : {time.perf_counter() - t0:.1f}s "
              f"({app.transcriber.backend.describe()})")

        tone = (np.sin(np.linspace(0, 220 * 2 * np.pi, SAMPLE_RATE * 2))
                * 0.01).astype(np.float32)
        text = app.transcriber.run(tone, 2.0)
        print(f"Transcribe (silence): {text!r} (empty is correct)")
        if text:
            # The gate is a correctness feature, not an optimisation: this
            # backend would otherwise paste an invented sentence into
            # whatever window happens to be focused.
            print("  !! silence produced text - the silence gate is not "
                  "holding"); ok = False
    except Exception as e:
        print(f"  !! model error: {type(e).__name__}: {e}"); ok = False

    print("\nSELFTEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def list_devices():
    """Print what each backend can see, so `--backend npu` can be chosen with
    evidence rather than hope."""
    try:
        import ctranslate2

        n = ctranslate2.get_cuda_device_count()
        print(f"cuda      : {n} device(s)"
              + (f", compute types {sorted(ctranslate2.get_supported_compute_types('cuda'))}"
                 if n else ""))
    except Exception as e:
        print(f"cuda      : unavailable ({type(e).__name__}: {e})")

    try:
        import openvino

        core = openvino.Core()
        print(f"openvino  : {openvino.__version__}")
        for d in core.available_devices:
            try:
                name = core.get_property(d, "FULL_DEVICE_NAME")
            except Exception:
                name = "?"
            try:
                caps = core.get_property(d, "OPTIMIZATION_CAPABILITIES")
            except Exception:
                caps = []
            print(f"            {d:8s} {name}  {list(caps)}")
    except Exception as e:
        print(f"openvino  : unavailable ({type(e).__name__}: {e})")
    return 0


def _parse_args(argv):
    """Handle the two flags worth having on the command line.

    Not argparse: this is a background app whose real interface is the tray,
    and pulling in an option parser to read two strings would be the tail
    wagging the dog.
    """
    global BACKEND, OPENVINO_DEVICE
    args, seen = list(argv), {}
    for flag in ("--backend", "--device"):
        while flag in args:
            i = args.index(flag)
            if i + 1 >= len(args):
                raise SystemExit(f"{flag} needs a value")
            seen[flag] = args[i + 1]
            del args[i:i + 2]

    # An explicit --device beats the device implied by a shorthand backend
    # name, so `--backend npu --device GPU` does what it plainly says rather
    # than silently keeping NPU.
    try:
        backend, device = resolve_backend(seen.get("--backend"),
                                          seen.get("--device"))
    except ValueError as e:
        # Fail here rather than three seconds into startup with a traceback.
        raise SystemExit(str(e))
    BACKEND = backend
    OPENVINO_DEVICE = seen.get("--device", device)
    return args


def main():
    path = _setup_logging()
    log.info("=" * 60)
    if path is None:
        log.warning("no writable log file; logging to memory only")

    # After logging, not before: pythonw.exe has no stderr, so a typo in
    # WHISPER_DICTATE_BACKEND would otherwise kill the logon task leaving
    # nothing behind to explain it.
    try:
        argv = _parse_args(sys.argv[1:])
    except SystemExit as e:
        log.error("bad backend configuration: %s", e)
        raise

    if "--list-devices" in argv:
        return list_devices()

    if "--selftest" in argv:
        return selftest()

    if not _acquire_single_instance():
        log.warning("another instance is already running; exiting")
        print("Whisper dictation is already running.")
        return 1

    app = App()
    app.log_path = path or LOG_PATH
    try:
        app.run()
    except KeyboardInterrupt:
        app.quit()
    except Exception:
        log.exception("fatal error")
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
