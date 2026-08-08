# F11 Push-to-Talk Dictation — English + Dutch, fully local

Hold **F11**, speak, release — the text appears wherever your cursor is.
Everything runs on your own GPU; nothing is sent anywhere.

Tap **F10** to change language mode: `AUTO → EN → NL → AUTO`.
In `AUTO` the language is detected per utterance, restricted to English and
Dutch so it can't drift off into German or Afrikaans.

Typical round trip on a short sentence is well under a second, because the
model stays resident in VRAM and the microphone stays open — see
[Why `large-v3-turbo`](#why-large-v3-turbo) and
[Why the mic stays open](#why-the-mic-stays-open).

## Requirements

- **Windows.** The hotkey uses a low-level Windows keyboard hook and the paste
  path talks to the Win32 clipboard directly. It will not run on Linux or macOS.
- **An NVIDIA GPU**, ~2.5 GB of free VRAM for the default model. Nothing here is
  CPU-optimised; `DEVICE = "cuda"` is not really optional in practice.
- **Python 3.9+** (3.8 is the floor for `os.add_dll_directory`, which the CUDA
  DLL discovery depends on).
- A microphone Windows recognises as the default input device.

NOTE: this program is not finished and will eventually be able to run on the NPU AI Boost chip most laptops have nowadays.

The CUDA runtime comes from pip (`nvidia-cublas-cu12`, `nvidia-cudnn-cu12`), not
from the driver — it's in `requirements.txt`. You don't need a system CUDA
toolkit install.

---

## Setup

```powershell
# from the project folder
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
```

Then verify the whole environment before wiring anything up:

```powershell
.\.venv\Scripts\python dictate.py --selftest
```

You want `SELFTEST: PASS`. It checks CUDA libraries, model load, the
microphone, a Unicode clipboard round-trip, and that silence transcribes to
nothing. Expected output:

```
CUDA DLL dirs      : 3 registered
CUDA devices       : 1
Compute types      : ['bfloat16', 'float16', ...]
Microphone         : OK at 16000 Hz
Clipboard          : OK (unicode round-trip)
Model 'large-v3-turbo'  : loaded in 4.8s
```

The first run downloads the model (~1.6 GB) to
`%USERPROFILE%\.cache\huggingface`. After that it's fully offline.

### Run it

```powershell
.\.venv\Scripts\python dictate.py
```

Run from an **Administrator** terminal if you want F11 to work while an
elevated window has focus (Task Manager, an admin shell). Unelevated is fine
for ordinary apps.

---

## Start automatically at logon

```powershell
# Administrator PowerShell, in the project folder
.\install_startup.ps1
```

This registers a scheduled task (`WhisperDictationF11`) that launches
`pythonw.exe dictate.py` at logon, elevated and with no console window.

It has to be a scheduled task rather than a Startup-folder shortcut: the
`keyboard` library installs a low-level hook, and an unelevated hook can't see
keystrokes while an elevated window has focus. `-RunLevel Highest` gets
elevation at logon without a UAC prompt every time.

```powershell
Start-ScheduledTask -TaskName WhisperDictationF11   # start without rebooting
.\install_startup.ps1 -Uninstall                    # remove it
```

The installer deliberately sets `-AllowStartIfOnBatteries` and
`-DontStopIfGoingOnBatteries`. The Windows defaults are the opposite, which on
a laptop means dictation silently dies the moment you unplug.

---

## The tray icon

A coloured dot appears in the system tray showing state and language:

| Colour | Meaning |
|---|---|
| Blue | starting up / loading the model |
| Grey | idle, ready |
| Red | recording |
| Amber | transcribing |
| Purple | error — hover for the reason, or check the log |

The letter in the dot is the language mode (`A` = auto). Right-click for
language cycling, a **Status** line with the current detail, **Open log**, and
**Quit**. This is the only way to see and stop a background instance, so it's
worth keeping.

The tray appears **before** the model finishes loading, deliberately: if the
model fails at logon (a game is holding VRAM, the GPU driver isn't ready yet)
you get a purple icon explaining why, instead of an app that silently never
started. Loading is retried 5 times, 20 s apart, before giving up.

---

## Configuration

Everything is at the top of `dictate.py`.

| Setting | Default | Notes |
|---|---|---|
| `HOTKEY` | `"f11"` | Hold to dictate. |
| `LANG_HOTKEY` | `"f10"` | Tap to cycle language. **See the warning below.** |
| `SUPPRESS_HOTKEY` | `True` | Swallows the key so it never reaches the focused app. |
| `MODEL_SIZE` | `"large-v3-turbo"` | See the benchmark below. |
| `COMPUTE_TYPE` | `"float16"` | **Do not change** — see Known issues. |
| `LANGUAGES` | `("en", "nl")` | The only languages `AUTO` may choose between. |
| `BEAM_SIZE` | `5` | `1` is ~0.15s faster but measurably worse on Dutch. |
| `KEEP_MIC_OPEN` | `True` | Keeps the mic stream open with a pre-roll buffer. |
| `PREROLL_SECONDS` | `0.4` | Audio kept from *before* you pressed the key. |
| `MIN_RECORD_SECONDS` | `0.3` | Ignores accidental taps. |
| `MAX_RECORD_SECONDS` | `120` | Watchdog ceiling on one utterance — see below. |
| `SHORT_CLIP_REUSE_SECONDS` | `1.5` | Clips shorter than this reuse the last language. |
| `SILENCE_RMS_THRESHOLD` | `0.004` | Below this loudness, skip transcription — see below. |
| `OUTPUT_MODE` | `"paste"` | `"type"` sends individual keystrokes instead. |
| `CLIPBOARD_RESTORE_DELAY` | `0.6` | Grace period before restoring your old clipboard. |
| `TRAILING_SPACE` | `True` | Appends a space after inserted text. |
| `TRAY_ICON` | `True` | Falls back to headless if pystray is missing. |
| `MODEL_LOAD_ATTEMPTS` | `5` | Retries if the GPU isn't ready at logon. |
| `MODEL_LOAD_BACKOFF` | `20` | Seconds between those retries. |

### The KEY_UP watchdog

Windows does not deliver key-up to a low-level hook when input is redirected
mid-press — a UAC prompt switching to the secure desktop, `Win+L`, or fast user
switching all do this. If that happened while you were holding F11, the app
would sit in "recording" forever and F11 would appear permanently dead.

A watchdog thread force-ends any utterance longer than `MAX_RECORD_SECONDS`
and logs it. Raise the value if you genuinely dictate for over two minutes at
a stretch.

### The silence gate

Whisper reliably *invents* text from near-silence — "Thank you.", "Ondertiteld
door…" and similar are well-known hallucinations. Since this tool pastes its
output automatically, that would insert phantom sentences into your documents.

Anything quieter than `SILENCE_RMS_THRESHOLD` is therefore dropped before it
reaches the model. Measured on this machine: room noise ≈ 0.0015 RMS, speech
0.053–0.095 — a 35–60× gap, so the 0.004 default sits comfortably between.
Verified that speech scaled down to 0.0045 RMS still gets through. If a
genuinely quiet utterance ever gets dropped, lower it; the log records
`below silence gate (rms=…)` every time it fires.

### Clipboard safety

Paste mode borrows your clipboard and puts the old contents back after
`CLIPBOARD_RESTORE_DELAY`. Two protections: concurrent dictations are
serialised so they can't interleave, and the restore is skipped if anything
else changed the clipboard in the meantime, so it can't clobber something you
copied while waiting. If a slow app still misses the paste, raise the delay.

### ⚠ F10 conflicts with debuggers

F10 is **step-over** in VS Code, Visual Studio and most debuggers, and it opens
the menu bar in some apps. Because `SUPPRESS_HOTKEY = True`, this app swallows
it globally — so while dictation is running, F10 will not reach your debugger.

If you debug regularly, change `LANG_HOTKEY` to something unused:

```python
LANG_HOTKEY = "ctrl+alt+l"   # or "f7", "scroll lock", ...
```

### Why the mic stays open

`KEEP_MIC_OPEN = True` holds the input stream open permanently and keeps a
rolling 0.4s pre-roll buffer. This exists because opening a stream on keypress
takes 100–300 ms, during which you're already talking — so the first syllable
gets clipped. The pre-roll captures audio from *before* the keypress and fixes
it properly.

The cost is that Windows shows its microphone-in-use indicator all the time.
Set `KEEP_MIC_OPEN = False` to only open the device while F11 is held, and
accept occasionally losing the first word.

---

## Why `large-v3-turbo`

Measured on this machine (RTX PRO 1000 Blackwell, 8 GB), not guessed:

| | VRAM resident | 12s Dutch clip | 3.7s English | Load |
|---|---|---|---|---|
| **large-v3-turbo** | **2200 MB** | **0.66–0.84 s** | **0.68 s** | 4.1 s |
| large-v3 | 3992 MB | 1.53–2.97 s | 1.09 s | 6.3 s |

English output was **identical** between the two, numbers included. On Dutch,
turbo was if anything *better* — it got `hooggelegen`, `Beukema` and
`strokartonfabriek` right where large-v3 produced `hoog gelegen`, `Beukenma`
and `strookkartonfabriek`. large-v3 costs 1.8 GB more permanently resident and
~2.5× the latency for no gain worth having.

Note that VRAM is held **continuously** while the app runs, not just during
dictation — that's what makes push-to-talk instant instead of a 5-second model
load per press.

`small.en` / `medium.en` / `distil-*` are English-only and cannot do Dutch at
all. If you want to try a different multilingual model, `medium` and `large-v3`
are the realistic alternatives.

---

## Troubleshooting

Log file: `%LOCALAPPDATA%\WhisperDictate\dictate.log` (also on the tray menu).

**`Library cublas64_12.dll is not found`**
The CUDA 12 runtime libraries are missing. The NVIDIA driver does not supply
them — they come from pip:
```powershell
.\.venv\Scripts\pip install nvidia-cublas-cu12 nvidia-cudnn-cu12
```
`dictate.py` registers their location on the DLL search path at import time.

**`ImportError: DLL load failed ... An Application Control policy has blocked this file`**
Windows **Smart App Control** is enabled and hasn't yet cleared the CTranslate2
binaries. It usually resolves itself on the next run once the reputation check
completes. Check with:
```powershell
Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\CI\Policy' |
  Select VerifiedAndReputablePolicyState     # 1 = on, 0 = off, 2 = evaluation
```
Note that turning Smart App Control **off is irreversible** without reinstalling
Windows, so try re-running first.

**Nothing is typed, but the beeps work**
Transcription produced no text. Check the log: `below silence gate (rms=…)`
means the audio was too quiet (wrong input device, muted mic, or you need a
lower `SILENCE_RMS_THRESHOLD`); `0 chars` means the model heard the audio but
recognised no speech.

**F11 does nothing in one specific app**
That app is probably elevated. Run the dictation app as Administrator, or use
the scheduled task, which is already elevated.

**Text appears in the wrong place / paste doesn't work**
Some apps block programmatic paste. Set `OUTPUT_MODE = "type"`.

**It transcribed Dutch as English (or vice versa)**
Short utterances carry little language signal. Tap F10 to pin `EN` or `NL`
instead of relying on `AUTO`.

**Two copies of every utterance**
Two instances are running. The app has a single-instance guard, but if you
started one manually before installing the task, quit it from the tray.

**Beeps work, tray flashes, but text stopped appearing entirely**
Usually the input device vanished (AirPods connected, USB mic unplugged). The
app detects a dead stream and reopens it on the next press, logging
`no audio captured`. If it persists, check which device is the Windows default.

**The icon is purple**
Hover it — the tooltip carries the actual error, and the same text is in the
log. The most common causes are a game holding the VRAM the model needs, and
the GPU driver not being ready when the logon task fired.

**A low double beep and nothing else when I press F11**
The model is still loading, or it failed to load. The tray icon is blue while
loading and purple on failure.

---

## Known issue this script works around

Blackwell GPUs (RTX 50-series / RTX PRO Blackwell, including this one) crash
CTranslate2 with `CUBLAS_STATUS_NOT_SUPPORTED` under `int8` quantization.
`COMPUTE_TYPE` is set to `"float16"` to avoid it. Don't change it to `"int8"`
or `"default"` unless that upstream bug has been fixed.

---

## Uninstall

```powershell
.\install_startup.ps1 -Uninstall
```

Then quit any running instance from the tray. To reclaim disk space, delete
the model cache under `%USERPROFILE%\.cache\huggingface`.

---

## Layout

Four files, no package structure:

| File | |
|---|---|
| `dictate.py` | the whole app — hotkeys, recorder, transcriber, clipboard, watchdog |
| `tray.py` | the tray icon, kept separate so the app still runs if pystray is missing |
| `install_startup.ps1` | registers/removes the logon task |
| `requirements.txt` | |

If you're reading the source, the part worth knowing first is that the keyboard
hook is installed with `suppress=True`, which means its callback gates *every*
keystroke on the machine. So that callback only flips a flag and pushes to a
queue — audio assembly, resampling and transcription all happen on a worker
thread. Nearly all of the non-obvious code in `dictate.py` exists to keep it
that way.

---

## Credits

Built with [faster-whisper](https://github.com/SYSTRAN/faster-whisper) on top of
OpenAI's Whisper models, plus `sounddevice`, `keyboard` and `pystray`.

Written with a lot of help from Claude Opus 5 (Claude Code, on a Claude Pro
subscription) — the tuning values, the benchmarks and the failure modes
documented above are from testing on real hardware, not generated guesses.

Licensed under the [MIT License](LICENSE).
