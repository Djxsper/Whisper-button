# Genie-Whisper-dictation

**F11 push-to-talk dictation — English + Dutch, fully local.**

Hold **F11**, speak, release — the text appears wherever your cursor is.
Everything runs on your own machine; nothing is sent anywhere.

Tap **F10** to change language mode: `AUTO → EN → NL → AUTO`.
In `AUTO` the language is detected per utterance, restricted to English and
Dutch so it can't drift off into German or Afrikaans.

Typical round trip on a short sentence is well under a second on the default
backend, because the model stays resident and the microphone stays open — see
[Why `large-v3-turbo`](#why-large-v3-turbo) and
[Why the mic stays open](#why-the-mic-stays-open).

It runs on either of two backends. **By default it uses your Intel integrated
GPU, which leaves your NVIDIA card's ~2.2 GB of VRAM completely free** for
about 30 ms extra per utterance. Switch to `--backend cuda` for the last tenth
of a second — see [Backends](#backends).

## Requirements

- **Windows.** The hotkey uses a low-level Windows keyboard hook and the paste
  path talks to the Win32 clipboard directly. It will not run on Linux or macOS.
- **An accelerator**, one of:
  - **Intel silicon with an Arc iGPU or an NPU** — Core Ultra and newer (the
    default `openvino` backend). CPU also works, slowly.
  - an **NVIDIA GPU** with ~2.5 GB free VRAM (`--backend cuda`).
- **Python 3.9+** (3.8 is the floor for `os.add_dll_directory`, which the CUDA
  DLL discovery depends on). Tested on 3.14.
- A microphone Windows recognises as the default input device.

`requirements.txt` installs both engines, so switching backends is a flag
rather than a reinstall. Drop `faster-whisper` and the two `nvidia-*` wheels if
you never use `--backend cuda`, or `openvino-genai` if you never use Intel —
`dictate.py` imports each engine lazily, inside the backend that needs it.

The CUDA runtime comes from pip (`nvidia-cublas-cu12`, `nvidia-cudnn-cu12`), not
from the driver. You don't need a system CUDA toolkit install.

---

## Setup

```powershell
# from the project folder
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
```

See what your machine actually offers:

```powershell
.\.venv\Scripts\python dictate.py --list-devices
```

```
cuda      : 1 device(s), compute types ['bfloat16', 'float16', ...]
openvino  : 2026.3.0
            CPU      Intel(R) Core(TM) Ultra 7 255H  ['BF16', 'FP32', 'FP16', 'INT8', ...]
            GPU.0    Intel(R) Graphics (iGPU)  ['FP32', 'FP16', 'INT8', ...]
            GPU.1    NVIDIA RTX PRO 1000 Blackwell ... (dGPU)  ['FP32', 'BIN', 'INT8', ...]
            NPU      Intel(R) AI Boost  ['FP16', 'INT8', 'EXPORT_IMPORT']
```

(`GPU.1` is your NVIDIA card seen through OpenVINO's OpenCL plugin. It reports
no FP16 support and benchmarks at zero — ignore it, and use the `cuda` backend
for that card.)

Then verify the whole environment before wiring anything up:

```powershell
.\.venv\Scripts\python dictate.py --selftest
```

You want `SELFTEST: PASS`. It checks the accelerator and its libraries, model
load, the microphone, a Unicode clipboard round-trip, and that silence
transcribes to nothing. Expected output:

```
Backend            : openvino on GPU
Model              : OpenVINO/whisper-large-v3-turbo-int8-ov
OpenVINO           : 2026.3.0
Devices            : ['CPU', 'GPU.0', 'GPU.1', 'NPU']
                     GPU.0: Intel(R) Graphics (iGPU)
Compile cache      : C:\Users\you\AppData\Local\WhisperDictate\ov-cache
                     warm, 62 files, 841 MB
Microphone         : OK at 16000 Hz
Clipboard          : OK (unicode round-trip)
Model load         : 4.3s (openvino 'OpenVINO/whisper-large-v3-turbo-int8-ov' on GPU)
Transcribe (silence): '' (empty is correct)
```

The first run downloads the model (~820 MB for the OpenVINO int8 build, ~1.6 GB
for the CUDA one) to `%USERPROFILE%\.cache\huggingface`, and compiles it once
for your device. After that it's fully offline.

### Run it

```powershell
.\.venv\Scripts\python dictate.py                  # default: Intel iGPU
.\.venv\Scripts\python dictate.py --backend cuda   # NVIDIA GPU
.\.venv\Scripts\python dictate.py --backend npu    # Intel AI Boost NPU
```

Run from an **Administrator** terminal if you want F11 to work while an
elevated window has focus (Task Manager, an admin shell). Unelevated is fine
for ordinary apps.

---

## Start automatically at logon

```powershell
# Administrator PowerShell, in the project folder
.\install_startup.ps1

.\install_startup.ps1 -Backend igpu   # or npu / cpu / cuda / openvino
```

This registers a scheduled task (`WhisperDictationF11`) that launches
`pythonw.exe dictate.py` at logon, elevated and with no console window.
`-Backend` adds `--backend <name>` to the task's command line.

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

The same applies to the OpenVINO backend's one-off compile: the icon stays blue
and the tooltip reads `compiling for GPU - first run only` for as long as it
takes, rather than looking hung.

---

## Backends

Two engines, same hotkeys, same behaviour. Pick with `BACKEND` in `dictate.py`,
the `--backend` flag, or the `WHISPER_DICTATE_BACKEND` environment variable.

| `--backend` | Engine | Runs on |
|---|---|---|
| `igpu` *(default)* | OpenVINO GenAI | Intel Arc integrated GPU |
| `cuda` | faster-whisper / CTranslate2 | your NVIDIA GPU |
| `npu` | OpenVINO GenAI | Intel AI Boost NPU |
| `cpu` | OpenVINO GenAI | CPU |

`openvino` is also accepted and uses whatever `OPENVINO_DEVICE` says, which
defaults to `"GPU"` — the iGPU — for the reasons in the table below.

### Why the iGPU is the default

The `cuda` backend holds **~2.2 GB of VRAM for as long as the app runs** — not
just while you're dictating. That's the price of instant push-to-talk, and it's
2.2 GB a game or another model can't have. Both OpenVINO devices allocate
**nothing at all** on the NVIDIA card.

The iGPU gives that 2.2 GB back for **about 30 ms per utterance** (0.34 s vs
0.31 s on a 5.3 s clip). That is the entire trade.

### One-time compile ≠ per-utterance cost

Worth being explicit, because the numbers below are easy to misread:

| | when | iGPU |
|---|---|---|
| Compile the model | **once, ever** — cached to disk afterwards | ~13 s |
| Start the app | once per logon, in the background while the tray is already up | 4.3–7.8 s |
| **Transcribe an utterance** | **every time you press F11** | **0.34 s** |

You never wait for a compile to dictate. The compile happens on the very first
run and is written to `%LOCALAPPDATA%\WhisperDictate\ov-cache`; startup after
that is a cache read.

### Measured, on this machine

Core Ultra 7 255H (Intel AI Boost NPU + Arc iGPU) with an RTX PRO 1000
Blackwell, 8 GB. Steady-state second pass, `large-v3-turbo`, same clips
throughout.

| | `igpu` *(default)* | `cuda` | `npu` |
|---|---|---|---|
| **VRAM held on the NVIDIA card** | **0** | **~2200 MB** | **0** |
| System RAM (working set) | ~1460 MB | ~780 MB | ~3860 MB |
| Model on disk | 820 MB (int8) | 1.6 GB (fp16) | 820 MB (int8) |
| Compile cache on disk | 841 MB | n/a | 2193 MB |
| **First** start — compiles the model, once ever | ~13 s | n/a | **~360 s** |
| App start, warm cache (background, at logon) | 4.3–7.8 s | 2.9 s | 6.4 s |
| **Per utterance — 1.7 s clip** | 0.29 s | 0.28 s | 1.61 s |
| **Per utterance — 5.3 s clip** | **0.34 s** | **0.31 s** | 1.71 s |
| Per utterance — 24.9 s clip | 0.95 s | 0.60 s | 2.36–2.57 s |
| Per utterance — 52.1 s clip | 1.93–2.12 s | 1.36 s | 5.19 s |
| `AUTO` language detection | folded into the decode | +0.24 s (separate pass) | folded into the decode |
| Beam search | **not supported** | yes (`BEAM_SIZE = 5`) | **not supported** |

Three things worth reading off that table:

**The iGPU costs 30 ms per utterance and saves 2.2 GB of VRAM**, which is why
it's the default. In `AUTO` mode it's actually *ahead* of the NVIDIA card —
0.37 s end to end against 0.55 s for CUDA, because CUDA needs a separate
0.24 s language-detection pass and OpenVINO gets the language out of the decode
it was doing anyway. Where CUDA pulls ahead is long clips: on a 52 s recording
it's 1.36 s against 1.93 s.

**The iGPU also beats the NPU on every axis measured**, which is why it's the
default *Intel* device: ~4× the speed on short clips, a first compile of seconds
rather than six minutes, 2.4 GB less RAM and 1.35 GB less disk.

**The NPU is not the fast option.** At ~1.8 s on a short sentence it's about 5×
slower than CUDA and 4× slower than the iGPU, and it wants 3.9 GB of system RAM
and a 2.2 GB blob cache to do it. What it buys you is leaving *both* the NVIDIA
card and the iGPU free — useful if something else is already hammering the
integrated graphics — and, in principle, lower power draw, though that was not
measured here. It's perfectly usable for dictation, where you're reading the
result rather than racing it, but pick it deliberately, not by default.

**Both OpenVINO devices decode greedily.** `num_beams > 1` raises on both
(`Cannot set a new bigger shape to this tensor` on the NPU, `Not Implemented` on
the iGPU), so `BEAM_SIZE` applies to the `cuda` backend only. Beam search is the
setting that measurably helped Dutch compound words, so expect slightly weaker
Dutch on the OpenVINO backends — **this is the one reason to keep `--backend
cuda` around**, and it has not been measured (see below).

### The first run compiles the model

OpenVINO compiles the network for the target device on first load. Compiled
blobs are cached in `%LOCALAPPDATA%\WhisperDictate\ov-cache`.

On the **iGPU** that's ~13 s once, then 2.3 s per start — barely worth noticing.

On the **NPU** it measured **357.8 s**, against 8.2 s from cache afterwards. That
cache is therefore not optional: delete it and you pay the six minutes again, at
logon, from a scheduled task, with no window to explain the wait. The tray icon
shows `compiling for NPU - first run only` while it happens and the log records
it, but **run `--selftest` once by hand before installing the logon task** so the
compile happens somewhere you can watch it. `install_startup.ps1 -Backend`
reminds you to.

Budget the disk either way: the cache measured **841 MB** for the iGPU (62 files)
and **2193 MB** for the NPU (2 blobs), on top of the 820 MB model download. Each
device gets its own blobs, so switching between them means keeping both.

### Which model

`OPENVINO_MODEL` defaults to
[`OpenVINO/whisper-large-v3-turbo-int8-ov`](https://huggingface.co/OpenVINO/whisper-large-v3-turbo-int8-ov)
— 820 MB, and it transcribed identically to the fp16 build (1.6 GB) in testing.
The NPU only advertises `INT8` and `FP16` anyway.

Point `OPENVINO_MODEL` at a local directory to use your own converted IR and
skip the download. The stateful export the official repos ship works fine on
the NPU with OpenVINO ≥ 2025.1 — you do **not** need `--disable-stateful` or an
NPU-specific rebuild, despite what older guides say.

### Using it for the logon task

The task runs `dictate.py` with no arguments, so it picks up whatever `BACKEND`
says — the iGPU by default. To pin something else explicitly:

```powershell
.\install_startup.ps1 -Backend cuda
```

That bakes `--backend cuda` into the scheduled task's command line. Or set it
in the environment, which the task inherits:

```powershell
[Environment]::SetEnvironmentVariable('WHISPER_DICTATE_BACKEND', 'igpu', 'User')
```

Environment variables are read at startup: `WHISPER_DICTATE_BACKEND`,
`WHISPER_DICTATE_OV_DEVICE`, `WHISPER_DICTATE_OV_MODEL`,
`WHISPER_DICTATE_OV_CACHE`. Editing `BACKEND` in `dictate.py` works too — the
precedence is flag, then environment, then the constant.

There is deliberately **no automatic fallback** between backends. If you asked
for the NPU and the NPU isn't there, you get a purple tray icon saying so —
quietly loading CUDA instead would take back the VRAM you switched to reclaim,
and you'd have no way to tell.

### Dutch accuracy on OpenVINO is unmeasured

Every benchmark above is English. The test clips were generated with Windows
SAPI, and no Dutch voice is installed on this machine — so the one place the
OpenVINO backends are known to be theoretically weaker (greedy decoding, which
is what helped Dutch compound words like `strokartonfabriek`) is exactly the
place there is no data.

If Dutch comes out worse than you remember, that's the likely cause. Tap F10 to
pin `NL` rather than relying on `AUTO`, and if it's still worse, switch back:

```powershell
.\.venv\Scripts\python dictate.py --backend cuda
```

---

## Configuration

Everything is at the top of `dictate.py`.

| Setting | Default | Notes |
|---|---|---|
| `HOTKEY` | `"f11"` | Hold to dictate. |
| `LANG_HOTKEY` | `"f10"` | Tap to cycle language. **See the warning below.** |
| `SUPPRESS_HOTKEY` | `True` | Swallows the key so it never reaches the focused app. |
| `BACKEND` | `"cuda"` | `"openvino"`, or the shorthands `"npu"` / `"igpu"` / `"cpu"`. See [Backends](#backends). |
| `MODEL_SIZE` | `"large-v3-turbo"` | `cuda` backend. See the benchmark below. |
| `COMPUTE_TYPE` | `"float16"` | `cuda` backend. **Do not change** — see Known issues. |
| `OPENVINO_DEVICE` | `"GPU"` | `openvino` backend. The Intel iGPU; `"NPU"` is ~4× slower, `"CPU"` works anywhere. |
| `OPENVINO_MODEL` | `…-turbo-int8-ov` | A Hugging Face repo id, or a local IR directory. |
| `OPENVINO_CACHE_DIR` | `…\WhisperDictate\ov-cache` | Compiled blobs. Deleting it costs ~6 min on the NPU. |
| `LANGUAGES` | `("en", "nl")` | The only languages `AUTO` may choose between. |
| `BEAM_SIZE` | `5` | `cuda` only — the OpenVINO devices can't beam-search. `1` is ~0.15s faster but measurably worse on Dutch. |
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

There's a second filter behind it. Noise sitting just *above* the threshold —
a fan, a hum — still reaches the model, and Whisper answers it with a lone
`.` or `...`. The `cuda` backend's VAD pre-filter drops those before they
become segments, but OpenVINO's pipeline has no VAD (a quiet 220 Hz tone
transcribed to `"."` on both Intel devices). So any result containing no
letter or digit is discarded on both backends and logged as
`discarding punctuation-only result`.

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
load per press. If that 2.2 GB is the problem rather than the latency, that's
exactly what the [OpenVINO backends](#backends) are for.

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
lower `SILENCE_RMS_THRESHOLD`); `discarding punctuation-only result` means the
model heard noise rather than speech; `0 chars` means the model heard the audio
but recognised no speech.

### OpenVINO backend

**`OSError: [WinError 1314] A required privilege is not held by the client`**
The model download died partway through. `huggingface_hub` links its cache
entries with symlinks, and Windows refuses those unless you have Developer Mode
on or are running elevated. `dictate.py` sets `HF_HUB_DISABLE_SYMLINKS=1`
before importing it, so this shouldn't happen — but if you hit it from your own
script, set the same variable:
```powershell
$env:HF_HUB_DISABLE_SYMLINKS = '1'
```

**Startup hangs for minutes with a blue tray icon on the first NPU run**
That's the model compiling. ~360 s on the NPU, once, then 8.2 s from the cache
in `%LOCALAPPDATA%\WhisperDictate\ov-cache`. Hover the tray icon — it says
`compiling for NPU - first run only`. Run `--selftest` by hand before
installing the logon task so this happens where you can see it.

**`RuntimeError: ... Cannot set a new bigger shape to this tensor`**
Something asked an OpenVINO device for beam search. `BEAM_SIZE` applies to the
`cuda` backend only; the OpenVINO path decodes greedily because neither Intel
device supports it.

**`OpenVINO device 'NPU' not available; this machine offers [...]`**
Exactly what it says — run `dictate.py --list-devices`. Usually a missing or
outdated Intel NPU driver, or a machine without an NPU at all. There's no
automatic fallback by design; pick a device from the list with
`--device GPU` or `--device CPU`.

**Intel silicon with no NPU**
Fine — use `--backend igpu`, which is the faster option anyway and only needs
the integrated graphics driver.

**Dutch is noticeably worse than on the `cuda` backend**
Expected. Beam search is what helped Dutch compound words, and the OpenVINO
devices can't do it. Pin `NL` with F10 rather than relying on `AUTO`, or switch
back to `--backend cuda` when Dutch accuracy matters more than VRAM.

**`GPU.1` shows up in `--list-devices` as my NVIDIA card**
That's OpenVINO's OpenCL plugin seeing it. It reports no FP16 support and
benchmarks at zero GOPS — don't use it. Use `--backend cuda` for that card.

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
log. The most common causes are a game holding the VRAM the model needs, the
GPU driver not being ready when the logon task fired, and — on the OpenVINO
backend — the requested device not being present.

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
the model cache under `%USERPROFILE%\.cache\huggingface` and, if you used the
OpenVINO backend, `%LOCALAPPDATA%\WhisperDictate`.

---

## Layout

Four files, no package structure:

| File | |
|---|---|
| `dictate.py` | the whole app — hotkeys, recorder, backends, transcriber, clipboard, watchdog |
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

Built with [faster-whisper](https://github.com/SYSTRAN/faster-whisper) and
[OpenVINO GenAI](https://github.com/openvinotoolkit/openvino.genai) on top of
OpenAI's Whisper models, plus `sounddevice`, `keyboard` and `pystray`. The
OpenVINO IR comes from the
[OpenVINO org on Hugging Face](https://huggingface.co/OpenVINO/whisper-large-v3-turbo-int8-ov).

Written with a lot of help from Claude Opus 5 (Claude Code, on a Claude Pro
subscription) — the tuning values, the benchmarks and the failure modes
documented above are from testing on real hardware, not generated guesses.

Licensed under the [MIT License](LICENSE).
