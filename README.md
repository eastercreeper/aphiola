# Karaoke Pitch Coach

A native cross-platform desktop karaoke app (PySide6) that turns YouTube links into
pitch-scored sing-along sessions — no browser UI and no web server.

Paste one or more YouTube URLs, let the background worker download the audio,
separate vocals from the instrumental with an ONNX model, and extract the lead
vocal's target pitch. Then sing along while the app listens to your microphone,
draws your live pitch over the scrolling target notes, and scores you in real
time.

## Features

- **YouTube URL queue** — paste multiple URLs (one per line) and press
  **Add to Queue**. The queue shows `Queued`, `Processing`, `Ready`, and `Error`
  for every entry.
- **Background processing (`QThread`)** — downloading (`yt-dlp`), vocal
  separation (`audio-separator` + ONNX `UVR-MDX-NET-Inst_HQ_3.onnx`) and pitch
  extraction (`librosa.pyin`) run off the UI thread, so the window stays
  responsive.
- **Automatic GPU acceleration** — vocal separation uses the best available
  ONNX Runtime provider: **CUDA** on Linux/NVIDIA, **DirectML** on Windows
  AMD/NVIDIA (with conservative DirectML memory settings), and gracefully
  falls back to **CPU**. The active compute device (`GPU (CUDA)`,
  `GPU (DirectML)`, or `CPU`) is shown in the status bar.
- **Per-song cache** — everything is stored under `cache/<video_id>/`; re-running
  a song reuses the cached audio, stems, chart, and target pitch instead of
  re-downloading or re-separating.
- **Hybrid synced chart lookup** — for each song, a cached UltraStar `chart.txt`
  is used first; optionally **USDB Login** saves credentials in `config.json`
  (git-ignored) so the app can look up a synced USDB chart, then falls back to a
  GitHub `.txt` chart lookup, and finally to AI pitch segmentation of
  `vocals.wav`. The status bar shows `Notes: USDB Chart`, `Notes: GitHub Chart`,
  or `Notes: AI Detected`.
- **Smart USDB search for non-English / anime songs** — builds multiple search
  queries from `info.json` (cleaned track + artist, `alt_title` or English/
  Romaji tags, artist-only, and cleaned YouTube title), prioritises exact
  artist/title results, checks up to 15 candidates for artist searches, and
  matches detail pages by YouTube video ID (`#VIDEO:` / `#YOUTUBE:` tags or
  embed URLs). Detailed `[USDB]` logs are printed to the terminal (login status,
  queries tried, candidate counts, matched song ID).
- **Re-fetch Chart** — select any queued song and click **Re-fetch Chart** to
  clear its cached chart (`chart.txt`, source metadata, and target pitch) and
  immediately re-run online chart lookup without re-downloading audio or
  re-separating `vocals.wav` / `instrumental.wav`.
- **Queue cleanup controls** — select a song and click **Remove** (or press
  **Delete** in the queue) to remove it; **Clear Queue** empties the queue.
  Removing a playing song stops playback cleanly, and removing a processing
  song cancels its background job. Right-click a queue item for **Remove from
  Queue** or **Delete Cached Files** (removes `cache/<video_id>/`).
- **Synced lyrics** — when the chart contains lyrics, the active lyric line
  (with the current syllable highlighted) and the upcoming line appear directly
  above the pitch canvas, synchronized to playback.
- **Clean target note blocks** — target pitch is cleaned with adaptive
  reverb-tail trimming, global tuning correction (`librosa.estimate_tuning`),
  a 5-frame median filter against octave glitches, and merging into discrete
  SingStar-style note blocks. Cached songs automatically regenerate note
  blocks from `vocals.wav` when the version changes.
- **Real-time audio playback (`sounddevice`)** — plays `instrumental.wav` and
  `vocals.wav` in one lock-free, allocation-free callback using a `blocksize`
  of 2048 frames. The **Instrumental Only / Original / Guide Vocals** button
  crossfades smoothly mid-song (no clicks or restarts).
- **Microphone selector + live level meter** — a toolbar dropdown lists every
  audio input device (`sounddevice.query_devices()` with
  `max_input_channels > 0`), defaulting to the system input. Switching devices
  reopens the stream cleanly at the device's native sample rate (mono or
  stereo, using channel 0), while a level meter next to the Microphone button
  shows live RMS input so you can confirm the mic is hearing you.
- **Live microphone pitch (`sounddevice` + numpy YIN)** — captures with
  `blocksize=2048` and high latency for clean, overflow-free input, updates
  the RMS meter first, then detects pitch with an FFT-accelerated YIN within
  **65–1100 Hz (C2–C6)** using parabolic trough interpolation and octave-
  continuity smoothing (isolated 2× / 0.5× octave flips are folded back unless
  sustained for more than 4 frames). Stream status warnings/errors are logged
  and shown in the status bar.
- **Scrolling pitch canvas (`QPainter`)** — target vocal note blocks are drawn
  as clean horizontal bars that scroll past a playhead; notes you hit turn
  green/amber, and your live pitch appears as an amber trail. Chart-sourced
  notes keep their lyric syllables and golden-note flags, and audio is still
  downloaded and separated so guide vocals work with every chart source. Only notes inside
  the visible window (`playhead − 2 s` to `playhead + 6 s`) are drawn, located
  with `bisect` so long songs stay smooth.
- **Octave-folded live pitch display** — the **Octave Fold Display** toolbar
  toggle (on by default) shifts the displayed microphone trail by whole octaves
  (`round((target_midi - raw_sung_midi) / 12) * 12`) onto the active target
  note (or the median target pitch in the nearby window between notes). A
  lower-range singer on a C5 song can therefore see their C3/C4 trail directly
  over the C5 bar with exact sharp/flat microtonal deviation preserved. The
  readout shows both octaves, e.g. `You: C3 → C5`.
- **Live accuracy score** — octave-tolerant pitch-class comparison (modulo 12),
  awarding full points within **±0.6 semitones** and partial credit within
  **±1.1 semitones**, rolling over the last ~8 seconds of singing, with
  per-note target/you readout and feedback.
- **Microphone latency offset** — a `-300 ms` to `+300 ms` slider shifts your
  live pitch against the song timeline to compensate for audio output + mic
  input delay (positive values move your live pitch earlier).

## Requirements

- Python **3.11+**
- A working audio output device (speakers/headphones) and microphone
- `ffmpeg` is resolved automatically from the **`imageio-ffmpeg`** package
  (no system ffmpeg install required); system `PATH` is used as a fallback.

Python dependencies are listed in [`requirements.txt`](requirements.txt):
`PySide6`, `sounddevice`, `numpy`, `librosa`, `soundfile`, `yt-dlp`,
`imageio-ffmpeg`, `audio-separator`, and `onnxruntime`.

## Setup

### Windows (PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Linux / macOS

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run

From the project root, with the virtual environment activated:

```bash
python main.py
```

That's it — the app starts directly as a native desktop window. (There is no
FastAPI server, no browser tab, and no separate frontend build step.)

### First run notes

- The first vocal separation downloads the ONNX model
  `UVR-MDX-NET-Inst_HQ_3.onnx` (~67 MB) into `models/`. Later songs reuse it.
- A song's first run downloads and converts its audio (~3–5 MB per minute),
  then separates stems and extracts pitch. Processing is much faster on a GPU
  when CUDA or DirectML is available; progress is shown under the queue and in
  the status bar while the UI remains usable.
- The status bar shows the active ONNX compute device, e.g. `Compute: GPU
  (CUDA)`, `Compute: GPU (DirectML)`, or `Compute: CPU`, plus the target-note
  source badge (`Notes: USDB Chart`, `Notes: GitHub Chart`, or
  `Notes: AI Detected`). Separation falls back to CPU automatically if a GPU
  provider cannot initialize.
- **USDB Login** is optional. Click **USDB Login** in the top toolbar to save
  your USDB username/password to the git-ignored `config.json`; without
  credentials the app skips USDB and tries GitHub before falling back to AI
  pitch detection. GitHub code search may require authentication/rate limits;
  failures are ignored cleanly and fall through to AI detection.
- On Windows, allow microphone access for desktop apps
  (**Settings → Privacy & security → Microphone**). The app opens the system
  default input and output devices; use the microphone dropdown if you want a
  different input.
- On Linux, audio goes through PortAudio/PipeWire/PulseAudio; no
  ALSA-specific code is used by the app.

## How to use

1. Paste one or more YouTube URLs into the text box (one per line) and click
   **Add to Queue**.
   - Invalid links are added to the queue with status `Error` and an
     explanation.
   - Duplicate video IDs already in the queue are skipped.
2. Wait for a song to reach **Ready**. The first finished song loads and starts
   automatically; double-click any other Ready song to load and play it. Use
   **USDB Login** in the top toolbar if you want synced USDB charts.
   - To retry chart lookup for a song (for example after adding USDB
     credentials or updating a chart source), select it in the queue and click
     **Re-fetch Chart**. The cached chart is cleared and looked up again while
     the downloaded audio and separated stems are kept; if no online chart is
     found, AI pitch detection is re-run from the cached `vocals.wav`.
   - Use **Remove** (or the **Delete** key), **Clear Queue**, or the queue
     item's right-click menu to clean up songs; **Delete Cached Files** removes
     that song's `cache/<video_id>/` directory.
3. Sing along with the scrolling target note bars and the synced lyric lines
   above them:
   - **Play / Pause** and **Restart** control playback.
   - **Instrumental Only** plays the backing track alone.
   - **Original / Guide Vocals** mixes the guide vocal back in for reference;
     switch any time, even in the middle of a song.
   - **Microphone** starts/stops live pitch tracking, and the **mic dropdown**
     beside it selects the input device (switching while live reopens the
     stream cleanly). The small meter between the dropdown and the button shows
     the live input level — sing or speak to confirm it moves. If no input
     device is available, playback still works and the mic status explains
     the issue.
   - **Mic latency offset** (`-300 ms` … `+300 ms`): if your pitch appears late
     relative to the target notes, move the slider toward positive values until
     your amber pitch trail lines up with the target line. The score and note
     feedback use the same offset.
4. The **Live Accuracy** card shows the rolling percentage from the last ~8
   seconds of scored notes. Octave errors are ignored: singing A3 when the
   target is A4 still counts as a perfect pitch-class match.
5. The small status label below the queue shows the current processing step or
   error message.

## How it works

### `pipeline.py`

Pure-Python media pipeline with one cache directory per video ID:

```
cache/<video_id>/
├── source.wav         # audio downloaded by yt-dlp, decoded via bundled ffmpeg
├── info.json          # title, duration, uploader, URL + chart-search metadata
├── vocals.wav         # isolated lead vocal (ONNX MDX-Net)
├── instrumental.wav   # isolated backing track
├── chart.txt          # optional cached UltraStar chart (USDB / GitHub)
├── chart_source.json  # optional chart source metadata
└── pitch_target.json  # {"version": 3, "tuning": ..., "points": [...], "notes": [...]}
```

Stages are skipped when their cached output already exists. `pitch_target.json`
is versioned: when the pitch algorithm changes (currently `version: 3`), songs
with an older cache automatically re-extract pitch and note blocks from the
cached `vocals.wav` without re-downloading or re-separating the audio. Each
AI note block is `{"start_time", "end_time", "midi_note", "confidence"}`.
Chart-sourced note blocks use the same timing/pitch fields plus `lyric`,
`is_golden`, and `source`. Chart priority is cached `chart.txt` → USDB (when
credentials exist in `config.json`) → GitHub code search → AI pitch detection
(`"source": "ai_detected"`). `download_audio(...)` keeps yt-dlp music metadata
(`track`, `artist`, `creator`, `alt_title`, `tags`, `channel`) in `info.json`
so USDB searches work for Japanese/anime tracks whose YouTube title differs from
the USDB (often Romaji) title. RFC/HTML parsing uses only the Python standard
library (`urllib.request`, `http.cookiejar`, `json`).

1. `extract_video_id(url)` — accepts `youtube.com/watch?v=…`, `youtu.be/…`,
   Shorts, Live, Embed, music.youtube.com, or a bare 11-character video ID.
2. `download_audio(...)` — uses the `yt-dlp` Python API with
   `ffmpeg_location` pointing at `imageio-ffmpeg`'s bundled ffmpeg.
3. `separate_vocals(...)` — uses `audio-separator` with the ONNX model
   `UVR-MDX-NET-Inst_HQ_3.onnx` to produce `vocals.wav` and
   `instrumental.wav`. It selects CUDA (Linux) or DirectML (Windows) when
   available in `onnxruntime.get_available_providers()`, uses conservative
   `segment_size=256` / `batch_size=1` MDX settings on DirectML, and retries on
   `CPUExecutionProvider` if GPU initialization or inference fails.
4. `parse_ultrastar_txt(...)` — parses cached/downloaded UltraStar charts
   (`#BPM`, `#GAP`, `#RELATIVE`, `:`, `*`, `F`, `-` line breaks) into timed note
   blocks with lyrics and golden flags. `fetch_usdb_chart(...)` logs in with a
   cookie jar, searches USDB with `limit=50` using queries built from `info.json`
   (track+artist, alt_title/Romaji tags, artist-only, cleaned title), prioritises
   candidates by exact artist/title, checks up to 15 detail pages for artist
   searches, matches the YouTube video ID in `#VIDEO:` / `#YOUTUBE:` tags or
   embed URLs, and extracts the chart text. `fetch_github_chart(...)` queries the
   GitHub code search API and converts matching blob URLs to raw downloads. All
   network and parse errors return `None` so processing falls through cleanly.
5. `extract_pitch(...)` — runs `librosa.pyin` (C2–C7, 22.05 kHz, hop 512) on
   `vocals.wav`. Before pitch tracking it trims low-energy reverb tails with an
   adaptive RMS noise floor and estimates global tuning with
   `librosa.estimate_tuning`, subtracting it so slightly sharp/flat uploads snap
   to 12-TET. It keeps frames where pYIN's `voiced_flag` is true **or**
   `voiced_prob >= 0.25`, applies a 5-frame median filter to remove single-frame
   octave jumps, then merges consecutive frames within ±0.45 semitones into
   note blocks (bridging gaps < 60 ms and dropping blips < 70 ms). Saves the
   versioned `pitch_target.json` (version 3).
6. `process_song(url)` always downloads and separates the audio, then selects
   chart notes by priority and falls back to AI pitch detection, returning
   paths, metadata, pitch points, note blocks, and the note `source`.
7. `refetch_chart(video_id)` clears cached chart/pitch artifacts and repeats
   the online chart lookup (then AI pitch extraction from cached `vocals.wav` if
   needed) without downloading or separating audio again.

You can also exercise the pipeline from the command line:

```bash
python pipeline.py "https://www.youtube.com/watch?v=VIDEO_ID"
```

### `main.py`

- **`PipelineThread(QThread)`** — calls `pipeline.process_song` (or
  `pipeline.refetch_chart` in re-fetch mode) and emits progress / completion
  signals back to the UI thread. Queued jobs start automatically, one at a time.
  Closing the window requests cancellation and waits briefly for the worker.
- **`AudioEngine`** — loads both stems into float32 arrays and mixes them inside
  a `sounddevice.OutputStream` callback with `blocksize=2048`. The callback is
  lock-free and allocation-free (preallocated scratch/gain buffers, in-place
  ufuncs, only array slicing). Guide-vocal gain ramps over 30 ms when toggled,
  so switching mid-song is smooth.
- **`MicrophoneThread(QThread)`** — opens a mono or stereo
  `sounddevice.InputStream` for the selected device at its native
  `default_samplerate` (using channel 0) with `blocksize=2048` and
  `latency="high"`. It updates the RMS level meter before running a vectorized
  numpy YIN detector (`np.fft.rfft` / `np.fft.irfft`) clamped to 65–1100 Hz,
  with parabolic trough interpolation, an RMS silence gate, a confidence gate,
  octave-continuity smoothing, and 3-frame median smoothing. Stream
  warnings/errors are forwarded to the status bar.
- **`PitchCanvas(QWidget)`** — custom `QPainter` widget with an 8-second
  scrolling window (2 s before / 6 s after the playhead). It uses `bisect` on
  the sorted target timestamps/note starts to draw only the visible slice of the
  song. Draws semitone and time grids, clean horizontal target note bars, the
  live amber trail and marker, and the playhead.
- **`UsdbLoginDialog(QDialog)`** — compact username/password dialog (masked
  password field) opened from the **USDB Login** top-toolbar button; saves
  credentials to `config.json`.
- **`LyricDisplay(QWidget)`** — active and upcoming synced lyric lines above
  the canvas, highlighting the current syllable as playback advances.
- **`MainWindow`** — URL input, queue list with **Re-fetch Chart**, **Remove**,
  **Clear Queue**, Delete shortcut and queue context-menu actions, top toolbar,
  transport/audio-mode controls, microphone device dropdown + RMS level meter,
  latency offset slider, live readouts, synced lyrics, a 30 Hz UI refresh timer,
  and a status bar with the target-note source badge and active compute device.

Scoring uses an octave-tolerant pitch-class distance:

```python
distance = abs(((live_midi - target_midi + 6) % 12) - 6)  # 0 .. 6 semitones
# 1.0 within ±0.6 semitones; partial credit (0.5..1.0) down to ±1.1; 0 beyond
```

## Troubleshooting

- **“Microphone unavailable”** — check the OS default input device and
  microphone permissions, pick the right input in the mic dropdown, and toggle
  **Microphone** off and on again. If the level meter stays at zero while you
  sing, select a different input device. Audio playback and the pitch canvas
  still work without a microphone.
- **Mic level meter moves but no pitch appears** — the RMS meter responds to any
  input; pitch tracking additionally needs a clear sung note (or strong speech
  vowel) within C2–C6. Try singing closer to the mic and check the status bar for
  stream warnings.
- **Status bar shows `Compute: CPU`** — no usable CUDA/DirectML ONNX Runtime
  provider was detected or the GPU provider failed and separation fell back to
  CPU. Install the matching `onnxruntime-gpu` (CUDA) or `onnxruntime-directml`
  (Windows) package and update GPU drivers for acceleration.
- **“Playback unavailable”** — make sure an output device is enabled as the
  system default and not exclusively held by another app; press Play again after
  fixing it.
- **YouTube download error** — update `yt-dlp` (`pip install -U yt-dlp`); some
  videos may be region-, age-, or copyright-restricted.
- **First separation looks stuck** — it is downloading the ~67 MB ONNX model
  into `models/`; later songs start immediately. Progress appears in the console
  when launched from a terminal.
- **My pitch line is consistently late/early** — adjust the mic latency offset
  slider; typical speaker + microphone setups need roughly `+40` to `+200 ms`.
- **Re-processing a song** — delete `cache/<video_id>/` (or a specific file
  inside it) to force that stage to run again.
