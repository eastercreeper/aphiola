"""Aphiola Torture Device - native PySide6 desktop app (Milestone 1).

Features:
  * Queue multiple YouTube URLs; a background QThread downloads, separates
    vocals/instrumental and extracts target pitch for each song.
  * Real-time audio playback via sounddevice, with a smooth mid-song toggle
    between "Instrumental Only" and "Original / Guide Vocals".
  * Real-time microphone pitch tracking (numpy YIN) converted to MIDI.
  * Custom QPainter scrolling pitch canvas, live octave-tolerant accuracy
    score, and a -300 ms .. +300 ms microphone latency offset slider.
"""

from __future__ import annotations

import bisect
import html
import json
import math
import shutil
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtGui import (
    QColor,
    QFont,
    QKeySequence,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QInputDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSlider,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

import pipeline


def _resolve_app_dir() -> Path:
    """Resolve the writable application directory.

    When frozen by PyInstaller, persistent data (cache/, models/, config.json)
    must be stored beside the executable (NOT under ``sys._MEIPASS``), so
    downloaded models, cached songs and USDB credentials survive restarts.
    """
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


APP_DIR = _resolve_app_dir()
CACHE_DIR = APP_DIR / "cache"
MODELS_DIR = APP_DIR / "models"
CONFIG_PATH = APP_DIR / "config.json"

# ---------------------------------------------------------------------------
# Pitch helpers (shared by the microphone worker, scoring and the canvas)
# ---------------------------------------------------------------------------

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

MIC_SAMPLE_WINDOW = 4096
MIC_ANALYSIS_HOP = 2048
MIC_BLOCK_SIZE = 2048
MIC_FMIN = 65.0  # C2
MIC_FMAX = 1100.0  # C6
# Low RMS gate so quiet speaking / singing frames still reach the confidence
# check; noise and silence are rejected by the YIN confidence gate below.
MIC_RMS_GATE = 0.002
MIC_METER_SCALE = 8.0  # RMS -> 0..1 level meter (0.125 RMS = full bar)
MIC_MIN_CONFIDENCE = 0.50
MIC_INPUT_CHANNELS = 2  # capture stereo when available; use channel 0 only
MIC_OCTAVE_SUSTAIN_FRAMES = 4  # accept an octave flip only after >4 frames
AUDIO_BLOCK_SIZE = 2048  # sounddevice OutputStream callback block size
AUDIO_MAX_CALLBACK_FRAMES = 8192  # preallocated scratch capacity (>= block)
SCORE_FULL_SEMITONES = 0.60  # full points within ±0.6 semitones (modulo 12)
SCORE_PARTIAL_SEMITONES = 1.10  # partial points within ±1.1 semitones
SCORE_TOLERANCE_SEMITONES = SCORE_PARTIAL_SEMITONES  # backward-compatible alias
SCORE_PARTIAL_FLOOR = 0.50
SCORE_WINDOW_SECONDS = 8.0
TARGET_MATCH_WINDOW = 0.09  # seconds
TARGET_EDGE_TOLERANCE = 0.05  # seconds around note-block edges


def midi_to_name(midi: float) -> str:
    note = int(round(float(midi)))
    return f"{NOTE_NAMES[note % 12]}{note // 12 - 1}"


def note_source_label(source: object) -> str:
    """Human-readable status-bar label for a note-chart source value."""
    value = str(source or "").strip().lower()
    if value in ("usdb", "usdb_chart", "cached_usdb_chart"):
        return "Notes: USDB Chart"
    if value in ("github", "github_chart", "cached_github_chart"):
        return "Notes: GitHub Chart"
    if value in ("manual_midi", "midi", "manual_mid"):
        return "Notes: Manual MIDI"
    if value in ("manual_chart", "manual_txt", "local_chart"):
        return "Notes: Manual Chart"
    if value in ("ai_some", "ai_some_onnx", "some"):
        return "Notes: AI (SOME)"
    if value in ("ai", "ai_detected", "ai_detection"):
        return "Notes: AI Detected"
    return "Notes: AI Detected"


def note_source_display_name(source: object) -> str:
    """Bare chart-source label used by the results dialog."""
    return note_source_label(source).removeprefix("Notes: ")


def results_score_percentage(
    perfect_frames: int, good_frames: int, missed_frames: int
) -> float:
    """Return the final hit percentage (0.0 .. 100.0)."""
    perfect = max(0, int(perfect_frames))
    good = max(0, int(good_frames))
    missed = max(0, int(missed_frames))
    total = perfect + good + missed
    if total <= 0:
        return 0.0
    return max(0.0, min(100.0, 100.0 * (perfect + good) / total))


def results_rank(score_percentage: float) -> str:
    """Map a final percentage onto an S/A/B/C/D letter rank."""
    score = float(score_percentage)
    if score >= 95.0:
        return "S"
    if score >= 85.0:
        return "A"
    if score >= 75.0:
        return "B"
    if score >= 60.0:
        return "C"
    return "D"


def pitch_class_distance(a: float, b: float) -> float:
    """Octave-tolerant circular distance in semitones (0 .. 6)."""
    return abs(((float(a) - float(b) + 6.0) % 12.0) - 6.0)


def pitch_class_score(target_midi: float, live_midi: float,
                      tolerance: float | None = None) -> float:
    """Score an octave-tolerant (modulo 12) pitch match.

    Full points (1.0) are awarded within ±0.6 semitones, tapering smoothly to
    partial credit down to ±1.1 semitones, and 0 beyond that. ``tolerance`` is
    accepted for compatibility and overrides the partial-credit boundary.
    """
    distance = pitch_class_distance(target_midi, live_midi)
    full = min(SCORE_FULL_SEMITONES, tolerance) if tolerance else SCORE_FULL_SEMITONES
    partial = max(full, tolerance) if tolerance else SCORE_PARTIAL_SEMITONES
    if distance <= full:
        return 1.0
    if distance > partial:
        return 0.0
    span = max(1e-6, partial - full)
    frac = max(0.0, min(1.0, (partial - distance) / span))
    return SCORE_PARTIAL_FLOOR + (1.0 - SCORE_PARTIAL_FLOOR) * frac


class OctaveContinuitySmoother:
    """Suppress sudden one-octave (2x / 0.5x) flips from YIN.

    A candidate that jumps ±12 semitones from the current anchor is folded
    back into the anchor's octave unless the flip persists for more than
    ``MIC_OCTAVE_SUSTAIN_FRAMES`` consecutive analysis frames.
    """

    OCTAVE_SEMITONES = 12.0
    OCTAVE_TOLERANCE = 1.0

    def __init__(self, sustain_frames: int = MIC_OCTAVE_SUSTAIN_FRAMES) -> None:
        self.sustain_frames = int(sustain_frames)
        self.anchor: float | None = None
        self._pending: float | None = None
        self._pending_count = 0

    def reset(self) -> None:
        self.anchor = None
        self._pending = None
        self._pending_count = 0

    def update(self, midi: float) -> float:
        if self.anchor is None:
            self.anchor = float(midi)
            return float(midi)

        delta = float(midi) - self.anchor
        if abs(abs(delta) - self.OCTAVE_SEMITONES) <= self.OCTAVE_TOLERANCE:
            if (
                self._pending is not None
                and abs(float(midi) - self._pending) <= 1.5
            ):
                self._pending_count += 1
            else:
                self._pending = float(midi)
                self._pending_count = 1
            if self._pending_count > self.sustain_frames:
                # Sustained octave shift: accept it as the new pitch register.
                self.anchor = float(midi)
                self._pending = None
                self._pending_count = 0
                return float(midi)
            folded = float(midi) - self.OCTAVE_SEMITONES if delta > 0 else float(midi) + self.OCTAVE_SEMITONES
            return folded

        self._pending = None
        self._pending_count = 0
        self.anchor = float(midi)
        return float(midi)


def yin_pitch_midi(
    samples: np.ndarray,
    sr: int,
    fmin: float = MIC_FMIN,
    fmax: float = MIC_FMAX,
    threshold: float = 0.15,
) -> tuple[float, float] | None:
    """Fast numpy YIN pitch detector.

    Returns ``(midi_note, confidence)`` or ``None`` for silence/noise.
    Confidence is ``1 - cmnd[tau]`` clamped to 0..1.
    """
    x = np.asarray(samples, dtype=np.float32).ravel()
    if x.size < 1024 or sr <= 0:
        return None
    x = x - float(np.mean(x))
    rms = float(np.sqrt(np.mean(x * x)))
    if rms < MIC_RMS_GATE:
        return None

    max_lag = min(int(sr / fmin) + 2, x.size // 2)
    if max_lag < 4:
        return None
    window = x.size - max_lag
    seg = x[:window]

    # Cross-correlation sum_j seg[j] * x[j + tau] via FFT.
    nfft = 1 << int(math.ceil(math.log2(x.size + window)))
    corr = np.fft.irfft(
        np.conj(np.fft.rfft(seg, nfft)) * np.fft.rfft(x, nfft), nfft
    )[: max_lag + 1]

    energy = np.concatenate(([0.0], np.cumsum(x.astype(np.float64) ** 2)))
    e_seg = energy[window]
    taus = np.arange(max_lag + 1)
    e_tau = energy[window + taus] - energy[taus]
    diff = np.maximum(e_seg + e_tau - 2.0 * corr, 0.0)
    diff[0] = 0.0

    cmnd = np.ones_like(diff)
    running = np.cumsum(diff[1:])
    valid_taus = np.arange(1, max_lag + 1, dtype=np.float64)
    cmnd[1:] = diff[1:] * valid_taus / np.maximum(running, 1e-12)

    tau_min = max(2, int(sr / fmax))
    search = cmnd[tau_min : max_lag + 1]
    if search.size == 0:
        return None

    # Reject clear pitches above fmax: otherwise YIN would lock onto a
    # subharmonic inside the vocal range (e.g. 1500 Hz -> 750 Hz). A strong
    # small-lag trough has no counterpart for genuine in-range vocal notes.
    if tau_min > 2:
        small = cmnd[2:tau_min]
        if small.size:
            small_index = int(np.argmin(small)) + 2
            if (
                float(cmnd[small_index]) < threshold
                and float(cmnd[small_index]) <= float(cmnd[small_index - 1])
                and float(cmnd[small_index]) <= float(cmnd[small_index + 1])
            ):
                return None

    below = np.nonzero(search < threshold)[0]
    if below.size:
        index = int(below[0])
        while index + 1 < search.size and search[index + 1] < search[index]:
            index += 1
        tau_index = tau_min + index
    else:
        index = int(np.argmin(search))
        if float(search[index]) > 0.35:
            return None
        tau_index = tau_min + index

    confidence = float(np.clip(1.0 - cmnd[tau_index], 0.0, 1.0))
    tau = float(tau_index)
    if 1 <= tau_index < max_lag:
        s0, s1, s2 = cmnd[tau_index - 1], cmnd[tau_index], cmnd[tau_index + 1]
        denom = s0 - 2.0 * s1 + s2
        if abs(denom) > 1e-12:
            shift = 0.5 * (s0 - s2) / denom
            tau += float(np.clip(shift, -1.0, 1.0))
    if tau <= 0:
        return None
    f0 = sr / tau
    # Allow a tiny parabolic-interpolation tolerance at the exact clamp edges,
    # then clamp firmly to the 65–1100 Hz (C2–C6) vocal range.
    if not (fmin - 0.5 <= f0 <= fmax + 0.5):
        return None
    f0 = min(fmax, max(fmin, f0))
    midi = 69.0 + 12.0 * math.log2(f0 / 440.0)
    if not math.isfinite(midi):
        return None
    return midi, confidence


def _format_time(seconds: float) -> str:
    total = max(0, int(seconds))
    return f"{total // 60}:{total % 60:02d}"


def list_input_devices() -> tuple[list[dict], int | None, str | None]:
    """Enumerate sounddevice input devices for the microphone selector.

    Returns ``(devices, default_index, error)``. Each device dict contains
    ``index``, ``name``, ``label``, ``max_input_channels`` and
    ``default_samplerate``. The default is ``sd.default.device[0]`` when it is
    a valid input device, otherwise the first input device found.
    """
    try:
        import sounddevice as sd

        raw_devices = list(sd.query_devices())
        try:
            host_apis = list(sd.query_hostapis())
        except Exception:
            host_apis = []
    except Exception as exc:
        return [], None, f"Could not query audio input devices: {exc}"

    devices: list[dict] = []
    for index, raw in enumerate(raw_devices):
        try:
            max_channels = int(raw.get("max_input_channels", 0) or 0)
        except (TypeError, ValueError):
            max_channels = 0
        if max_channels <= 0:
            continue
        name = str(raw.get("name") or f"Input device {index}")
        host_name = ""
        try:
            host_index = int(raw.get("hostapi", -1))
            if 0 <= host_index < len(host_apis):
                host_name = str(host_apis[host_index].get("name") or "")
        except (TypeError, ValueError, IndexError):
            host_name = ""
        try:
            native_rate = float(raw.get("default_samplerate") or 0.0)
        except (TypeError, ValueError):
            native_rate = 0.0
        label = f"{name} [{host_name}]" if host_name else name
        devices.append(
            {
                "index": index,
                "name": name,
                "hostapi": host_name,
                "label": label,
                "max_input_channels": max_channels,
                "default_samplerate": native_rate,
            }
        )

    valid_indices = {device["index"] for device in devices}
    default_index: int | None = None
    try:
        default_setting = sd.default.device
        try:
            candidate = int(default_setting[0])
        except (TypeError, IndexError, KeyError):
            candidate = int(default_setting)
        if candidate in valid_indices:
            default_index = candidate
    except Exception:
        default_index = None

    if default_index is None and devices:
        default_index = devices[0]["index"]
    return devices, default_index, None


# ---------------------------------------------------------------------------
# Real-time audio playback (instrumental + guide vocal blend)
# ---------------------------------------------------------------------------


class PlaybackError(RuntimeError):
    pass


class AudioEngine:
    """Mixes cached instrumental/vocals WAVs inside a sounddevice callback.

    The audio callback is lock-free and allocation-free: it only slices the
    preloaded float32 stems and writes into preallocated scratch/gain buffers.
    Shared state is exchanged through plain Python attributes so the UI thread
    never blocks PortAudio.
    """

    BLEND_RAMP_SECONDS = 0.03
    MASTER_GAIN = 0.9

    def __init__(self) -> None:
        self._inst: np.ndarray | None = None
        self._voc: np.ndarray | None = None
        self._sr = 44100
        self._n = 0
        self._pos = 0
        self._playing = False
        self._finished = False
        self._target_gain = 0.0  # 0.0 = instrumental only, 1.0 = guide vocals on
        self._guide_gain = 0.0
        self._seek_request: int | None = None
        self._stream = None
        self._ramp_step = 1.0 / max(1, int(self.BLEND_RAMP_SECONDS * self._sr))

        # Preallocated scratch buffers used by the callback (max block 8192).
        self._scratch = np.zeros((AUDIO_MAX_CALLBACK_FRAMES, 2), dtype=np.float32)
        self._gain_col = np.zeros((AUDIO_MAX_CALLBACK_FRAMES, 1), dtype=np.float32)
        self._ramp_counter = np.arange(
            1, AUDIO_MAX_CALLBACK_FRAMES + 1, dtype=np.float32
        )

    # -- loading ---------------------------------------------------------
    def load(self, instrumental_path: str, vocals_path: str) -> float:
        """Load a song's stems into memory. Returns duration in seconds."""
        self._close_stream()
        try:
            import soundfile as sf

            with sf.SoundFile(instrumental_path) as inst_file, sf.SoundFile(
                vocals_path
            ) as voc_file:
                if inst_file.samplerate != voc_file.samplerate:
                    raise PlaybackError(
                        "Instrumental and vocal stems have different sample rates."
                    )
                sr = int(inst_file.samplerate)
                inst = inst_file.read(dtype="float32", always_2d=True)
                voc = voc_file.read(dtype="float32", always_2d=True)
        except PlaybackError:
            raise
        except Exception as exc:
            raise PlaybackError(f"Could not read audio stems: {exc}") from exc

        length = min(len(inst), len(voc))
        if length <= 0:
            raise PlaybackError("Audio stems are empty.")

        inst = self._to_stereo(inst[:length])
        voc = self._to_stereo(voc[:length])

        self._inst = inst
        self._voc = voc
        self._sr = sr
        self._n = length
        self._pos = 0
        self._playing = False
        self._finished = False
        self._seek_request = None
        self._guide_gain = self._target_gain
        self._ramp_step = 1.0 / max(1, int(self.BLEND_RAMP_SECONDS * sr))
        return length / float(sr)

    @staticmethod
    def _to_stereo(data: np.ndarray) -> np.ndarray:
        data = np.ascontiguousarray(data, dtype=np.float32)
        channels = data.shape[1]
        if channels == 1:
            return np.ascontiguousarray(np.repeat(data, 2, axis=1))
        if channels >= 2:
            return np.ascontiguousarray(data[:, :2])
        return np.zeros((data.shape[0], 2), dtype=np.float32)

    # -- transport -------------------------------------------------------
    @property
    def has_song(self) -> bool:
        return self._inst is not None

    def play(self) -> None:
        if self._inst is None:
            raise PlaybackError("No song is loaded.")
        self._ensure_stream()
        if self._pos >= self._n or self._finished:
            self._pos = 0
        self._finished = False
        self._playing = True

    def pause(self) -> None:
        self._playing = False

    def restart(self) -> None:
        self._seek_request = 0
        self._pos = 0
        self._finished = False
        self._guide_gain = self._target_gain

    def stop(self) -> None:
        """Stop playback and close the output stream, keeping stems loaded."""
        self._playing = False
        self._finished = False
        self._pos = 0
        self._seek_request = None
        self._close_stream()

    def unload(self) -> None:
        """Stop playback and release the loaded stems."""
        self.stop()
        self._inst = None
        self._voc = None
        self._n = 0

    def set_guide_enabled(self, enabled: bool) -> None:
        self._target_gain = 1.0 if enabled else 0.0

    @property
    def guide_enabled(self) -> bool:
        return self._target_gain > 0.5

    @property
    def is_playing(self) -> bool:
        return self._playing

    @property
    def finished(self) -> bool:
        return self._finished

    @property
    def position_seconds(self) -> float:
        return self._pos / float(self._sr)

    @property
    def duration_seconds(self) -> float:
        return self._n / float(self._sr) if self._n else 0.0

    # -- stream handling -------------------------------------------------
    def _ensure_stream(self) -> None:
        if self._stream is not None:
            return
        try:
            import sounddevice as sd
        except Exception as exc:
            raise PlaybackError(f"sounddevice is not available: {exc}") from exc
        try:
            stream = sd.OutputStream(
                samplerate=self._sr,
                channels=2,
                dtype="float32",
                blocksize=AUDIO_BLOCK_SIZE,
                callback=self._callback,
            )
            stream.start()
        except Exception as exc:
            raise PlaybackError(f"No audio output device available: {exc}") from exc
        self._stream = stream

    def _close_stream(self) -> None:
        stream = self._stream
        self._stream = None
        if stream is None:
            return
        try:
            stream.stop()
        except Exception:
            pass
        try:
            stream.close()
        except Exception:
            pass

    def shutdown(self) -> None:
        self._playing = False
        self._close_stream()

    # -- audio callback (runs on the PortAudio thread) -------------------
    def _callback(self, outdata, frames, time_info, status) -> None:  # noqa: ARG002
        # Lock-free, allocation-free: plain attribute reads, numpy slices and
        # in-place ufuncs writing only into outdata / preallocated buffers.
        seek = self._seek_request
        if seek is not None:
            self._seek_request = None
            self._pos = seek
            self._finished = False
            self._guide_gain = self._target_gain

        inst = self._inst
        voc = self._voc
        if not self._playing or inst is None or voc is None:
            outdata.fill(0.0)
            return

        n = self._n
        pos = self._pos
        if pos >= n:
            self._playing = False
            self._finished = True
            outdata.fill(0.0)
            return

        end = pos + frames
        if end > n:
            end = n
        count = end - pos
        outdata.fill(0.0)
        if count <= 0:
            return

        out = outdata[:count]
        np.copyto(out, inst[pos:end])

        target = self._target_gain
        gain = self._guide_gain
        if gain == target:
            if gain == 1.0:
                np.add(out, voc[pos:end], out=out)
            elif gain != 0.0:
                self._gain_col[:count, 0] = gain
                scratch = self._scratch[:count]
                np.copyto(scratch, voc[pos:end])
                np.multiply(scratch, self._gain_col[:count], out=scratch)
                np.add(out, scratch, out=out)
        else:
            direction = 1.0 if target > gain else -1.0
            step = self._ramp_step
            total_steps = abs(target - gain) / step
            ramp_frames = int(total_steps)
            if total_steps > ramp_frames:
                ramp_frames += 1
            if ramp_frames > count:
                ramp_frames = count
            if ramp_frames < 1:
                ramp_frames = 1

            # Fill per-frame gains: gain + direction * step * [1..ramp_frames].
            ramp_view = self._gain_col[:ramp_frames, 0]
            np.multiply(self._ramp_counter[:ramp_frames], step, out=ramp_view)
            ramp_view *= direction
            ramp_view += gain
            if direction > 0.0:
                np.minimum(ramp_view, target, out=ramp_view)
            else:
                np.maximum(ramp_view, target, out=ramp_view)
            if ramp_frames < count:
                self._gain_col[ramp_frames:count, 0] = target
            self._guide_gain = float(self._gain_col[count - 1, 0])

            scratch = self._scratch[:count]
            np.copyto(scratch, voc[pos:end])
            np.multiply(scratch, self._gain_col[:count], out=scratch)
            np.add(out, scratch, out=out)

        np.multiply(out, self.MASTER_GAIN, out=out)
        # Direct ufuncs avoid numpy's Python-level np.clip dispatcher, which
        # allocates per call and could trigger GC inside the audio callback.
        np.maximum(out, -1.0, out=out)
        np.minimum(out, 1.0, out=out)
        self._pos = end
        if end >= n:
            self._playing = False
            self._finished = True


# ---------------------------------------------------------------------------
# Microphone capture + real-time YIN pitch tracking
# ---------------------------------------------------------------------------


class MicrophoneThread(QThread):
    mic_ready = Signal()
    mic_error = Signal(str)
    stream_warning = Signal(str)
    pitch = Signal(float, float)  # midi, confidence
    unvoiced = Signal()
    level = Signal(float)  # normalized 0..1 RMS level for the meter

    UNVOICED_AFTER = 4  # analysis frames (~0.15 s) before reporting silence
    MAX_PENDING_WARNINGS = 4

    def __init__(self, device_index: int | None = None,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.device_index = device_index
        self.device_name = ""
        self.samplerate = 0
        self.channels = 0
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:  # noqa: C901 - device selection + capture loop
        try:
            import sounddevice as sd
        except Exception as exc:
            message = f"sounddevice is not available: {exc}"
            print(f"[mic] {message}", file=sys.stderr, flush=True)
            self.mic_error.emit(message)
            return

        try:
            devices = list(sd.query_devices())
        except Exception as exc:
            message = f"Could not query audio input devices: {exc}"
            print(f"[mic] {message}", file=sys.stderr, flush=True)
            self.mic_error.emit(message)
            return

        # Resolve the requested device index, falling back to the system
        # default input device and then to the first input-capable device.
        selected: int | None = None
        device: dict | None = None
        if (
            isinstance(self.device_index, int)
            and 0 <= self.device_index < len(devices)
            and int(devices[self.device_index].get("max_input_channels", 0) or 0) > 0
        ):
            selected = self.device_index
            device = devices[selected]
        if device is None:
            try:
                default_input = int(sd.default.device[0])
                if (
                    0 <= default_input < len(devices)
                    and int(devices[default_input].get("max_input_channels", 0) or 0) > 0
                ):
                    selected = default_input
                    device = devices[selected]
            except Exception:
                device = None
        if device is None:
            for index, candidate in enumerate(devices):
                if int(candidate.get("max_input_channels", 0) or 0) > 0:
                    selected = index
                    device = candidate
                    break
        if device is None or selected is None:
            message = "Microphone unavailable: no audio input devices found"
            print(f"[mic] {message}", file=sys.stderr, flush=True)
            self.mic_error.emit(message)
            return

        name = str(device.get("name") or f"Input device {selected}")
        try:
            sr = int(round(float(device.get("default_samplerate") or 0.0)))
        except (TypeError, ValueError):
            sr = 0
        if sr <= 0:
            message = f"Microphone unavailable ({name}): device reports no default sample rate"
            print(f"[mic] {message}", file=sys.stderr, flush=True)
            self.mic_error.emit(message)
            return

        max_channels = int(device.get("max_input_channels", 1) or 1)
        # Capture stereo when the device supports it and always use channel 0.
        channels = 2 if max_channels >= 2 else 1

        blocks: "deque[np.ndarray]" = deque(maxlen=16)
        block_lock = threading.Lock()
        pending_warnings: "deque[str]" = deque(maxlen=self.MAX_PENDING_WARNINGS)
        warning_lock = threading.Lock()

        def audio_callback(indata, frames, time_info, status) -> None:  # noqa: ARG001
            if status:
                message = f"Microphone stream warning: {status}"
                print(
                    f"[mic] {message} (device={name!r}, sr={sr}, channels={channels})",
                    file=sys.stderr,
                    flush=True,
                )
                with warning_lock:
                    pending_warnings.append(message)
            block = indata[:, 0].astype(np.float32, copy=True)
            with block_lock:
                blocks.append(block)

        # Always open at the selected device's native default samplerate;
        # PortAudio resamples nothing and devices with 96 kHz/192 kHz defaults
        # work without rejected hardcoded rates. A 2048-frame block with high
        # latency leaves enough headroom to keep capture free of overflows.
        try:
            stream = sd.InputStream(
                device=selected,
                samplerate=sr,
                channels=channels,
                dtype="float32",
                blocksize=MIC_BLOCK_SIZE,
                latency="high",
                callback=audio_callback,
            )
            stream.start()
        except Exception as exc:
            message = (
                f"Microphone unavailable ({name} @ {sr} Hz, {channels} ch): {exc}"
            )
            print(f"[mic] {message}", file=sys.stderr, flush=True)
            self.mic_error.emit(message)
            return

        self.device_name = name
        self.samplerate = sr
        self.channels = channels
        self.mic_ready.emit()
        analysis_hop = max(MIC_ANALYSIS_HOP, int(round(sr * 0.04)))
        window_size = max(
            MIC_SAMPLE_WINDOW,
            int(round(sr * 0.093)),
            2 * (int(sr / MIC_FMIN) + 4),
            analysis_hop,
        )
        buffer = np.zeros(window_size, dtype=np.float32)
        recent: deque[float] = deque(maxlen=3)
        octave_smoother = OctaveContinuitySmoother()
        hop_accumulated = 0
        silent_frames = 0
        announced_unvoiced = False

        try:
            while not self._stop_event.is_set():
                item = None
                with block_lock:
                    if blocks:
                        item = blocks.popleft()

                warnings: list[str] = []
                with warning_lock:
                    while pending_warnings:
                        warnings.append(pending_warnings.popleft())
                for warning in warnings:
                    self.stream_warning.emit(warning)

                if item is None:
                    time.sleep(0.005)
                    continue

                n = item.size
                if n == 0:
                    continue
                if n >= buffer.size:
                    buffer[:] = item[-buffer.size :]
                else:
                    buffer[:-n] = buffer[n:]
                    buffer[-n:] = item

                # Update the RMS volume meter for every captured block before
                # the (comparatively expensive) YIN analysis runs.
                block_rms = float(np.sqrt(np.mean(item * item)))
                self.level.emit(min(1.0, block_rms * MIC_METER_SCALE))

                hop_accumulated += n
                if hop_accumulated < analysis_hop:
                    continue
                hop_accumulated = 0

                result = yin_pitch_midi(buffer, sr)
                raw_midi: float | None = None
                confidence = 0.0
                if result is not None and result[1] >= MIC_MIN_CONFIDENCE:
                    midi, confidence = result
                    # YIN itself is clamped to 65–1100 Hz (C2–C6); keep the
                    # MIDI guard aligned with that range.
                    if 36.0 <= midi <= 85.0:
                        raw_midi = midi

                if raw_midi is not None:
                    # Fold unsupported sudden octave flips until sustained.
                    locked_midi = octave_smoother.update(raw_midi)
                    recent.append(locked_midi)
                    silent_frames = 0
                    announced_unvoiced = False
                    smoothed = float(np.median(recent))
                    self.pitch.emit(smoothed, float(confidence))
                else:
                    silent_frames += 1
                    if silent_frames >= self.UNVOICED_AFTER:
                        recent.clear()
                        octave_smoother.reset()
                        if not announced_unvoiced:
                            announced_unvoiced = True
                            self.unvoiced.emit()
        except Exception as exc:  # keep the UI informed if capture dies mid-run
            message = f"Microphone stopped ({name}): {exc}"
            print(f"[mic] {message}", file=sys.stderr, flush=True)
            self.mic_error.emit(message)
        finally:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Background pipeline worker
# ---------------------------------------------------------------------------


class PipelineThread(QThread):
    progress = Signal(str, str)  # video_id, message
    done = Signal(str, bool, object)  # video_id, ok, result dict | error text

    def __init__(self, url: str, video_id: str,
                 cancel_event: threading.Event, parent: QWidget | None = None,
                 mode: str = "process") -> None:
        super().__init__(parent)
        self.url = url
        self.video_id = video_id
        self.cancel_event = cancel_event
        self.mode = mode

    def run(self) -> None:
        try:
            progress_cb = lambda message: self.progress.emit(self.video_id, message)
            if self.mode == "refetch_chart":
                result = pipeline.refetch_chart(
                    self.video_id,
                    progress_cb=progress_cb,
                    cancel_event=self.cancel_event,
                )
            else:
                result = pipeline.process_song(
                    self.url,
                    progress_cb=progress_cb,
                    cancel_event=self.cancel_event,
                )
        except pipeline.CancelledError:
            self.done.emit(self.video_id, False, "Cancelled")
        except Exception as exc:  # surface any stage failure in the queue
            self.done.emit(self.video_id, False, str(exc))
        else:
            self.done.emit(self.video_id, True, result)


# ---------------------------------------------------------------------------
# Custom QPainter scrolling pitch canvas
# ---------------------------------------------------------------------------


class PitchCanvas(QWidget):
    WINDOW_BEFORE = 2.0  # seconds visible before the playhead
    WINDOW_AFTER = 6.0  # seconds visible after the playhead
    LEFT_MARGIN = 50
    RIGHT_MARGIN = 14
    TOP_MARGIN = 14
    BOTTOM_MARGIN = 30

    CATEGORY_COLORS = {
        "miss": QColor("#3d475b"),
        "future": QColor("#5a8df0"),
        "low": QColor("#e7a64a"),
        "mid": QColor("#c7d95a"),
        "high": QColor("#3ddc97"),
    }
    DRAW_ORDER = ("miss", "future", "low", "mid", "high")

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(520, 260)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._points: list[tuple[float, float, float]] = []
        self._times: list[float] = []
        self._notes: list[dict] = []
        self._note_starts: list[float] = []
        self._note_max_duration = 0.0
        self._has_song = False
        self._duration = 0.0
        self._playhead = 0.0
        self._playing = False
        self._y_min = 48.0
        self._y_max = 76.0
        self._live_history: deque[tuple[float, float, float]] = deque()
        self._live_preview: tuple[float, float] | None = None
        self._offset_seconds = 0.0
        self._octave_fold_enabled = True

    # -- data setters ----------------------------------------------------
    @staticmethod
    def _clean_notes(notes: list | None) -> list[dict]:
        clean: list[dict] = []
        for item in notes or []:
            try:
                if isinstance(item, dict):
                    start = float(item["start_time"])
                    end = float(item["end_time"])
                    midi = float(item["midi_note"])
                    conf = float(item.get("confidence", 1.0))
                else:
                    start = float(item[0])
                    end = float(item[1])
                    midi = float(item[2])
                    conf = float(item[3]) if len(item) > 3 else 1.0
            except (TypeError, ValueError, IndexError, KeyError):
                continue
            if not (math.isfinite(start) and math.isfinite(end) and math.isfinite(midi)):
                continue
            if end <= start:
                end = start + 0.02
            cleaned_note = {
                "start_time": start,
                "end_time": end,
                "midi_note": midi,
                "confidence": conf,
            }
            if isinstance(item, dict):
                if "lyric" in item:
                    cleaned_note["lyric"] = str(item.get("lyric") or "")
                if "is_golden" in item:
                    cleaned_note["is_golden"] = bool(item.get("is_golden"))
                if "line_index" in item:
                    try:
                        cleaned_note["line_index"] = int(item["line_index"])
                    except (TypeError, ValueError):
                        pass
                if item.get("source"):
                    cleaned_note["source"] = str(item.get("source"))
            clean.append(cleaned_note)
        clean.sort(key=lambda note: note["start_time"])
        return clean

    def _apply_notes(self, notes: list | None) -> None:
        self._notes = self._clean_notes(notes)
        self._note_starts = [note["start_time"] for note in self._notes]
        self._note_max_duration = max(
            (note["end_time"] - note["start_time"] for note in self._notes),
            default=0.0,
        )

    def set_song(self, points: list, duration: float, notes: list | None = None) -> None:
        clean: list[tuple[float, float, float]] = []
        for item in points or []:
            try:
                t, midi = float(item[0]), float(item[1])
                conf = float(item[2]) if len(item) > 2 else 1.0
            except (TypeError, ValueError, IndexError):
                continue
            if math.isfinite(t) and math.isfinite(midi):
                clean.append((t, midi, conf))
        clean.sort(key=lambda p: p[0])
        self._points = clean
        self._times = [p[0] for p in clean]
        self._apply_notes(notes)
        self._duration = float(duration or 0.0)
        self._has_song = True
        self._playhead = 0.0
        self._compute_pitch_range()
        self.update()

    def set_note_blocks(self, notes: list | None) -> None:
        self._apply_notes(notes)
        self._compute_pitch_range()
        self.update()

    def clear_song(self) -> None:
        self._points = []
        self._times = []
        self._apply_notes(None)
        self._has_song = False
        self._duration = 0.0
        self._playhead = 0.0
        self._compute_pitch_range()
        self.update()

    def set_playhead(self, seconds: float) -> None:
        self._playhead = max(0.0, float(seconds))

    def set_playing(self, playing: bool) -> None:
        self._playing = bool(playing)

    def set_live_history(self, history: deque) -> None:
        self._live_history = history

    def set_live_preview(self, preview: tuple[float, float] | None) -> None:
        self._live_preview = preview

    def set_offset_seconds(self, offset_seconds: float) -> None:
        """Shift live pitch earlier for positive values (latency compensation)."""
        self._offset_seconds = float(offset_seconds)

    def set_octave_fold_enabled(self, enabled: bool) -> None:
        """Enable/disable visual octave folding of live microphone pitch."""
        enabled = bool(enabled)
        if self._octave_fold_enabled != enabled:
            self._octave_fold_enabled = enabled
            self.update()

    def set_octave_fold(self, enabled: bool) -> None:
        self.set_octave_fold_enabled(enabled)

    @property
    def octave_fold_enabled(self) -> bool:
        return self._octave_fold_enabled

    def reference_target_midi(self, current_time: float | None = None) -> float | None:
        """Return the target MIDI pitch used as the octave-fold reference.

        Uses the active note at ``current_time``; when between notes, uses the
        median pitch of target notes in ``[time - 1s, time + 3s]``.
        """
        if current_time is None:
            current_time = self._playhead
        try:
            current_time = float(current_time)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(current_time):
            return None

        if self._notes:
            active: dict | None = None
            for note in self._notes:
                if note["start_time"] <= current_time <= note["end_time"]:
                    if (
                        active is None
                        or note["start_time"] >= active["start_time"]
                    ):
                        active = note
            if active is not None:
                return float(active["midi_note"])

            window = [
                float(note["midi_note"])
                for note in self._notes
                if current_time - 1.0
                <= float(note["start_time"])
                <= current_time + 3.0
            ]
            if not window:
                window = [
                    float(note["midi_note"])
                    for note in self._notes
                    if note["end_time"] >= current_time - 1.0
                    and note["start_time"] <= current_time + 3.0
                ]
            if window:
                window.sort()
                middle = len(window) // 2
                if len(window) % 2:
                    return window[middle]
                return (window[middle - 1] + window[middle]) / 2.0
            return None

        # Legacy/point-only targets: use a nearby frame or the visible window.
        if self._points and self._times:
            index = bisect.bisect_left(self._times, current_time)
            best: tuple[float, float] | None = None
            for candidate_index in (index - 1, index):
                if 0 <= candidate_index < len(self._points):
                    point_t, point_midi, _ = self._points[candidate_index]
                    delta = abs(point_t - current_time)
                    if delta <= 0.15 and (best is None or delta < best[0]):
                        best = (delta, point_midi)
            if best is not None:
                return float(best[1])
            window = [
                float(point_midi)
                for point_t, point_midi, _ in self._points
                if current_time - 1.0 <= point_t <= current_time + 3.0
            ]
            if window:
                window.sort()
                middle = len(window) // 2
                if len(window) % 2:
                    return window[middle]
                return (window[middle - 1] + window[middle]) / 2.0
        return None

    def fold_live_midi(
        self, raw_midi: float, current_time: float | None = None
    ) -> float:
        """Octave-fold *raw_midi* onto the current target range for display.

        The shift is a whole number of octaves, so the singer's exact
        microtonal offset from the target pitch is preserved.
        """
        try:
            raw = float(raw_midi)
        except (TypeError, ValueError):
            return raw_midi
        if not math.isfinite(raw):
            return raw
        if not self._octave_fold_enabled:
            return raw
        target = self.reference_target_midi(current_time)
        if target is None:
            return raw
        shift = round((target - raw) / 12.0) * 12.0
        return raw + shift

    def _compute_pitch_range(self) -> None:
        pitches = [p[1] for p in self._points]
        pitches.extend(note["midi_note"] for note in self._notes)
        if pitches:
            low = min(pitches) - 4.0
            high = max(pitches) + 4.0
            low = max(24.0, low)
            high = min(100.0, high)
            if high - low < 18.0:
                center = (low + high) / 2.0
                low, high = center - 9.0, center + 9.0
            self._y_min, self._y_max = low, high
        else:
            self._y_min, self._y_max = 48.0, 78.0

    # -- painting --------------------------------------------------------
    def paintEvent(self, event) -> None:  # noqa: N802, C901
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        full = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        gradient = QLinearGradient(0, 0, 0, full.height())
        gradient.setColorAt(0.0, QColor("#131a27"))
        gradient.setColorAt(1.0, QColor("#0b0f18"))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(gradient)
        painter.drawRoundedRect(full, 12, 12)

        if not self._has_song:
            painter.setPen(QColor("#7d8aa3"))
            font = QFont(self.font())
            font.setPixelSize(15)
            painter.setFont(font)
            painter.drawText(
                full.adjusted(20, 20, -20, -20),
                Qt.AlignmentFlag.AlignCenter,
                "Paste YouTube URLs on the left and press “Add to Queue”.\n"
                "Pick a Ready song to sing along with live pitch feedback.",
            )
            painter.end()
            return

        plot = QRectF(
            self.LEFT_MARGIN,
            self.TOP_MARGIN,
            max(1.0, full.width() - self.LEFT_MARGIN - self.RIGHT_MARGIN),
            max(1.0, full.height() - self.TOP_MARGIN - self.BOTTOM_MARGIN),
        )
        playhead = self._playhead
        t_left = playhead - self.WINDOW_BEFORE
        t_right = playhead + self.WINDOW_AFTER
        span = t_right - t_left
        px_per_second = plot.width() / span
        semitone_px = plot.height() / max(1.0, self._y_max - self._y_min)

        def x_of(t: float) -> float:
            return plot.left() + (t - t_left) / span * plot.width()

        def y_of(midi: float) -> float:
            return plot.top() + (self._y_max - midi) / (self._y_max - self._y_min) * plot.height()

        small_font = QFont(self.font())
        small_font.setPixelSize(10)
        painter.setFont(small_font)

        # Horizontal semitone grid + C labels.
        low_note = int(math.floor(self._y_min))
        high_note = int(math.ceil(self._y_max))
        for note in range(low_note, high_note + 1):
            y = y_of(note)
            if y < plot.top() - 1 or y > plot.bottom() + 1:
                continue
            is_c = note % 12 == 0
            painter.setPen(QPen(QColor("#2b3a52") if is_c else QColor("#1a2231"), 1))
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            if is_c:
                painter.setPen(QColor("#8b98b0"))
                painter.drawText(
                    QRectF(2, y - 8, plot.left() - 10, 16),
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                    midi_to_name(note),
                )

        # Vertical time grid + time labels.
        first_second = max(0, int(math.floor(t_left)))
        last_second = int(math.ceil(t_right))
        for second in range(first_second, last_second + 1):
            x = x_of(float(second))
            if x < plot.left() - 1 or x > plot.right() + 1:
                continue
            painter.setPen(QPen(QColor("#1c2638"), 1))
            painter.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))
            painter.setPen(QColor("#75839c"))
            label_time = str(second // 60) + ":" + f"{second % 60:02d}"
            painter.drawText(
                QRectF(x - 20, plot.bottom() + 4, 40, 18),
                Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
                label_time,
            )

        # Live history snapshot in song time, shifted by the latency offset.
        offset_seconds = self._offset_seconds
        live_list = [
            (entry[0] - offset_seconds, entry[1], entry[2]) for entry in self._live_history
        ]
        display_live_list = [
            (sample_t, self.fold_live_midi(sample_midi, sample_t), conf)
            for sample_t, sample_midi, conf in live_list
        ]
        live_times = [entry[0] for entry in live_list]

        def live_midi_near(t: float) -> float | None:
            if not live_times:
                return None
            index = bisect.bisect_left(live_times, t)
            best: tuple[float, float] | None = None
            for candidate_index in (index - 1, index):
                if 0 <= candidate_index < len(live_list):
                    sample_t, sample_midi, _ = live_list[candidate_index]
                    delta = abs(sample_t - t)
                    if delta <= 0.075 and (best is None or delta < best[0]):
                        best = (delta, sample_midi)
            return best[1] if best is not None else None

        painter.save()
        painter.setClipRect(plot)

        # Target pitch: SingStar-style horizontal note bars when note blocks
        # are available, otherwise fall back to the frame-based contour.
        track_width = float(np.clip(semitone_px * 0.62, 5.0, 11.0))
        if self._notes:
            bar_height = float(np.clip(semitone_px * 0.72, 6.0, 16.0))
            first_note = max(
                0,
                bisect.bisect_left(
                    self._note_starts, t_left - self._note_max_duration - 0.3
                ),
            )
            last_note = bisect.bisect_right(self._note_starts, t_right + 0.3)
            for index in range(first_note, min(last_note, len(self._notes))):
                note = self._notes[index]
                note_start = note["start_time"]
                note_end = note["end_time"]
                if note_end < t_left - 0.3 or note_start > t_right + 0.3:
                    continue
                note_midi = note["midi_note"]
                min_distance: float | None = None
                if live_times:
                    lo = bisect.bisect_left(live_times, note_start - 0.05)
                    hi = bisect.bisect_right(live_times, note_end + 0.05)
                    for _sample_t, sample_midi, _ in live_list[lo:hi]:
                        distance = pitch_class_distance(note_midi, sample_midi)
                        if min_distance is None or distance < min_distance:
                            min_distance = distance
                if min_distance is not None:
                    if min_distance <= SCORE_FULL_SEMITONES:
                        category = "high"
                    elif min_distance <= SCORE_PARTIAL_SEMITONES:
                        category = "mid"
                    elif min_distance <= SCORE_PARTIAL_SEMITONES + 0.9:
                        category = "low"
                    else:
                        category = "miss"
                elif note_end < playhead - 0.02:
                    category = "miss"
                else:
                    category = "future"
                x0 = x_of(note_start)
                x1 = x_of(note_end)
                width = max(3.0, x1 - x0)
                center_y = y_of(note_midi)
                rect = QRectF(
                    x0,
                    center_y - bar_height / 2.0,
                    width,
                    bar_height,
                )
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(self.CATEGORY_COLORS[category])
                painter.drawRoundedRect(rect, bar_height / 2.0, bar_height / 2.0)
        elif self._points:
            first_index = max(0, bisect.bisect_left(self._times, t_left - 0.15))
            last_index = min(
                len(self._points), bisect.bisect_right(self._times, t_right + 0.15)
            )
            paths: dict[str, QPainterPath] = {key: QPainterPath() for key in self.DRAW_ORDER}
            previous_t: float | None = None
            previous_category: str | None = None
            for index in range(first_index, last_index):
                point_t, point_midi, _ = self._points[index]
                x = x_of(point_t)
                y = y_of(point_midi)
                live_midi = live_midi_near(point_t)
                if live_midi is not None:
                    distance = pitch_class_distance(point_midi, live_midi)
                    if distance <= SCORE_FULL_SEMITONES:
                        category = "high"
                    elif distance <= SCORE_PARTIAL_SEMITONES:
                        category = "mid"
                    elif distance <= SCORE_PARTIAL_SEMITONES + 0.9:
                        category = "low"
                    else:
                        category = "miss" if point_t < playhead - 0.02 else "future"
                elif point_t >= playhead - 0.02:
                    category = "future"
                else:
                    category = "miss"

                path = paths[category]
                if (
                    previous_t is not None
                    and previous_category == category
                    and point_t - previous_t <= 0.09
                ):
                    path.lineTo(x, y)
                else:
                    path.moveTo(x, y)
                    path.lineTo(x + 0.01, y)
                previous_t = point_t
                previous_category = category

            for category in self.DRAW_ORDER:
                path = paths[category]
                if path.isEmpty():
                    continue
                pen = QPen(self.CATEGORY_COLORS[category], track_width)
                pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                painter.setPen(pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawPath(path)

        # Live microphone trail (last ~2 seconds), octave-folded onto the
        # current target range for visual comparison.
        if display_live_list:
            latest_time = display_live_list[-1][0]
            trail: list[tuple[float, float]] = []
            for sample_t, sample_midi, _ in reversed(display_live_list):
                if latest_time - sample_t > 2.0:
                    break
                if sample_t < t_left - 0.3 or sample_t > t_right + 0.3:
                    continue
                trail.append((sample_t, sample_midi))
            trail.reverse()
            if len(trail) >= 2:
                segments: list[list[tuple[float, float]]] = [[trail[0]]]
                for sample in trail[1:]:
                    if sample[0] - segments[-1][-1][0] > 0.16:
                        segments.append([sample])
                    else:
                        segments[-1].append(sample)
                for seg in segments:
                    if len(seg) < 2:
                        continue
                    polyline = QPainterPath()
                    polyline.moveTo(x_of(seg[0][0]), y_of(seg[0][1]))
                    for sample_t, sample_midi in seg[1:]:
                        polyline.lineTo(x_of(sample_t), y_of(sample_midi))
                    glow = QPen(QColor(255, 200, 87, 60), 10.0)
                    glow.setCapStyle(Qt.PenCapStyle.RoundCap)
                    glow.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                    painter.setPen(glow)
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawPath(polyline)
                    core = QPen(QColor("#ffc857"), 3.5)
                    core.setCapStyle(Qt.PenCapStyle.RoundCap)
                    core.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                    painter.setPen(core)
                    painter.drawPath(polyline)

        # Current live microphone marker (octave-folded whenever enabled).
        if self._live_preview is not None:
            if self._playing and live_list:
                marker_t = live_list[-1][0]
                marker_raw_midi = live_list[-1][1]
            else:
                marker_t = playhead
                marker_raw_midi = self._live_preview[0]
            marker_midi = self.fold_live_midi(marker_raw_midi, marker_t)
            marker_x = x_of(marker_t)
            marker_y = float(np.clip(y_of(marker_midi), plot.top() + 2, plot.bottom() - 2))
            if plot.left() - 10 <= marker_x <= plot.right() + 10:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(255, 200, 87, 70))
                painter.drawEllipse(QPointF(marker_x, marker_y), 10.0, 10.0)
                painter.setBrush(QColor("#ffc857"))
                painter.setPen(QPen(QColor("#fff6dc"), 2.0))
                painter.drawEllipse(QPointF(marker_x, marker_y), 5.0, 5.0)

        painter.restore()

        # Playhead line.
        playhead_x = x_of(playhead)
        if plot.left() <= playhead_x <= plot.right():
            painter.setPen(QPen(QColor(255, 255, 255, 165), 1.6))
            painter.drawLine(
                QPointF(playhead_x, plot.top()), QPointF(playhead_x, plot.bottom())
            )
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(255, 255, 255, 210))
            painter.drawEllipse(QPointF(playhead_x, plot.top()), 3.5, 3.5)

        # Overlay when no pitched vocal was detected.
        if not self._points and not self._notes:
            painter.setPen(QColor("#93a0b8"))
            font = QFont(self.font())
            font.setPixelSize(14)
            painter.setFont(font)
            painter.drawText(
                plot.adjusted(10, 10, -10, -10),
                Qt.AlignmentFlag.AlignCenter,
                "No pitched vocal was detected in this song.\n"
                "Instrumental playback and your live pitch still work.",
            )

        # Border.
        painter.setPen(QPen(QColor("#263248"), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(full, 12, 12)
        painter.end()


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------


STATUS_COLORS = {
    "Queued": QColor("#9fb0cb"),
    "Processing": QColor("#f5b942"),
    "Ready": QColor("#3ddc97"),
    "Error": QColor("#ff6b7a"),
}

STYLESHEET = """
QMainWindow { background-color: #0b0f17; }
QWidget { color: #e6ebf5; font-size: 13px; }
QLabel { background: transparent; }
QWidget#leftPanel { background-color: #101623; border: 1px solid #1e293b; border-radius: 14px; }
QFrame#card { background-color: #111827; border: 1px solid #202b3d; border-radius: 12px; }
QLabel#appTitle { font-size: 20px; font-weight: 700; }
QLabel#mutedLabel { color: #8491a8; font-size: 12px; }
QLabel#sectionLabel { color: #93a5c1; font-size: 11px; font-weight: 700; letter-spacing: 1px; }
QLabel#songTitle { font-size: 16px; font-weight: 700; }
QLabel#timeLabel { color: #9fb0cb; font-weight: 600; }
QLabel#accuracyValue { font-size: 30px; font-weight: 800; color: #8491a8; }
QLabel#noteTarget { font-size: 14px; font-weight: 600; color: #9fb0cb; }
QLabel#noteSung { font-size: 16px; font-weight: 700; color: #ffc857; }
QLabel#feedbackLabel { font-size: 13px; font-weight: 600; color: #d6dfef; }
QLabel#micStatusLabel { color: #9fb0cb; font-size: 12px; }
QPlainTextEdit, QListWidget {
    background-color: #0c121e;
    border: 1px solid #243047;
    border-radius: 8px;
    padding: 5px;
    selection-background-color: #27467a;
    selection-color: #ffffff;
}
QPlainTextEdit:focus, QListWidget:focus { border-color: #3b82f6; }
QListWidget::item { padding: 6px 4px; border-radius: 6px; }
QListWidget::item:selected { background-color: #1d2f4f; }
QPushButton {
    background-color: #1b2537;
    border: 1px solid #2c3a52;
    border-radius: 8px;
    padding: 8px 14px;
    color: #e6ebf5;
    font-weight: 600;
}
QPushButton:hover { background-color: #24314a; }
QPushButton:pressed { background-color: #162033; }
QPushButton:disabled { color: #5f6b80; background-color: #141b29; border-color: #1d2636; }
QPushButton#primaryButton { background-color: #3b82f6; border-color: #3b82f6; color: #ffffff; }
QPushButton#primaryButton:hover { background-color: #4b8ff8; }
QPushButton#primaryButton:disabled { background-color: #1c2b45; border-color: #1c2b45; color: #6d7d96; }
QPushButton#accentButton:checked { background-color: #f59e0b; border-color: #f59e0b; color: #101623; }
QPushButton#accentButton:checked:hover { background-color: #fbbf24; }
QPushButton#octaveFoldButton:checked {
    background-color: #3b82f6; border-color: #3b82f6; color: #ffffff;
}
QPushButton#octaveFoldButton:checked:hover { background-color: #4b8ff8; }
QPushButton#micButton:checked { background-color: #0f8a66; border-color: #10b981; color: #ffffff; }
QSlider::groove:horizontal { height: 4px; background: #243047; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #3b82f6; border-radius: 2px; }
QSlider::handle:horizontal {
    width: 14px; height: 14px; margin: -6px 0;
    border-radius: 7px; background: #e6ebf5;
}
QSlider::handle:horizontal:hover { background: #ffffff; }
QComboBox {
    background-color: #0c121e;
    border: 1px solid #243047;
    border-radius: 8px;
    padding: 6px 8px;
}
QComboBox:hover { border-color: #3b5480; }
QComboBox:disabled { color: #5f6b80; }
QComboBox::drop-down { border: none; width: 18px; }
QComboBox QAbstractItemView {
    background-color: #101a2c;
    border: 1px solid #2c3a52;
    selection-background-color: #1d2f4f;
    color: #e6ebf5;
}
QProgressBar#micLevelMeter {
    background-color: #0c121e;
    border: 1px solid #263248;
    border-radius: 6px;
}
QProgressBar#micLevelMeter::chunk {
    background-color: #3ddc97;
    border-radius: 5px;
}
QStatusBar {
    background-color: #0c121e;
    color: #9fb0cb;
    border-top: 1px solid #1e293b;
}
QStatusBar::item { border: none; }
QLabel#computeDeviceLabel, QLabel#noteSourceLabel {
    color: #9fb0cb;
    font-size: 11px;
    font-weight: 600;
    padding: 2px 8px;
}
QWidget#lyricDisplay {
    background-color: #0f1624;
    border: 1px solid #202b3d;
    border-radius: 10px;
}
QLabel#activeLyricLabel {
    color: #e6ebf5;
    font-size: 20px;
    font-weight: 700;
}
QLabel#upcomingLyricLabel {
    color: #8491a8;
    font-size: 14px;
    font-weight: 600;
}
QDialog { background-color: #0f1624; }
QLineEdit {
    background-color: #0c121e;
    border: 1px solid #243047;
    border-radius: 8px;
    padding: 6px 8px;
    color: #e6ebf5;
}
QLineEdit:focus { border-color: #3b82f6; }
"""


class UsdbLoginDialog(QDialog):
    """Compact dialog storing optional USDB credentials in ``config.json``."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("USDB Login")
        self.setModal(True)
        self.setMinimumWidth(320)

        config = pipeline.load_config()
        layout = QFormLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)

        self.username_edit = QLineEdit(str(config.get("usdb_username") or ""))
        self.username_edit.setPlaceholderText("USDB username")
        self.username_edit.setAccessibleName("USDB username")
        self.password_edit = QLineEdit(str(config.get("usdb_password") or ""))
        self.password_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.password_edit.setPlaceholderText("USDB password")
        self.password_edit.setAccessibleName("USDB password")
        layout.addRow("Username", self.username_edit)
        layout.addRow("Password", self.password_edit)

        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addRow(self.buttons)

    def credentials(self) -> tuple[str, str]:
        return self.username_edit.text().strip(), self.password_edit.text()

    def accept(self) -> None:
        username, password = self.credentials()
        try:
            config = pipeline.load_config()
            config["usdb_username"] = username
            config["usdb_password"] = password
            pipeline.save_config(config)
        except Exception:
            # Never block the dialog on a config write failure.
            pass
        super().accept()


class LyricDisplay(QWidget):
    """Two-line synced lyric display with current-syllable highlighting."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("lyricDisplay")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 6, 12, 6)
        layout.setSpacing(2)
        self.active_label = QLabel("")
        self.active_label.setObjectName("activeLyricLabel")
        self.active_label.setWordWrap(True)
        self.active_label.setTextFormat(Qt.TextFormat.RichText)
        self.upcoming_label = QLabel("")
        self.upcoming_label.setObjectName("upcomingLyricLabel")
        self.upcoming_label.setWordWrap(True)
        self.upcoming_label.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.active_label)
        layout.addWidget(self.upcoming_label)
        self._lines: list[list[dict]] = []
        self._last_state: tuple[int, int, int] | None = None
        self.setVisible(False)

    @staticmethod
    def _line_text(notes: list[dict]) -> str:
        pieces: list[str] = []
        for note in notes:
            lyric = str(note.get("lyric", "") or "")
            if lyric:
                pieces.append(lyric)
        text = "".join(pieces)
        # UltraStar syllables often rely on embedded spaces; collapse only
        # accidental runs of spaces while preserving word separation.
        return " ".join(text.split())

    @staticmethod
    def _group_notes(notes: list[dict]) -> list[list[dict]]:
        lyric_notes = [
            note
            for note in notes
            if str(note.get("lyric", "") or "").strip()
        ]
        if not lyric_notes:
            return []
        grouped: list[list[dict]] = []
        has_line_indices = all("line_index" in note for note in lyric_notes)
        if has_line_indices:
            current_index: int | None = None
            for note in lyric_notes:
                line_index = int(note.get("line_index", 0))
                if current_index is None or line_index != current_index:
                    grouped.append([])
                    current_index = line_index
                grouped[-1].append(note)
        else:
            for note in lyric_notes:
                if grouped:
                    previous = grouped[-1][-1]
                    gap = float(note["start_time"]) - float(previous["end_time"])
                    if gap <= 1.2:
                        grouped[-1].append(note)
                        continue
                grouped.append([note])
        return [line for line in grouped if line]

    def set_notes(self, notes: list | None) -> None:
        self._lines = self._group_notes(list(notes or []))
        self._last_state = None
        if not self._lines:
            self.active_label.clear()
            self.upcoming_label.clear()
            self.setVisible(False)
            return
        self.setVisible(True)
        self.update_time(0.0, force=True)

    def _line_span(self, line: list[dict]) -> tuple[float, float]:
        start = min(float(note["start_time"]) for note in line)
        end = max(float(note["end_time"]) for note in line)
        return start, end

    def update_time(self, seconds: float, force: bool = False) -> None:
        if not self._lines:
            return
        playhead = max(0.0, float(seconds))
        active_index = -1
        active_note_index = -1
        for index, line in enumerate(self._lines):
            line_start, _line_end = self._line_span(line)
            if line_start <= playhead + 1e-6:
                active_index = index
            else:
                break
        if active_index < 0:
            active_index = -1
            upcoming_index = 0
            active_note_index = -1
        else:
            active_line = self._lines[active_index]
            active_start, active_end = self._line_span(active_line)
            # During a long instrumental gap after a line has finished, clear
            # the active line and show the next one as upcoming.
            if playhead > active_end + 3.0 and active_index + 1 < len(self._lines):
                active_index = -1
                upcoming_index = self._line_index_after(playhead)
                active_note_index = -1
            else:
                upcoming_index = active_index + 1
                for note_index, note in enumerate(active_line):
                    if float(note["start_time"]) <= playhead + 1e-6:
                        active_note_index = note_index
                    else:
                        break
                if active_note_index < 0:
                    active_note_index = 0
        state = (active_index, active_note_index, upcoming_index)
        if not force and state == self._last_state:
            return
        self._last_state = state

        if active_index >= 0:
            active_line = self._lines[active_index]
            pieces: list[str] = []
            for note_index, note in enumerate(active_line):
                lyric = str(note.get("lyric", "") or "")
                escaped = html.escape(lyric)
                if note_index == active_note_index and lyric.strip():
                    pieces.append(
                        '<span style="color:#ffc857;font-weight:800;">'
                        f"{escaped}</span>"
                    )
                else:
                    pieces.append(escaped)
            self.active_label.setText("".join(pieces))
        else:
            self.active_label.setText("")

        if 0 <= upcoming_index < len(self._lines):
            self.upcoming_label.setText(
                self._line_text(self._lines[upcoming_index])
            )
        else:
            self.upcoming_label.setText("")

    def _line_index_after(self, seconds: float) -> int:
        for index, line in enumerate(self._lines):
            line_start, _line_end = self._line_span(line)
            if line_start > seconds:
                return index
        return len(self._lines)


class ResultsDialog(QDialog):
    """Final score and results summary shown at the end of a song."""

    sing_again_requested = Signal()
    next_in_queue_requested = Signal()

    RANK_COLORS = {
        "S": "#3ddc97",
        "A": "#7ee3a8",
        "B": "#f5c451",
        "C": "#f5a04a",
        "D": "#ff7b7b",
    }

    def __init__(
        self,
        song_title: str = "",
        note_source: object = "ai_detected",
        perfect_frames: int = 0,
        good_frames: int = 0,
        missed_frames: int = 0,
        max_streak: int = 0,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Final Score & Results Summary")
        self.setModal(True)
        self.setMinimumWidth(460)

        self.song_title = str(song_title or "").strip() or "Untitled Song"
        self.note_source = note_source_display_name(note_source)
        self.perfect_frames = max(0, int(perfect_frames))
        self.good_frames = max(0, int(good_frames))
        self.missed_frames = max(0, int(missed_frames))
        self.max_streak = max(0, int(max_streak))
        self.score_percent = results_score_percentage(
            self.perfect_frames, self.good_frames, self.missed_frames
        )
        self.rank = results_rank(self.score_percent)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(14)

        self.song_title_label = QLabel(self.song_title)
        self.song_title_label.setObjectName("songTitle")
        self.song_title_label.setWordWrap(True)
        self.song_title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.song_title_label)

        self.source_label = QLabel(f"Note source: {self.note_source}")
        self.source_label.setObjectName("mutedLabel")
        self.source_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.source_label)

        score_row = QHBoxLayout()
        score_row.setSpacing(18)
        score_row.addStretch(1)

        self.rank_label = QLabel(self.rank)
        self.rank_label.setObjectName("resultsRank")
        self.rank_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.rank_label.setMinimumWidth(120)
        self.rank_label.setStyleSheet(
            f"font-size: 76px; font-weight: 900; "
            f"color: {self.RANK_COLORS.get(self.rank, '#e6ebf5')};"
        )
        score_row.addWidget(self.rank_label)

        score_column = QVBoxLayout()
        score_column.setSpacing(0)
        score_caption = QLabel("FINAL SCORE")
        score_caption.setObjectName("sectionLabel")
        score_column.addWidget(score_caption)
        self.score_label = QLabel(f"{self.score_percent:.1f}%")
        self.score_label.setObjectName("resultsScore")
        self.score_label.setStyleSheet(
            "font-size: 36px; font-weight: 800; color: #e6ebf5;"
        )
        score_column.addWidget(self.score_label)
        score_row.addLayout(score_column)
        score_row.addStretch(1)
        layout.addLayout(score_row)

        card = QFrame()
        card.setObjectName("card")
        grid = QGridLayout(card)
        grid.setContentsMargins(16, 12, 16, 12)
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(8)

        self.perfect_label = QLabel(str(self.perfect_frames))
        self.perfect_label.setStyleSheet(
            "font-size: 22px; font-weight: 800; color: #3ddc97;"
        )
        self.perfect_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.good_label = QLabel(str(self.good_frames))
        self.good_label.setStyleSheet(
            "font-size: 22px; font-weight: 800; color: #f5c451;"
        )
        self.good_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.missed_label = QLabel(str(self.missed_frames))
        self.missed_label.setStyleSheet(
            "font-size: 22px; font-weight: 800; color: #ff7b7b;"
        )
        self.missed_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.streak_label = QLabel(str(self.max_streak))
        self.streak_label.setStyleSheet(
            "font-size: 22px; font-weight: 800; color: #ffc857;"
        )
        self.streak_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        headers = ["PERFECT", "GOOD", "MISSED", "BEST STREAK"]
        values = [
            self.perfect_label,
            self.good_label,
            self.missed_label,
            self.streak_label,
        ]
        for column, (header, value_label) in enumerate(zip(headers, values)):
            caption = QLabel(header)
            caption.setObjectName("sectionLabel")
            caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
            grid.addWidget(caption, 0, column)
            grid.addWidget(value_label, 1, column)
        layout.addWidget(card)

        buttons = QHBoxLayout()
        buttons.setSpacing(10)
        buttons.addStretch(1)

        self.sing_again_btn = QPushButton("Sing Again")
        self.sing_again_btn.setObjectName("primaryButton")
        self.sing_again_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.sing_again_btn.clicked.connect(self._on_sing_again)
        self.sing_again_button = self.sing_again_btn
        buttons.addWidget(self.sing_again_btn)

        self.next_in_queue_btn = QPushButton("Next in Queue")
        self.next_in_queue_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.next_in_queue_btn.clicked.connect(self._on_next_in_queue)
        self.next_queue_btn = self.next_in_queue_btn
        self.next_queue_button = self.next_in_queue_btn
        buttons.addWidget(self.next_in_queue_btn)

        self.close_btn = QPushButton("Close")
        self.close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.close_btn.clicked.connect(self.accept)
        buttons.addWidget(self.close_btn)
        buttons.addStretch(1)
        layout.addLayout(buttons)

    @Slot()
    def _on_sing_again(self) -> None:
        self.sing_again_requested.emit()
        self.accept()

    @Slot()
    def _on_next_in_queue(self) -> None:
        self.next_in_queue_requested.emit()
        self.accept()


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Aphiola Torture Device")
        self.resize(1220, 820)
        self.setMinimumSize(1080, 700)
        self.setStyleSheet(STYLESHEET)

        self.audio = AudioEngine()
        self.worker_thread: PipelineThread | None = None
        self.mic_thread: MicrophoneThread | None = None
        self._closing = False

        # Queue entries: dicts with url, video_id, title, status, detail,
        # result and the matching QListWidgetItem.
        self.queue: list[dict] = []

        # Current song state.
        self.current_video_id: str | None = None
        self.target_points: list[tuple[float, float, float]] = []
        self.target_times: list[float] = []
        self.target_notes: list[dict] = []
        self.target_note_starts: list[float] = []
        self.target_source: str = "ai_detected"
        self.live_history: deque[tuple[float, float, float]] = deque(maxlen=600)
        self.live_preview: tuple[float, float] | None = None
        self.score_samples: deque[tuple[float, float]] = deque(maxlen=800)
        self.offset_ms = 0
        self.mic_devices: list[dict] = []
        self._active_mic_label = "the selected microphone"

        # Detailed session statistics for the end-of-song results dialog.
        self.perfect_frames = 0
        self.good_frames = 0
        self.missed_frames = 0
        self.max_streak = 0
        self._current_streak = 0
        self._last_scored_playhead: float | None = None
        self._completion_results_shown = False
        self._results_dialog: ResultsDialog | None = None

        self._last_time_text = ""

        self._build_ui()
        self._build_status_bar()

        self.tick_timer = QTimer(self)
        self.tick_timer.setInterval(33)
        self.tick_timer.timeout.connect(self._on_tick)
        self.tick_timer.start()

        QTimer.singleShot(250, self.start_microphone)

    # -- UI construction -------------------------------------------------
    def _build_ui(self) -> None:
        self._build_toolbar()
        central = QWidget(self)
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(14)

        root.addWidget(self._build_left_panel(), 0)
        root.addLayout(self._build_right_panel(), 1)

    def _build_toolbar(self) -> None:
        toolbar = QToolBar("Main", self)
        toolbar.setObjectName("topToolbar")
        toolbar.setMovable(False)
        toolbar.setFloatable(False)
        self.top_toolbar = toolbar

        self.usdb_login_btn = QPushButton("USDB Login")
        self.usdb_login_btn.setObjectName("usdbLoginButton")
        self.usdb_login_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.usdb_login_btn.setToolTip(
            "Save optional USDB credentials for synced UltraStar chart lookup."
        )
        self.usdb_login_btn.clicked.connect(self._on_usdb_login_clicked)
        toolbar.addWidget(self.usdb_login_btn)

        self.octave_fold_btn = QPushButton("Octave Fold Display")
        self.octave_fold_btn.setObjectName("octaveFoldButton")
        self.octave_fold_btn.setCheckable(True)
        self.octave_fold_btn.setChecked(True)
        self.octave_fold_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.octave_fold_btn.setToolTip(
            "Fold your live microphone pitch by whole octaves onto the target "
            "note range so low or high voices line up with notes like C5."
        )
        self.octave_fold_btn.toggled.connect(self._on_octave_fold_toggled)
        self.octave_fold_toggle = self.octave_fold_btn
        toolbar.addWidget(self.octave_fold_btn)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, toolbar)

    def _build_status_bar(self) -> None:
        self.status_bar = self.statusBar()
        self.status_bar.setSizeGripEnabled(False)
        self.note_source_label = QLabel("Notes: AI Detected")
        self.note_source_label.setObjectName("noteSourceLabel")
        self.note_source_label.setToolTip(
            "Source of the target note chart for the loaded song."
        )
        self.status_bar.addPermanentWidget(self.note_source_label)
        label = pipeline.get_compute_device_label()
        self.compute_device_label = QLabel(f"Compute: {label}")
        self.compute_device_label.setObjectName("computeDeviceLabel")
        self.compute_device_label.setToolTip(
            "ONNX Runtime compute device used for vocal separation "
            "(GPU when available, otherwise CPU)."
        )
        self.status_bar.addPermanentWidget(self.compute_device_label)
        self.status_bar.showMessage("Ready")

    def _build_left_panel(self) -> QWidget:
        panel = QWidget(self)
        panel.setObjectName("leftPanel")
        panel.setFixedWidth(334)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)

        title = QLabel("Aphiola Torture Device")
        title.setObjectName("appTitle")
        layout.addWidget(title)

        subtitle = QLabel("Download, split vocals, and score your pitch live.")
        subtitle.setObjectName("mutedLabel")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)

        urls_label = QLabel("YOUTUBE URLS (ONE PER LINE)")
        urls_label.setObjectName("sectionLabel")
        layout.addWidget(urls_label)

        self.url_edit = QPlainTextEdit()
        self.url_edit.setPlaceholderText(
            "https://www.youtube.com/watch?v=...\n"
            "https://youtu.be/..."
        )
        self.url_edit.setMinimumHeight(96)
        self.url_edit.setMaximumHeight(140)
        layout.addWidget(self.url_edit)

        self.add_btn = QPushButton("Add to Queue")
        self.add_btn.setObjectName("primaryButton")
        self.add_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.add_btn.clicked.connect(self._on_add_clicked)
        layout.addWidget(self.add_btn)

        queue_header = QHBoxLayout()
        queue_label = QLabel("SONG QUEUE")
        queue_label.setObjectName("sectionLabel")
        queue_header.addWidget(queue_label)
        queue_header.addStretch(1)
        hint = QLabel("double-click a Ready song")
        hint.setObjectName("mutedLabel")
        queue_header.addWidget(hint)
        layout.addLayout(queue_header)

        self.queue_list = QListWidget()
        self.queue_list.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self.queue_list.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.queue_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.queue_list.setMinimumHeight(200)
        self.queue_list.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        self.queue_list.itemDoubleClicked.connect(self._on_queue_double_clicked)
        self.queue_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.queue_list.customContextMenuRequested.connect(self._on_queue_context_menu)
        layout.addWidget(self.queue_list, 1)

        queue_actions = QHBoxLayout()
        queue_actions.setSpacing(8)

        self.import_chart_btn = QPushButton("Import MIDI / Chart")
        self.import_chart_btn.setObjectName("importChartButton")
        self.import_chart_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.import_chart_btn.setToolTip(
            "Import a local .mid/.midi vocal melody or UltraStar .txt chart "
            "for the selected song."
        )
        self.import_chart_btn.clicked.connect(self._on_import_chart_clicked)
        self.import_midi_btn = self.import_chart_btn
        self.import_chart_btn.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        queue_actions.addWidget(self.import_chart_btn, 1)

        self.refetch_chart_btn = QPushButton("Re-fetch Chart")
        self.refetch_chart_btn.setObjectName("refetchChartButton")
        self.refetch_chart_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.refetch_chart_btn.setToolTip(
            "Clear the cached chart and re-run online chart lookup for the "
            "selected queued song (keeps downloaded audio and stems)."
        )
        self.refetch_chart_btn.clicked.connect(self._on_refetch_chart_clicked)
        self.refetch_btn = self.refetch_chart_btn
        self.refetch_chart_btn.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        queue_actions.addWidget(self.refetch_chart_btn, 1)
        layout.addLayout(queue_actions)

        queue_actions_secondary = QHBoxLayout()
        queue_actions_secondary.setSpacing(8)

        self.remove_btn = QPushButton("Remove")
        self.remove_btn.setObjectName("removeQueueButton")
        self.remove_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.remove_btn.setToolTip(
            "Remove the selected song from the queue (Delete). If it is "
            "playing, playback stops; if it is processing, the job is cancelled."
        )
        self.remove_btn.clicked.connect(self._on_remove_clicked)
        self.remove_button = self.remove_btn
        self.remove_btn.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        queue_actions_secondary.addWidget(self.remove_btn, 1)

        self.clear_queue_btn = QPushButton("Clear Queue")
        self.clear_queue_btn.setObjectName("clearQueueButton")
        self.clear_queue_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clear_queue_btn.setToolTip(
            "Remove every song from the queue. Cached files are kept unless "
            "you use Delete Cached Files from an item's right-click menu."
        )
        self.clear_queue_btn.clicked.connect(self._on_clear_queue_clicked)
        self.clear_queue_button = self.clear_queue_btn
        self.clear_queue_btn.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        queue_actions_secondary.addWidget(self.clear_queue_btn, 1)
        layout.addLayout(queue_actions_secondary)

        self.delete_shortcut = QShortcut(QKeySequence.Delete, self.queue_list)
        self.delete_shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
        self.delete_shortcut.activated.connect(self._on_remove_clicked)
        self.remove_shortcut = self.delete_shortcut

        self.worker_status_label = QLabel("Idle")
        self.worker_status_label.setObjectName("mutedLabel")
        self.worker_status_label.setWordWrap(True)
        self.worker_status_label.setMinimumHeight(34)
        layout.addWidget(self.worker_status_label)

        return panel

    def _build_right_panel(self) -> QVBoxLayout:
        layout = QVBoxLayout()
        layout.setSpacing(10)

        header = QHBoxLayout()
        self.song_title_label = QLabel("No song loaded")
        self.song_title_label.setObjectName("songTitle")
        self.song_title_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.song_title_label.setToolTip("")
        header.addWidget(self.song_title_label, 1)
        self.time_label = QLabel("0:00 / 0:00")
        self.time_label.setObjectName("timeLabel")
        header.addWidget(self.time_label, 0, Qt.AlignmentFlag.AlignRight)
        layout.addLayout(header)

        # Stats row: accuracy card + now-singing card.
        stats = QHBoxLayout()
        stats.setSpacing(10)

        accuracy_card = QFrame()
        accuracy_card.setObjectName("card")
        accuracy_layout = QVBoxLayout(accuracy_card)
        accuracy_layout.setContentsMargins(14, 8, 14, 8)
        accuracy_layout.setSpacing(1)
        accuracy_caption = QLabel("LIVE ACCURACY")
        accuracy_caption.setObjectName("sectionLabel")
        accuracy_layout.addWidget(accuracy_caption)
        self.accuracy_value = QLabel("—")
        self.accuracy_value.setObjectName("accuracyValue")
        accuracy_layout.addWidget(self.accuracy_value)
        self.feedback_label = QLabel("Add a song to begin")
        self.feedback_label.setObjectName("feedbackLabel")
        accuracy_layout.addWidget(self.feedback_label)
        accuracy_card.setFixedWidth(196)
        stats.addWidget(accuracy_card)

        notes_card = QFrame()
        notes_card.setObjectName("card")
        notes_layout = QVBoxLayout(notes_card)
        notes_layout.setContentsMargins(14, 8, 14, 8)
        notes_layout.setSpacing(1)
        notes_caption = QLabel("NOW SINGING")
        notes_caption.setObjectName("sectionLabel")
        notes_layout.addWidget(notes_caption)
        self.target_note_label = QLabel("Target: —")
        self.target_note_label.setObjectName("noteTarget")
        notes_layout.addWidget(self.target_note_label)
        self.sung_note_label = QLabel("You: —")
        self.sung_note_label.setObjectName("noteSung")
        notes_layout.addWidget(self.sung_note_label)
        self.note_hint_label = QLabel("Octave-tolerant scoring (±0.6 full, ±1.1 partial)")
        self.note_hint_label.setObjectName("mutedLabel")
        notes_layout.addWidget(self.note_hint_label)
        stats.addWidget(notes_card, 1)

        layout.addLayout(stats)

        # Synced lyric lines directly above the pitch canvas.
        self.lyrics_display = LyricDisplay(self)
        self.lyric_active_label = self.lyrics_display.active_label
        self.lyric_upcoming_label = self.lyrics_display.upcoming_label
        layout.addWidget(self.lyrics_display, 0)

        # Pitch canvas.
        self.canvas = PitchCanvas(self)
        self.canvas.set_live_history(self.live_history)
        self.canvas.set_octave_fold_enabled(self.octave_fold_btn.isChecked())
        layout.addWidget(self.canvas, 1)

        # Controls row 1: transport + audio mode + microphone.
        controls = QHBoxLayout()
        controls.setSpacing(8)

        self.play_btn = QPushButton("Play")
        self.play_btn.setObjectName("primaryButton")
        self.play_btn.setFixedWidth(86)
        self.play_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.play_btn.setEnabled(False)
        self.play_btn.clicked.connect(self._on_play_clicked)
        controls.addWidget(self.play_btn)

        self.restart_btn = QPushButton("Restart")
        self.restart_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.restart_btn.setEnabled(False)
        self.restart_btn.clicked.connect(self._on_restart_clicked)
        controls.addWidget(self.restart_btn)

        self.finish_btn = QPushButton("Finish & Score")
        self.finish_btn.setObjectName("finishSongButton")
        self.finish_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.finish_btn.setEnabled(False)
        self.finish_btn.setToolTip(
            "End the song early and open the Final Score & Results Summary."
        )
        self.finish_btn.clicked.connect(self._on_finish_song_clicked)
        self.finish_song_btn = self.finish_btn
        controls.addWidget(self.finish_btn)

        self.guide_btn = QPushButton("Instrumental Only")
        self.guide_btn.setObjectName("accentButton")
        self.guide_btn.setCheckable(True)
        self.guide_btn.setMinimumWidth(190)
        self.guide_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.guide_btn.setToolTip(
            "Toggle between the isolated backing track and the original audio "
            "with guide vocals mixed back in."
        )
        self.guide_btn.toggled.connect(self._on_guide_toggled)
        controls.addWidget(self.guide_btn)

        controls.addStretch(1)

        self.mic_device_combo = QComboBox()
        self.mic_device_combo.setObjectName("micDeviceCombo")
        self.mic_device_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.mic_device_combo.setMinimumContentsLength(10)
        self.mic_device_combo.setMinimumWidth(130)
        self.mic_device_combo.setMaximumWidth(210)
        self.mic_device_combo.setToolTip("Select the microphone input device.")
        self.mic_device_combo.setAccessibleName("Microphone input device")
        controls.addWidget(self.mic_device_combo)

        self.mic_level_meter = QProgressBar()
        self.mic_level_meter.setObjectName("micLevelMeter")
        self.mic_level_meter.setRange(0, 100)
        self.mic_level_meter.setValue(0)
        self.mic_level_meter.setTextVisible(False)
        self.mic_level_meter.setFixedSize(64, 12)
        self.mic_level_meter.setToolTip(
            "Live microphone input level (RMS). Move the bar by singing or "
            "speaking to confirm the mic is picking up sound."
        )
        controls.addWidget(self.mic_level_meter)

        self.mic_btn = QPushButton("Microphone")
        self.mic_btn.setObjectName("micButton")
        self.mic_btn.setCheckable(True)
        self.mic_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.mic_btn.setToolTip("Start or stop real-time microphone pitch tracking.")
        self.mic_btn.toggled.connect(self._on_mic_toggled)
        controls.addWidget(self.mic_btn)

        self._populate_mic_devices()
        layout.addLayout(controls)

        # Controls row 2: microphone latency offset.
        offset_row = QHBoxLayout()
        offset_row.setSpacing(8)

        self.mic_status_label = QLabel("Mic: off")
        self.mic_status_label.setObjectName("micStatusLabel")
        offset_row.addWidget(self.mic_status_label)

        offset_row.addStretch(1)

        offset_caption = QLabel("Mic latency offset")
        offset_caption.setObjectName("sectionLabel")
        offset_row.addWidget(offset_caption)

        self.offset_slider = QSlider(Qt.Orientation.Horizontal)
        self.offset_slider.setRange(-300, 300)
        self.offset_slider.setSingleStep(10)
        self.offset_slider.setPageStep(50)
        self.offset_slider.setValue(0)
        self.offset_slider.setFixedHeight(24)
        self.offset_slider.setMaximumWidth(280)
        self.offset_slider.setToolTip(
            "Shift the live mic pitch relative to the song timeline. "
            "Positive values move your live pitch earlier to compensate for "
            "audio output + microphone delay."
        )
        self.offset_slider.valueChanged.connect(self._on_offset_changed)
        offset_row.addWidget(self.offset_slider, 1)

        self.offset_label = QLabel("+0 ms")
        self.offset_label.setFixedWidth(56)
        self.offset_label.setObjectName("timeLabel")
        offset_row.addWidget(self.offset_label)

        offset_hint = QLabel("−300 … +300 ms")
        offset_hint.setObjectName("mutedLabel")
        offset_row.addWidget(offset_hint)
        offset_row.addStretch(0)
        layout.addLayout(offset_row)

        return layout

    # -- queue / pipeline ------------------------------------------------
    def _refresh_queue_item(self, entry: dict) -> None:
        item: QListWidgetItem = entry["item"]
        title = entry["title"] or entry["video_id"] or entry["url"]
        item.setText(f"●  {entry['status']}   {title}")
        item.setForeground(STATUS_COLORS.get(entry["status"], QColor("#e6ebf5")))
        font = item.font()
        font.setBold(entry["status"] == "Processing")
        item.setFont(font)
        tooltip = entry.get("detail") or entry["url"]
        item.setToolTip(tooltip)

    def _add_queue_entry(self, url: str, video_id: str | None, title: str,
                         status: str, detail: str = "") -> dict:
        item = QListWidgetItem()
        entry = {
            "url": url,
            "video_id": video_id,
            "title": title,
            "status": status,
            "detail": detail,
            "result": None,
            "item": item,
        }
        self.queue_list.addItem(item)
        self.queue.append(entry)
        self._refresh_queue_item(entry)
        return entry

    def _set_worker_status(self, text: str) -> None:
        if self.worker_status_label.text() != text:
            self.worker_status_label.setText(text)
        status_bar = getattr(self, "status_bar", None)
        if status_bar is not None and status_bar.currentMessage() != text:
            status_bar.showMessage(text)

    @Slot()
    def _on_usdb_login_clicked(self) -> None:
        dialog = UsdbLoginDialog(self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            username, _password = dialog.credentials()
            if username:
                self._set_worker_status("USDB credentials saved.")
            else:
                self._set_worker_status("USDB credentials cleared.")

    @Slot(bool)
    def _on_octave_fold_toggled(self, checked: bool) -> None:
        canvas = getattr(self, "canvas", None)
        if canvas is not None:
            canvas.set_octave_fold_enabled(bool(checked))
            canvas.update()
        if hasattr(self, "feedback_label"):
            self._update_readouts(force=True)

    def _set_note_source(self, source: object) -> None:
        text = note_source_label(source)
        if self.note_source_label.text() != text:
            self.note_source_label.setText(text)

    def _selected_queue_entry(
        self, allow_current_fallback: bool = True
    ) -> dict | None:
        item = self.queue_list.currentItem()
        entry = next((e for e in self.queue if e["item"] is item), None)
        if entry is None:
            selected = self.queue_list.selectedItems()
            if selected:
                entry = next(
                    (e for e in self.queue if e["item"] is selected[0]), None
                )
        if (
            entry is None
            and allow_current_fallback
            and self.current_video_id
        ):
            entry = next(
                (e for e in self.queue if e.get("video_id") == self.current_video_id),
                None,
            )
        return entry

    def _stop_and_unload_current_song(self) -> None:
        """Stop playback cleanly and clear the loaded-song UI state."""
        audio = self.audio
        try:
            pause = getattr(audio, "pause", None)
            if callable(pause):
                pause()
            unload = getattr(audio, "unload", None)
            if callable(unload):
                unload()
            else:
                shutdown = getattr(audio, "shutdown", None)
                if callable(shutdown):
                    shutdown()
        except Exception:
            # Removal must still clear the queue even if audio teardown fails.
            pass

        self.current_video_id = None
        self.target_points = []
        self.target_times = []
        self.target_notes = []
        self.target_note_starts = []
        self.target_source = "ai_detected"
        self.live_history.clear()
        self.score_samples.clear()
        self._reset_session_stats()
        self.live_preview = None
        self.canvas.clear_song()
        self.canvas.set_live_preview(None)
        self.lyrics_display.set_notes([])
        self.song_title_label.setText("No song loaded")
        self.song_title_label.setToolTip("")
        self.play_btn.setText("Play")
        self.play_btn.setEnabled(False)
        self.restart_btn.setEnabled(False)
        self.finish_btn.setEnabled(False)
        self._close_results_dialog()
        self._set_note_source("ai_detected")
        self._update_readouts(force=True)

    def _cancel_worker_for(self, video_id: str | None) -> bool:
        """Request cancellation if the active pipeline job matches video_id."""
        thread = self.worker_thread
        if thread is None or not video_id:
            return False
        if getattr(thread, "video_id", None) != video_id:
            return False
        try:
            running = bool(thread.isRunning())
        except Exception:
            running = False
        if not running:
            return False
        cancel_event = getattr(thread, "cancel_event", None)
        if cancel_event is not None:
            try:
                cancel_event.set()
            except Exception:
                return False
        return True

    def _remove_queue_entry(self, entry: dict) -> bool:
        """Remove *entry* from the queue, cancelling/stopping as needed."""
        if entry not in self.queue:
            return False
        row = self.queue_list.row(entry["item"])
        index = self.queue.index(entry)
        video_id = entry.get("video_id")
        title = entry.get("title") or video_id or entry.get("url") or "song"

        if video_id and video_id == self.current_video_id:
            self._stop_and_unload_current_song()
        cancelled = self._cancel_worker_for(video_id)

        self.queue.pop(index)
        item = entry.get("item")
        if row >= 0:
            self.queue_list.takeItem(row)
        else:
            try:
                self.queue_list.removeItemWidget(item)
            except Exception:
                pass

        # Automatically select the next item (or the previous one if the
        # removed item was last). If the queue is empty, clear selection.
        if self.queue_list.count() > 0:
            target_row = min(max(row, 0), self.queue_list.count() - 1)
            self.queue_list.setCurrentRow(target_row)
        else:
            self.queue_list.clearSelection()
            self.queue_list.setCurrentItem(None)

        if cancelled:
            self._set_worker_status(
                f"Removed {title} from the queue; cancelling its job."
            )
        else:
            self._set_worker_status(f"Removed {title} from the queue.")
        return True

    @Slot()
    def _on_remove_clicked(self) -> None:
        entry = self._selected_queue_entry(allow_current_fallback=False)
        if entry is None:
            self._set_worker_status("Select a queued song to remove.")
            return
        self._remove_queue_entry(entry)

    @Slot()
    def _on_clear_queue_clicked(self) -> None:
        if not self.queue:
            self._set_worker_status("Queue is already empty.")
            return
        thread = self.worker_thread
        if thread is not None:
            cancel_event = getattr(thread, "cancel_event", None)
            if cancel_event is not None:
                try:
                    cancel_event.set()
                except Exception:
                    pass
        if self.current_video_id is not None:
            self._stop_and_unload_current_song()
        self.queue.clear()
        self.queue_list.clear()
        self._set_worker_status("Queue cleared.")

    def _delete_cached_files_for_entry(self, entry: dict) -> bool:
        video_id = str(entry.get("video_id") or "")
        if not video_id or Path(video_id).name != video_id:
            self._set_worker_status("No cached files for this queue entry.")
            return False
        title = entry.get("title") or video_id
        cache_path = pipeline.video_cache_dir(video_id)
        if not cache_path.exists():
            self._set_worker_status(f"No cached files found for {title}.")
            return False
        try:
            shutil.rmtree(cache_path)
        except OSError as exc:
            self._set_worker_status(f"Could not delete cached files: {exc}")
            return False
        self._set_worker_status(f"Deleted cached files for {title}.")
        return True

    def _on_queue_context_menu(self, position) -> None:
        item = self.queue_list.itemAt(position)
        if item is None:
            return
        entry = next((e for e in self.queue if e["item"] is item), None)
        if entry is None:
            return
        self.queue_list.setCurrentItem(item)
        menu = QMenu(self.queue_list)
        remove_action = menu.addAction("Remove from Queue")
        delete_cache_action = menu.addAction("Delete Cached Files")
        delete_cache_action.setEnabled(bool(entry.get("video_id")))
        chosen = menu.exec(self.queue_list.mapToGlobal(position))
        if chosen is remove_action:
            self._remove_queue_entry(entry)
        elif chosen is delete_cache_action:
            self._delete_cached_files_for_entry(entry)

    @Slot()
    def _on_import_chart_clicked(self) -> None:
        entry = self._selected_queue_entry()
        if entry is None or not entry.get("video_id"):
            self._set_worker_status(
                "Select a queued song to import a MIDI or UltraStar chart for."
            )
            return
        video_id = str(entry["video_id"])
        file_path, _selected_filter = QFileDialog.getOpenFileName(
            self,
            "Import MIDI / Chart",
            str(Path.home()),
            "MIDI / UltraStar Charts (*.mid *.midi *.txt);;"
            "MIDI Files (*.mid *.midi);;"
            "UltraStar Charts (*.txt);;"
            "All Files (*)",
        )
        if not file_path:
            return
        path = Path(file_path)
        suffix = path.suffix.lower()
        try:
            if suffix in (".mid", ".midi"):
                tracks = pipeline.list_midi_tracks(path)
                if not tracks:
                    raise pipeline.PipelineError(
                        "The selected MIDI file contains no note tracks."
                    )
                selected_track_index = tracks[0]["track_index"]
                if len(tracks) > 1:
                    default_track_index = pipeline.detect_vocal_track_index(path)
                    labels = [
                        f"{track['track_name']} — {track['note_count']} notes "
                        f"({track['pitch_range']})"
                        for track in tracks
                    ]
                    default_position = 0
                    for position, track in enumerate(tracks):
                        if track["track_index"] == default_track_index:
                            default_position = position
                            break
                    chosen_label, accepted = QInputDialog.getItem(
                        self,
                        "Select Vocal Track",
                        f"Choose the vocal melody track in {path.name}:",
                        labels,
                        default_position,
                        False,
                    )
                    if not accepted:
                        return
                    try:
                        selected_position = labels.index(chosen_label)
                    except ValueError:
                        selected_position = default_position
                    selected_track_index = tracks[selected_position]["track_index"]
                imported = pipeline.load_midi_chart(
                    path,
                    track_index=selected_track_index,
                    video_id=video_id,
                )
            elif suffix == ".txt":
                imported = pipeline.load_local_ultrastar_txt(path, video_id)
            else:
                self._set_worker_status(
                    "Unsupported chart file. Choose a .mid, .midi or .txt file."
                )
                return
        except Exception as exc:
            self._set_worker_status(f"Chart import failed: {exc}")
            return
        self._apply_imported_chart(entry, imported)

    def _apply_imported_chart(self, entry: dict, imported: dict) -> None:
        video_id = str(entry.get("video_id") or imported.get("video_id") or "")
        source = str(imported.get("source") or "manual_chart")
        imported_notes = list(imported.get("notes") or [])
        imported_points = list(imported.get("points") or [])
        pitch_path = str(imported.get("pitch_path") or "")

        result = entry.get("result")
        if isinstance(result, dict):
            result["notes"] = imported_notes
            result["note_blocks"] = imported_notes
            result["pitch_points"] = imported_points
            result["source"] = source
            result["note_source"] = source
            if pitch_path:
                result["pitch_path"] = pitch_path

        if (
            video_id
            and video_id == self.current_video_id
            and self.audio.has_song
        ):
            payload = pipeline.load_pitch_target(video_id)
            if not isinstance(payload, dict):
                payload = {
                    "notes": imported_notes,
                    "points": imported_points,
                    "source": source,
                }
            source = str(payload.get("source") or source)
            loaded_points: list[tuple[float, float, float]] = []
            for item in payload.get("points") or []:
                try:
                    loaded_points.append(
                        (float(item[0]), float(item[1]), float(item[2]))
                    )
                except (TypeError, ValueError, IndexError):
                    continue
            notes = PitchCanvas._clean_notes(payload.get("notes") or [])
            self.target_points = loaded_points
            self.target_times = [point[0] for point in loaded_points]
            self.target_notes = notes
            self.target_note_starts = [note["start_time"] for note in notes]
            self.target_source = source
            self._set_note_source(source)
            self.lyrics_display.set_notes(notes)

            playhead = self.audio.position_seconds
            duration = max(
                self.audio.duration_seconds,
                float(entry.get("result", {}).get("duration") or 0.0)
                if isinstance(entry.get("result"), dict)
                else 0.0,
            )
            self.canvas.set_song(
                [list(point) for point in loaded_points],
                duration,
                notes=notes,
            )
            self.canvas.set_playhead(playhead)
            self.canvas.update()
            self._update_readouts(force=True)

        title = entry.get("title") or video_id or "song"
        kind = "MIDI" if source == "manual_midi" else "UltraStar"
        self._set_worker_status(f"Imported {kind} chart for {title}.")

    @Slot()
    def _on_refetch_chart_clicked(self) -> None:
        entry = self._selected_queue_entry()
        if entry is None or not entry.get("video_id"):
            self._set_worker_status("Select a queued song to re-fetch its chart.")
            return
        if self.worker_thread is not None and self.worker_thread.isRunning():
            self._set_worker_status(
                "Wait for the current processing job to finish before re-fetching."
            )
            return
        video_id = entry["video_id"]
        pipeline.clear_chart_cache(video_id)
        if entry["status"] != "Processing":
            entry["status"] = "Processing"
        entry["detail"] = "Re-fetching chart..."
        self._refresh_queue_item(entry)
        title = entry.get("title") or video_id
        self._set_worker_status(f"Re-fetching chart: {title}")

        thread = PipelineThread(
            entry["url"],
            video_id,
            threading.Event(),
            self,
            mode="refetch_chart",
        )
        thread.progress.connect(self._on_job_progress)
        thread.done.connect(self._on_job_done)
        thread.finished.connect(self._on_job_thread_finished)
        self.worker_thread = thread
        thread.start()

    @Slot()
    def _on_add_clicked(self) -> None:
        lines = [line.strip() for line in self.url_edit.toPlainText().splitlines() if line.strip()]
        if not lines:
            self._set_worker_status("Paste at least one YouTube URL first.")
            return

        added = 0
        duplicates = 0
        invalid = 0
        for line in lines:
            try:
                video_id = pipeline.extract_video_id(line)
            except ValueError:
                invalid += 1
                self._add_queue_entry(
                    line, None, line[:48], "Error", "Not a recognized YouTube URL or video ID"
                )
                continue
            if any(entry.get("video_id") == video_id for entry in self.queue):
                duplicates += 1
                continue
            self._add_queue_entry(line, video_id, video_id, "Queued")
            added += 1

        self.url_edit.clear()
        parts = []
        if added:
            parts.append(f"Added {added} song{'s' if added != 1 else ''} to the queue.")
        if duplicates:
            parts.append(f"Skipped {duplicates} duplicate{'s' if duplicates != 1 else ''}.")
        if invalid:
            parts.append(f"{invalid} invalid URL{'s' if invalid != 1 else ''} marked as Error.")
        self._set_worker_status(" ".join(parts) or "Nothing added.")
        self._maybe_start_next()

    def _maybe_start_next(self) -> None:
        if self._closing or (self.worker_thread is not None and self.worker_thread.isRunning()):
            return
        entry = next((e for e in self.queue if e["status"] == "Queued"), None)
        if entry is None:
            return
        entry["status"] = "Processing"
        entry["detail"] = "Starting..."
        self._refresh_queue_item(entry)
        title = entry["title"] or entry["video_id"]
        self._set_worker_status(f"Processing: {title}")

        thread = PipelineThread(entry["url"], entry["video_id"], threading.Event(), self)
        thread.progress.connect(self._on_job_progress)
        thread.done.connect(self._on_job_done)
        thread.finished.connect(self._on_job_thread_finished)
        self.worker_thread = thread
        thread.start()

    @Slot(str, str)
    def _on_job_progress(self, video_id: str, message: str) -> None:
        entry = next(
            (e for e in self.queue if e["video_id"] == video_id and e["status"] == "Processing"),
            None,
        )
        if entry is None:
            return
        entry["detail"] = message
        if entry["item"].toolTip() != message:
            entry["item"].setToolTip(message)
        self._set_worker_status(f"{video_id}: {message}")

    @Slot(str, bool, object)
    def _on_job_done(self, video_id: str, ok: bool, payload: object) -> None:
        entry = next(
            (e for e in self.queue if e["video_id"] == video_id and e["status"] == "Processing"),
            None,
        )
        if entry is None:
            return
        if ok and isinstance(payload, dict):
            entry["status"] = "Ready"
            entry["title"] = payload.get("title") or video_id
            entry["result"] = payload
            entry["detail"] = "Ready to play"
            self._refresh_queue_item(entry)
            self._set_worker_status(f"Ready: {entry['title']}")
            if self._closing:
                return
            if self.current_video_id is None:
                # Auto-load + play the first finished song when nothing is loaded.
                self._play_entry(entry)
            elif (
                video_id == self.current_video_id
                and payload.get("source") is not None
                and self.audio.has_song
            ):
                # Chart was re-fetched for the loaded song: refresh target
                # notes/lyrics without any download or separation work.
                self._load_result(payload)
        else:
            entry["status"] = "Error"
            entry["detail"] = str(payload)
            self._refresh_queue_item(entry)
            self._set_worker_status(f"Error ({video_id}): {payload}")

    @Slot()
    def _on_job_thread_finished(self) -> None:
        thread = self.sender()
        if thread is self.worker_thread:
            self.worker_thread = None
        if isinstance(thread, QThread):
            thread.deleteLater()
        if not self._closing:
            self._maybe_start_next()

    @Slot(QListWidgetItem)
    def _on_queue_double_clicked(self, item: QListWidgetItem) -> None:
        entry = next((e for e in self.queue if e["item"] is item), None)
        if entry is None:
            return
        if entry["status"] == "Ready" and entry.get("result"):
            self._play_entry(entry)
        elif entry["status"] == "Error":
            self._set_worker_status(f"Error ({entry['video_id'] or 'URL'}): {entry['detail']}")

    # -- song loading / playback -----------------------------------------
    def _play_entry(self, entry: dict) -> None:
        result = entry.get("result")
        if not result:
            return
        if self.current_video_id == entry["video_id"] and self.audio.has_song:
            self._start_playback()
            return
        if self._load_result(result):
            self._start_playback()

    def _load_result(self, result: dict) -> bool:
        try:
            loaded_duration = self.audio.load(
                result["instrumental_path"], result["vocals_path"]
            )
        except PlaybackError as exc:
            self._set_worker_status(f"Could not load audio: {exc}")
            return False

        self.current_video_id = result.get("video_id")
        points = []
        for item in result.get("pitch_points") or []:
            try:
                points.append((float(item[0]), float(item[1]), float(item[2])))
            except (TypeError, ValueError, IndexError):
                continue
        self.target_points = points
        self.target_times = [p[0] for p in points]

        # Target note blocks (SingStar-style bars) are normally returned with
        # the worker result; fall back to the cached pitch JSON for older
        # results or manually constructed entries.
        raw_notes = result.get("notes") or result.get("note_blocks") or []
        if not raw_notes and result.get("pitch_path"):
            try:
                payload = json.loads(
                    Path(result["pitch_path"]).read_text(encoding="utf-8")
                )
                if (
                    isinstance(payload, dict)
                    and payload.get("version") == pipeline.PITCH_VERSION
                ):
                    raw_notes = payload.get("notes") or []
            except Exception:
                raw_notes = []
        notes = PitchCanvas._clean_notes(raw_notes)
        self.target_notes = notes
        self.target_note_starts = [note["start_time"] for note in notes]

        source = result.get("source") or result.get("note_source")
        if not source:
            for note in notes:
                if note.get("source"):
                    source = note.get("source")
                    break
        source = source or "ai_detected"
        self.target_source = str(source)
        self._set_note_source(source)
        self.lyrics_display.set_notes(notes)

        self.live_history.clear()
        self.score_samples.clear()
        self._reset_session_stats()
        self.live_preview = None
        self._close_results_dialog()

        duration = max(float(result.get("duration") or 0.0), loaded_duration)
        self.canvas.set_song([list(p) for p in points], duration, notes=notes)
        self.canvas.set_live_preview(None)
        self.song_title_label.setText(result.get("title") or self.current_video_id or "")
        self.song_title_label.setToolTip(result.get("title") or "")
        self.play_btn.setEnabled(True)
        self.restart_btn.setEnabled(True)
        self.finish_btn.setEnabled(True)
        self.audio.set_guide_enabled(self.guide_btn.isChecked())
        self._update_readouts(force=True)
        return True

    def _start_playback(self) -> None:
        if not self.audio.has_song:
            return
        if self.audio.finished or self.audio.position_seconds <= 1e-6:
            # A fresh start after the song ended (or from the top) begins a
            # new scoring take; drop the previous take's history and stats.
            self.live_history.clear()
            self.score_samples.clear()
            self._reset_session_stats()
            self.live_preview = None
            self.canvas.set_playhead(0.0)
        try:
            self.audio.play()
        except PlaybackError as exc:
            self._set_worker_status(f"Playback unavailable: {exc}")
            self.feedback_label.setText("Audio output unavailable")

    @Slot()
    def _on_play_clicked(self) -> None:
        if not self.audio.has_song:
            return
        if self.audio.is_playing:
            self.audio.pause()
        else:
            self._start_playback()
        self._sync_play_button()

    @Slot()
    def _on_restart_clicked(self) -> None:
        if not self.audio.has_song:
            return
        self.audio.restart()
        self.live_history.clear()
        self.score_samples.clear()
        self.live_preview = None
        self._reset_session_stats()
        self._close_results_dialog()
        self.canvas.set_playhead(0.0)
        self._start_playback()
        self._sync_play_button()
        self._update_readouts(force=True)

    # -- session statistics / results -------------------------------------
    def _reset_session_stats(self) -> None:
        self.perfect_frames = 0
        self.good_frames = 0
        self.missed_frames = 0
        self.max_streak = 0
        self._current_streak = 0
        self._last_scored_playhead = None
        self._completion_results_shown = False

    def _record_scoring_frame(
        self, target_midi: float, live_midi: float | None
    ) -> str:
        """Classify one voiced target-note frame and update session stats."""
        if live_midi is None:
            self.missed_frames += 1
            self._current_streak = 0
            return "missed"
        distance = pitch_class_distance(target_midi, live_midi)
        if distance <= SCORE_FULL_SEMITONES:
            self.perfect_frames += 1
            self._current_streak += 1
            if self._current_streak > self.max_streak:
                self.max_streak = self._current_streak
            return "perfect"
        if distance <= SCORE_PARTIAL_SEMITONES:
            self.good_frames += 1
            self._current_streak += 1
            if self._current_streak > self.max_streak:
                self.max_streak = self._current_streak
            return "good"
        self.missed_frames += 1
        self._current_streak = 0
        return "missed"

    def _track_playback_frame(self, playhead: float) -> None:
        """Score the target note (if any) at the current playback moment."""
        if self._last_scored_playhead is not None:
            if playhead <= self._last_scored_playhead + 1e-4:
                return
        self._last_scored_playhead = playhead
        adjusted_time = playhead - self.offset_ms / 1000.0
        target = self._target_at(adjusted_time)
        if target is None:
            return
        live_midi = self.live_preview[0] if self.live_preview is not None else None
        self._record_scoring_frame(target[1], live_midi)

    @Slot()
    def _on_finish_song_clicked(self) -> None:
        if not self.audio.has_song:
            return
        if self.audio.is_playing:
            has_song = self.audio.has_song
            playhead = self.audio.position_seconds if has_song else 0.0
            if has_song:
                self._track_playback_frame(playhead)
            self.audio.pause()
        self._sync_play_button()
        self._update_readouts(force=True)
        self._show_results_dialog()

    def _current_song_title(self) -> str:
        entry = next(
            (
                e
                for e in self.queue
                if e.get("video_id") == self.current_video_id
            ),
            None,
        )
        if entry is not None and entry.get("title"):
            return str(entry["title"])
        title = self.song_title_label.text().strip()
        return title if title and title != "No song loaded" else "Untitled Song"

    def _show_results_dialog(self) -> None:
        if self._closing:
            return
        self._close_results_dialog()
        dialog = ResultsDialog(
            song_title=self._current_song_title(),
            note_source=self.target_source,
            perfect_frames=self.perfect_frames,
            good_frames=self.good_frames,
            missed_frames=self.missed_frames,
            max_streak=self.max_streak,
            parent=self,
        )
        dialog.sing_again_requested.connect(self._on_results_sing_again)
        dialog.next_in_queue_requested.connect(self._on_results_next_in_queue)
        dialog.finished.connect(self._on_results_dialog_finished)
        self._results_dialog = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _on_results_dialog_finished(self, _result: int = 0) -> None:
        self._results_dialog = None

    def _close_results_dialog(self) -> None:
        dialog = self._results_dialog
        self._results_dialog = None
        if dialog is not None:
            try:
                if dialog.isVisible():
                    dialog.close()
            except Exception:
                pass

    @Slot()
    def _on_results_sing_again(self) -> None:
        self._close_results_dialog()
        self._on_restart_clicked()

    def _find_next_ready_entry(self) -> dict | None:
        """Return the next Ready queue entry after the current song."""
        if not self.queue:
            return None
        current_index = -1
        if self.current_video_id:
            for index, entry in enumerate(self.queue):
                if entry.get("video_id") == self.current_video_id:
                    current_index = index
                    break
        ordered = (
            self.queue[current_index + 1 :] + self.queue[: current_index + 1]
            if current_index >= 0
            else self.queue
        )
        for entry in ordered:
            if (
                entry.get("status") == "Ready"
                and entry.get("result")
                and entry.get("video_id") != self.current_video_id
            ):
                return entry
        return None

    @Slot()
    def _on_results_next_in_queue(self) -> None:
        entry = self._find_next_ready_entry()
        self._close_results_dialog()
        if entry is None:
            self._set_worker_status("No other Ready song in the queue.")
            return
        row = self.queue_list.row(entry["item"])
        if row >= 0:
            self.queue_list.setCurrentRow(row)
        self._play_entry(entry)

    @Slot(bool)
    def _on_guide_toggled(self, checked: bool) -> None:
        self.guide_btn.setText("Original / Guide Vocals" if checked else "Instrumental Only")
        self.audio.set_guide_enabled(checked)

    @Slot(int)
    def _on_offset_changed(self, value: int) -> None:
        self.offset_ms = int(value)
        sign = "+" if value > 0 else ""
        self.offset_label.setText(f"{sign}{value} ms")
        self.canvas.set_offset_seconds(self.offset_ms / 1000.0)
        self.canvas.update()

    def _sync_play_button(self) -> None:
        self.play_btn.setText("Pause" if self.audio.is_playing else "Play")

    # -- microphone ------------------------------------------------------
    def _populate_mic_devices(self) -> None:
        combo = self.mic_device_combo
        blocked = combo.blockSignals(True)
        combo.clear()
        devices, default_index, error = list_input_devices()
        self.mic_devices = devices
        if not devices:
            combo.addItem("No microphone found", None)
            combo.setEnabled(False)
            combo.setToolTip(error or "No microphone input device was detected.")
        else:
            combo.setEnabled(True)
            combo.setToolTip(error or "Select the microphone input device.")
            for device in devices:
                combo.addItem(device["label"], device["index"])
                native_rate = int(round(device["default_samplerate"] or 0.0))
                combo.setItemData(
                    combo.count() - 1,
                    f"{device['label']} — {native_rate} Hz, "
                    f"{device['max_input_channels']} input channel(s)",
                    Qt.ItemDataRole.ToolTipRole,
                )
            if default_index is not None:
                match = combo.findData(default_index)
                if match >= 0:
                    combo.setCurrentIndex(match)
        combo.blockSignals(blocked)
        combo.currentIndexChanged.connect(self._on_mic_device_changed)

    def _selected_mic_device(self) -> tuple[int | None, str]:
        index = self.mic_device_combo.currentData()
        if isinstance(index, int):
            for device in self.mic_devices:
                if device["index"] == index:
                    return index, device["label"]
            return index, f"Input device {index}"
        return None, "the system default microphone"

    def _set_mic_meter(self, level: float) -> None:
        value = int(round(max(0.0, min(1.0, float(level))) * 100.0))
        if self.mic_level_meter.value() != value:
            self.mic_level_meter.setValue(value)

    @Slot(int)
    def _on_mic_device_changed(self, _index: int) -> None:
        if self._closing or not self.mic_btn.isChecked():
            return
        # Switch streams cleanly: release the old device, then open the new
        # one with the same microphone-active state.
        self.stop_microphone()
        if not self._closing:
            self.start_microphone()

    def _set_mic_button_checked(self, checked: bool) -> None:
        blocked = self.mic_btn.blockSignals(True)
        self.mic_btn.setChecked(checked)
        self.mic_btn.blockSignals(blocked)

    @Slot(bool)
    def _on_mic_toggled(self, checked: bool) -> None:
        if checked:
            self.start_microphone()
        else:
            self.stop_microphone()

    def start_microphone(self) -> None:
        if self._closing:
            return
        if self.mic_thread is not None:
            if self.mic_thread.isRunning():
                # Only a leftover/unchecked thread can reach here; retire it
                # before starting a fresh capture attempt.
                self.mic_thread.stop()
                self.mic_thread.wait(500)
            self.mic_thread.deleteLater()
            self.mic_thread = None
        device_index, device_label = self._selected_mic_device()
        self._active_mic_label = device_label
        self.mic_thread = MicrophoneThread(device_index, self)
        self.mic_thread.mic_ready.connect(self._on_mic_ready)
        self.mic_thread.mic_error.connect(self._on_mic_error)
        self.mic_thread.stream_warning.connect(self._on_stream_warning)
        self.mic_thread.pitch.connect(self._on_mic_pitch)
        self.mic_thread.unvoiced.connect(self._on_mic_unvoiced)
        self.mic_thread.level.connect(self._on_mic_level)
        self._set_mic_meter(0.0)
        self.mic_status_label.setText("Mic: starting...")
        self.mic_status_label.setToolTip(f"Opening {device_label}...")
        self._set_mic_button_checked(True)
        self.mic_thread.start()

    def stop_microphone(self) -> None:
        thread = self.mic_thread
        self.mic_thread = None
        if thread is not None:
            thread.stop()
            if not thread.wait(1500):
                thread.terminate()
                thread.wait(300)
            for signal_name in (
                "mic_ready",
                "mic_error",
                "stream_warning",
                "pitch",
                "unvoiced",
                "level",
            ):
                try:
                    getattr(thread, signal_name).disconnect()
                except (RuntimeError, TypeError):
                    pass
            thread.deleteLater()
        self.live_preview = None
        self.canvas.set_live_preview(None)
        self._set_mic_meter(0.0)
        self.mic_status_label.setText("Mic: off")
        self.mic_status_label.setToolTip("")
        self._set_mic_button_checked(False)

    @Slot()
    def _on_mic_ready(self) -> None:
        self.mic_status_label.setText("Mic: live")
        self.mic_status_label.setToolTip(
            f"{self._active_mic_label} is open and tracking pitch."
        )

    @Slot(str)
    def _on_stream_warning(self, message: str) -> None:
        # Stream status flags (dropouts, overruns, device issues) are logged by
        # the worker and surfaced in the status bar for visibility.
        self._set_worker_status(message)
        self.mic_status_label.setToolTip(message)

    @Slot(float)
    def _on_mic_level(self, level: float) -> None:
        self._set_mic_meter(level)

    @Slot(str)
    def _on_mic_error(self, message: str) -> None:
        self._set_mic_meter(0.0)
        self.mic_status_label.setText("Mic: unavailable")
        self.mic_status_label.setToolTip(message)
        self._set_worker_status(message)
        self._set_mic_button_checked(False)

    @Slot(float, float)
    def _on_mic_pitch(self, midi: float, confidence: float) -> None:
        self.live_preview = (midi, confidence)
        if not self.audio.is_playing:
            return
        now = self.audio.position_seconds
        # Store raw song time; the latency offset is applied when scoring and
        # drawing so moving the slider shifts the whole live trace at once.
        self.live_history.append((now, midi, confidence))
        if not self.target_points and not self.target_notes:
            return
        adjusted_time = now - self.offset_ms / 1000.0
        target = self._target_at(adjusted_time)
        if target is not None:
            self.score_samples.append((now, pitch_class_score(target[1], midi)))

    @Slot()
    def _on_mic_unvoiced(self) -> None:
        self.live_preview = None

    # -- lookups / readouts ----------------------------------------------
    def _target_at(self, seconds: float) -> tuple[float, float, float] | None:
        if self.target_notes:
            index = bisect.bisect_right(self.target_note_starts, seconds) - 1
            best_note: dict | None = None
            for candidate_index in (index - 1, index, index + 1):
                if 0 <= candidate_index < len(self.target_notes):
                    note = self.target_notes[candidate_index]
                    if (
                        note["start_time"] - TARGET_EDGE_TOLERANCE
                        <= seconds
                        <= note["end_time"] + TARGET_EDGE_TOLERANCE
                    ):
                        if best_note is None or note["start_time"] > best_note["start_time"]:
                            best_note = note
            if best_note is not None:
                return (
                    float(seconds),
                    float(best_note["midi_note"]),
                    float(best_note.get("confidence", 1.0)),
                )
            return None
        if not self.target_times:
            return None
        index = bisect.bisect_left(self.target_times, seconds)
        best: tuple[float, tuple[float, float, float]] | None = None
        for candidate_index in (index - 1, index):
            if 0 <= candidate_index < len(self.target_points):
                point = self.target_points[candidate_index]
                delta = abs(point[0] - seconds)
                if delta <= TARGET_MATCH_WINDOW and (best is None or delta < best[0]):
                    best = (delta, point)
        return best[1] if best is not None else None

    def _rolling_accuracy(self, playhead: float) -> float | None:
        cutoff = playhead - SCORE_WINDOW_SECONDS
        values = [score for t, score in self.score_samples if t >= cutoff]
        if not values:
            return None
        return 100.0 * sum(values) / len(values)

    def _set_label_text(self, label: QLabel, text: str) -> None:
        if label.text() != text:
            label.setText(text)

    def _update_readouts(self, force: bool = False) -> None:  # noqa: C901
        has_song = self.audio.has_song
        playhead = self.audio.position_seconds if has_song else 0.0
        playing = self.audio.is_playing and has_song
        offset_seconds = self.offset_ms / 1000.0
        lookup_time = playhead - offset_seconds if playing else playhead

        # Accuracy (rolling average over recent scored frames).
        accuracy = self._rolling_accuracy(playhead) if playing else None
        if accuracy is None:
            accuracy_text = "—"
            accuracy_color = "#8491a8"
        else:
            accuracy_text = f"{accuracy:.0f}%"
            if accuracy >= 80.0:
                accuracy_color = "#3ddc97"
            elif accuracy >= 55.0:
                accuracy_color = "#f5c451"
            else:
                accuracy_color = "#ff7b7b"
        if force or self.accuracy_value.text() != accuracy_text:
            self.accuracy_value.setText(accuracy_text)
        style = f"color: {accuracy_color};"
        if self.accuracy_value.styleSheet() != style:
            self.accuracy_value.setStyleSheet(style)

        target = self._target_at(lookup_time) if has_song else None
        live = self.live_preview
        target_text = f"Target: {midi_to_name(target[1])}" if target else "Target: —"
        if live:
            raw_midi = float(live[0])
            folded_midi = self.canvas.fold_live_midi(raw_midi, lookup_time)
            octave_shift = int(round((folded_midi - raw_midi) / 12.0))
            if octave_shift:
                sung_text = (
                    f"You: {midi_to_name(raw_midi)} → {midi_to_name(folded_midi)}"
                )
            else:
                sung_text = f"You: {midi_to_name(raw_midi)}"
        else:
            sung_text = "You: —"
        self._set_label_text(self.target_note_label, target_text)
        self._set_label_text(self.sung_note_label, sung_text)

        # Feedback sentence.
        if not has_song:
            feedback = "Add a song to begin"
        elif not self.target_points and not self.target_notes:
            feedback = "No pitched vocal to score"
        elif self.audio.finished:
            feedback = "Finished — press Play to sing again"
        elif not playing:
            feedback = "Paused"
        elif target is None:
            feedback = "Instrumental break — get ready"
        elif live is None:
            feedback = "Sing along — listening for your voice..."
        else:
            distance = pitch_class_distance(target[1], live[0])
            if distance <= SCORE_FULL_SEMITONES:
                feedback = "In tune — nice!"
            elif distance <= SCORE_PARTIAL_SEMITONES:
                feedback = "Close — fine-tune your pitch"
            else:
                feedback = "Off pitch — match the target line"
        self._set_label_text(self.feedback_label, feedback)

        # Time label.
        duration = self.audio.duration_seconds if has_song else 0.0
        time_text = f"{_format_time(playhead)} / {_format_time(duration)}"
        if force or time_text != self._last_time_text:
            self._last_time_text = time_text
            self.time_label.setText(time_text)

    # -- periodic UI refresh ---------------------------------------------
    @Slot()
    def _on_tick(self) -> None:
        has_song = self.audio.has_song
        playhead = self.audio.position_seconds if has_song else 0.0
        playing = self.audio.is_playing and has_song

        if has_song:
            self._sync_play_button()
        else:
            self._set_label_text(self.play_btn, "Play")

        if has_song and playing:
            self._track_playback_frame(playhead)

        # Keep live history bounded in time.
        cutoff = playhead - 12.0
        if self.live_history:
            while self.live_history and self.live_history[0][0] < cutoff:
                self.live_history.popleft()
        if self.score_samples:
            while self.score_samples and self.score_samples[0][0] < cutoff:
                self.score_samples.popleft()

        self.canvas.set_playhead(playhead)
        self.canvas.set_playing(playing)
        self.canvas.set_offset_seconds(self.offset_ms / 1000.0)
        self.canvas.set_live_preview(self.live_preview)
        self.canvas.update()
        self.lyrics_display.update_time(playhead)
        self._update_readouts()

        if (
            has_song
            and self.audio.finished
            and not self._completion_results_shown
            and not self._closing
        ):
            self._completion_results_shown = True
            self._sync_play_button()
            self._update_readouts(force=True)
            self._show_results_dialog()

    # -- shutdown --------------------------------------------------------
    def closeEvent(self, event) -> None:  # noqa: N802
        self._closing = True
        self.tick_timer.stop()
        self._close_results_dialog()

        thread = self.worker_thread
        if thread is not None and thread.isRunning():
            thread.cancel_event.set()
            if not thread.wait(3000):
                thread.terminate()
                thread.wait(1000)
        self.worker_thread = None

        self.stop_microphone()
        self.audio.shutdown()
        event.accept()


def main() -> None:
    app = QApplication(sys.argv)
    app.setApplicationName("Aphiola Torture Device")
    app.setStyle("Fusion")
    font = QFont()
    font.setPointSize(10)
    app.setFont(font)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
