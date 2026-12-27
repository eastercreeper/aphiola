"""Core media pipeline for the karaoke pitch coach.

Every song is cached per YouTube video ID under ``cache/<video_id>/``:

    source.wav        audio downloaded with yt-dlp and decoded with ffmpeg
    info.json         title / duration metadata
    vocals.wav        isolated lead vocal (ONNX MDX-Net model via audio-separator)
    instrumental.wav  isolated backing track
    pitch_target.json versioned target pitch frames + SingStar-style note blocks

Each stage checks for its cached output first, so re-running a song skips
downloading, separating and pitch tracking that already completed.  The ONNX
vocal separator automatically uses CUDA or DirectML when available and falls
back to CPU.
"""

from __future__ import annotations

import html
import http.cookiejar
import inspect
import json
import logging
import re
import shutil
import sys
import threading
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import parse_qs, urlparse

def _resolve_app_dir() -> Path:
    """Resolve the writable application directory.

    When frozen by PyInstaller, writable data (cache/, models/, config.json)
    must live next to the executable rather than inside the temporary
    ``sys._MEIPASS`` bundle directory, so downloads and credentials persist.
    During development the project root is the directory of this module.
    """
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


ROOT_DIR = _resolve_app_dir()
CACHE_DIR = ROOT_DIR / "cache"
MODELS_DIR = ROOT_DIR / "models"
CONFIG_PATH = ROOT_DIR / "config.json"

# ---------------------------------------------------------------------------
# Online UltraStar chart lookup
# ---------------------------------------------------------------------------

USDB_BASE_URL = "https://usdb.animux.de/index.php"
USDB_LOGIN_URL = f"{USDB_BASE_URL}?link=login"
USDB_GETLIST_URL = f"{USDB_BASE_URL}?link=getlist"
USDB_LIST_URL = f"{USDB_BASE_URL}?link=list"
GITHUB_CODE_SEARCH_URL = "https://api.github.com/search/code"
HTTP_USER_AGENT = "KaraokePitchCoach/1.0 (Windows/Linux desktop app)"
USDB_MAX_DETAIL_CHECKS = 30
USDB_ARTIST_DETAIL_LIMIT = 15
USDB_SEARCH_LIMIT = 50
USDB_MAX_QUERY_TAGS = 4

# ONNX MDX-Net model: small download (~64 MB), runs on onnxruntime with GPU
# providers when available and falls back to CPU automatically.
SEPARATION_MODEL = "UVR-MDX-NET-Inst_HQ_3.onnx"
# Conservative MDX parameters for DirectML hardware (e.g. AMD RDNA 4): a
# smaller segment and batch size keep VRAM use low and avoid allocation errors.
MDX_CONSERVATIVE_PARAMS = {
    "hop_length": 1024,
    "segment_size": 256,
    "overlap": 0.25,
    "batch_size": 1,
    "enable_denoise": False,
}

PITCH_SAMPLE_RATE = 22050
PITCH_HOP_LENGTH = 512
PITCH_FRAME_LENGTH = 2048
PITCH_FMIN_NOTE = "C2"
PITCH_FMAX_NOTE = "C7"
PITCH_VOICED_PROB = 0.25
PITCH_RMS_GATE = 0.002
PITCH_NOISE_FLOOR_PERCENTILE = 15.0
PITCH_NOISE_FLOOR_FACTOR = 2.5
PITCH_NOISE_FLOOR_MAX_PEAK_RATIO = 0.12
PITCH_MEDIAN_FRAMES = 5
PITCH_NOTE_TOLERANCE = 0.45
PITCH_GAP_BRIDGE_SECONDS = 0.060
PITCH_MIN_NOTE_SECONDS = 0.070
# Bump this when the pitch extraction algorithm changes so cached songs
# re-extract pitch from vocals.wav without re-downloading / re-separating.
PITCH_VERSION = 5

# SOME (Singing-Oriented MIDI Extractor) ONNX: note-level vocal transcription
# with automatic fallback to librosa.pyin when offline or unavailable.
SOME_MODEL_REPO = "kickvn/some-onnx"
SOME_MODEL_FILENAME = "some_0918_3spk_fixmel.onnx"
SOME_SAMPLE_RATE = 44100
SOME_CHUNK_MAX_SECONDS = 15.0
SOME_SILENCE_TOP_DB = 25
SOME_NOTE_TOLERANCE = 0.45
SOME_POINT_STEP_SECONDS = 0.05
SOME_PEAK_RMS_PERCENTILE = 95.0
SOME_RMS_FRAME_SECONDS = 0.05
SOME_CHUNK_RMS_RATIO = 0.08
SOME_CHUNK_RMS_FLOOR = 0.005
SOME_NOTE_RMS_RATIO = 0.07
SOME_MIN_NOTE_SECONDS = 0.09
SOME_PROVIDER_PRIORITY = (
    "CUDAExecutionProvider",
    "DmlExecutionProvider",
    "CPUExecutionProvider",
)

VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
URL_ID_RE = re.compile(
    r"(?:[?&]v=|youtu\.be/|/(?:shorts|embed|live|v)/)([A-Za-z0-9_-]{11})"
)

ProgressCallback = Callable[[str], None]


class PipelineError(RuntimeError):
    """Raised when a pipeline stage fails with a user-presentable message."""


class CancelledError(Exception):
    """Raised when the user closes the app while a job is in progress."""


# ---------------------------------------------------------------------------
# Compute device selection (ONNX Runtime execution providers)
# ---------------------------------------------------------------------------


def _available_onnx_providers() -> list[str]:
    """Return ONNX Runtime execution providers, or ``[]`` if unavailable."""
    try:
        import onnxruntime as ort

        return [str(p) for p in ort.get_available_providers()]
    except Exception:
        return []


def _select_execution_provider(providers: Optional[list[str]] = None) -> str:
    """Pick the best available execution provider for this platform.

    DirectML is preferred on Windows (AMD and NVIDIA GPUs via DirectML);
    CUDA is preferred on Linux; either GPU provider falls back to CPU.
    """
    available = list(providers) if providers is not None else _available_onnx_providers()
    if sys.platform == "win32":
        order = ("DmlExecutionProvider", "CUDAExecutionProvider")
    else:
        order = ("CUDAExecutionProvider", "DmlExecutionProvider")
    for candidate in order:
        if candidate in available:
            return candidate
    return "CPUExecutionProvider"


def select_onnx_providers(providers: Optional[list[str]] = None) -> list[str]:
    """Return the ONNX Runtime provider chain, always ending in CPU."""
    selected = _select_execution_provider(providers)
    if selected == "CPUExecutionProvider":
        return ["CPUExecutionProvider"]
    return [selected, "CPUExecutionProvider"]


def get_compute_device_label() -> str:
    """Human-readable compute device for the status bar."""
    selected = _select_execution_provider()
    if selected == "CUDAExecutionProvider":
        return "GPU (CUDA)"
    if selected == "DmlExecutionProvider":
        return "GPU (DirectML)"
    return "CPU"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def extract_video_id(url: str) -> str:
    """Extract the 11 character YouTube video ID from a URL or bare ID."""
    if not isinstance(url, str):
        raise ValueError("URL must be text")
    text = url.strip()
    if not text:
        raise ValueError("Empty URL")
    if VIDEO_ID_RE.fullmatch(text):
        return text

    candidate = ""
    try:
        parsed = urlparse(text if "://" in text else f"https://{text}")
        host = (parsed.hostname or "").lower()
        if host == "youtu.be" or host.endswith(".youtu.be"):
            candidate = parsed.path.lstrip("/").split("/")[0]
        elif "youtube.com" in host or "youtube-nocookie.com" in host:
            values = parse_qs(parsed.query).get("v")
            if values:
                candidate = values[0]
            else:
                parts = [part for part in parsed.path.split("/") if part]
                for marker in ("shorts", "embed", "live", "v"):
                    if len(parts) >= 2 and parts[0] == marker:
                        candidate = parts[1]
                        break
    except ValueError:
        candidate = ""

    if VIDEO_ID_RE.fullmatch(candidate):
        return candidate

    lowered = text.lower()
    if "youtube.com" in lowered or "youtu.be" in lowered:
        match = URL_ID_RE.search(text)
        if match:
            return match.group(1)

    raise ValueError(f"Not a recognized YouTube URL or video ID: {url.strip()!r}")


def find_ffmpeg() -> str:
    """Locate ffmpeg, preferring the binary bundled by imageio-ffmpeg."""
    try:
        import imageio_ffmpeg

        bundled = imageio_ffmpeg.get_ffmpeg_exe()
        if bundled and Path(bundled).is_file():
            return bundled
    except Exception:
        pass

    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg

    raise PipelineError(
        "ffmpeg was not found. Install the 'imageio-ffmpeg' package or add "
        "ffmpeg to PATH."
    )


def song_cache_dir(cache_dir: Optional[Path] = None) -> Path:
    """Root cache directory (contains one sub-directory per video ID)."""
    return Path(cache_dir) if cache_dir is not None else CACHE_DIR


def video_cache_dir(video_id: str, cache_dir: Optional[Path] = None) -> Path:
    return song_cache_dir(cache_dir) / video_id


def _emit(progress_cb: Optional[ProgressCallback], message: str,
          cancel_event: Optional[threading.Event]) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise CancelledError()
    if progress_cb is not None:
        progress_cb(message)


def _check_cancel(cancel_event: Optional[threading.Event]) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise CancelledError()


def _write_json_atomic(path: Path, payload: object) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))
    tmp_path.replace(path)


def _read_json(path: Path) -> Optional[object]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def _is_valid_wav(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 1024


# ---------------------------------------------------------------------------
# Local configuration (config.json; git-ignored)
# ---------------------------------------------------------------------------


def load_config() -> dict:
    """Load ``config.json`` from the app directory, returning ``{}`` if absent."""
    data = _read_json(CONFIG_PATH)
    return dict(data) if isinstance(data, dict) else {}


def save_config(config: dict) -> None:
    """Persist configuration (including optional USDB credentials) atomically."""
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(CONFIG_PATH, dict(config))


# ---------------------------------------------------------------------------
# UltraStar .txt charts: validation, parsing, USDB + GitHub lookup
# ---------------------------------------------------------------------------


def _normalise_chart_text(text: str) -> str:
    """Normalise line endings and remove a leading UTF-8 BOM."""
    text = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    if text.startswith("\ufeff"):
        text = text[1:]
    return text


def _looks_like_ultrastar_chart(text: str) -> bool:
    """Require a ``#BPM:`` header and at least one pitched note line."""
    text = _normalise_chart_text(text)
    if not re.search(r"(?im)^\s*#BPM\s*:", text):
        return False
    return bool(re.search(r"(?m)^\s*[:*]\s+\S+", text))


def _unescape_chart_text(text: str) -> str:
    # HTML entities (notably &gt; / &lt; / &amp;) and escaped newlines that
    # sometimes appear in embedded chart blocks.
    text = html.unescape(str(text or ""))
    text = text.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\r", "\n")
    return _normalise_chart_text(text)


def _extract_chart_from_html_document(html_text: str) -> Optional[str]:
    """Pull raw UltraStar chart text from a page's textarea or song block."""
    if not html_text:
        return None

    # 1) Explicit <textarea> blocks (USDB's gettxt page and some detail pages).
    for match in re.finditer(
        r"<textarea\b[^>]*>(.*?)</textarea>", html_text, re.I | re.S
    ):
        candidate = _unescape_chart_text(match.group(1))
        if _looks_like_ultrastar_chart(candidate):
            return candidate

    # 2) A plain or HTML-wrapped song text block containing the chart.
    decoded = html.unescape(html_text)
    decoded = re.sub(r"<\s*br\s*/?\s*>", "\n", decoded, flags=re.I)
    decoded = re.sub(r"<\s*/\s*(?:p|div|li|tr|pre)\s*>", "\n", decoded, flags=re.I)
    plain = re.sub(r"<[^>]+>", "", decoded)
    plain = _normalise_chart_text(plain)
    if "#BPM" not in plain.upper():
        return None

    lines = plain.split("\n")
    note_like = re.compile(r"^\s*(?:[:*FRGP]|-)\b|^\s*(?:[:*]|[FRG])\s+")
    for index, line in enumerate(lines):
        if not re.match(r"^\s*#BPM\s*:", line, re.I):
            continue
        # Walk backwards to include nearby header tags such as #TITLE/#GAP.
        start = index
        while start > 0 and start > index - 30:
            previous = lines[start - 1].strip()
            if previous.startswith("#"):
                start -= 1
            else:
                break
        collected: list[str] = []
        seen_note = False
        for candidate_line in lines[start:]:
            stripped = candidate_line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                collected.append(candidate_line.rstrip())
                continue
            if stripped == "E":
                collected.append("E")
                break
            if note_like.match(candidate_line):
                seen_note = True
                collected.append(candidate_line.rstrip())
                continue
            # Ignore markup/noise after a chart block; stop once notes started.
            if seen_note and len(collected) > 12:
                break
        if seen_note:
            candidate = _normalise_chart_text("\n".join(collected))
            if _looks_like_ultrastar_chart(candidate):
                return candidate
    return None


_USDB_BRACKET_RE = re.compile(r"【([^】]+)】|\[([^\]\[]+)\]|［([^］]+)］")
_USDB_GENERIC_BRACKET_VALUES = {
    "mv", "m/v", "pv", "p/v", "official", "official video", "official music video",
    "music video", "video", "lyrics", "lyric", "audio", "official audio", "hd",
    "4k", "full", "full ver", "full version", "short ver", "short version",
    "english subs", "english sub", "eng sub", "eng subs", "japanese", "anime",
    "live", "cover", "remix", "topic", "vevo", "official channel",
    "official artist channel", "youtube", "youtube music", "trailer", "teaser",
}
_USDB_GENERIC_TAGS = {
    "music", "anime", "japanese", "j-pop", "jpop", "j rock", "j-rock", "pop",
    "rock", "vocaloid", "official", "video", "mv", "pv", "lyrics", "lyric",
    "audio", "cover", "song", "singer", "utaite", "japan", "jp", "sub", "subs",
    "subtitle", "subtitles", "hd", "4k", "new", "2020", "2021", "2022", "2023",
    "2024", "2025", "2026", "youtube", "topic", "vevo", "music video",
}


def _usdb_log(message: str) -> None:
    """Print a clear, greppable ``[USDB]`` diagnostic log line."""
    try:
        print(f"[USDB] {message}", flush=True)
    except Exception:
        pass


def _clean_usdb_metadata_text(value: object) -> str:
    """Clean a yt-dlp metadata string (strip Topic/Official suffixes)."""
    if value is None:
        return ""
    text = html.unescape(str(value)).replace("\u3000", " ")
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return ""
    # Auto-generated YouTube artist channels end in " - Topic".
    text = re.sub(r"\s*[-–—]\s*Topic\s*$", "", text, flags=re.I)
    # Channel/uploader suffixes such as "Official", "Official Video",
    # "Official Artist Channel", "AdoVEVO".
    text = re.sub(
        r"\s*(?:[-–—]\s*)?Official(?:\s+Artist)?(?:\s+YouTube)?"
        r"(?:\s+(?:Channel|Video|Music\s+Video|Audio))?\s*$",
        "",
        text,
        flags=re.I,
    )
    text = re.sub(r"\s*[-–—]?\s*VEVO\s*$", "", text, flags=re.I)
    text = re.sub(r"\s+", " ", text).strip(" -–—|:：/")
    return text.strip()


def _usdb_bracket_segments(text: str) -> list[str]:
    if not text:
        return []
    return [
        next(group for group in match.groups() if group is not None)
        for match in _USDB_BRACKET_RE.finditer(str(text))
    ]


def _usdb_is_generic_bracket_content(content: str) -> bool:
    cleaned = _clean_usdb_metadata_text(content)
    if not cleaned:
        return True
    low = cleaned.casefold()
    if low in _USDB_GENERIC_BRACKET_VALUES:
        return True
    if re.fullmatch(r"[\W\d_]+", cleaned):
        return True
    if re.search(
        r"(?:\b(?:official\s+)?(?:music\s+)?video\b|\bm/?v\b|\bp/?v\b|"
        r"\blyrics?\b|\bofficial\s+audio\b|\bfull\s+ver(?:sion)?\b|"
        r"\bshort\s+ver(?:sion)?\b|\b(?:eng(?:lish)?\s+)?subs?\b|"
        r"\bhd\b|\b4k\b)",
        low,
    ):
        return True
    return False


def _split_artist_names(value: str) -> list[str]:
    cleaned = _clean_usdb_metadata_text(value)
    if not cleaned:
        return []
    parts = re.split(
        r"\s*(?:&|,|、|×|\+|\bfeat\.?\b|\bft\.?\b|\band\b)\s*",
        cleaned,
        flags=re.I,
    )
    return [part.strip() for part in parts if part.strip()]


def _usdb_collect_artists(info: dict) -> list[str]:
    """Collect artist names from brackets, explicit fields and uploader."""
    artists: list[str] = []
    seen: set[str] = set()

    def add(name: str) -> None:
        cleaned = _clean_usdb_metadata_text(name)
        if not cleaned or len(cleaned) > 80:
            return
        low = cleaned.casefold()
        if low in ("youtube", "topic", "vevo", "official", "unknown", "various artists"):
            return
        if low not in seen:
            seen.add(low)
            artists.append(cleaned)

    # Artists in brackets: 【Ado】うっせぇわ or [Ado] Usseewa.
    for field in ("title", "alt_title", "track"):
        for segment in _usdb_bracket_segments(str(info.get(field) or "")):
            if _usdb_is_generic_bracket_content(segment):
                continue
            for part in _split_artist_names(segment):
                if not _usdb_is_generic_bracket_content(part):
                    add(part)

    explicit_values: list[object] = []
    for key in ("artist", "creator", "uploader", "album_artist", "channel"):
        value = info.get(key)
        if isinstance(value, (list, tuple)):
            explicit_values.extend(value)
        elif value:
            explicit_values.append(value)
    artists_value = info.get("artists")
    if isinstance(artists_value, (list, tuple)):
        explicit_values.extend(artists_value)

    for value in explicit_values:
        for part in _split_artist_names(str(value)):
            add(part)
    return artists


def _usdb_strip_artist_prefix(title: str, artists: list[str]) -> str:
    text = str(title or "").strip()
    if not text:
        return ""
    for artist in artists:
        if not artist:
            continue
        if text.casefold().startswith(artist.casefold()):
            rest = text[len(artist):]
            match = re.match(r"^\s*[-–—:|：/]\s*(.+)$", rest)
            if match:
                return match.group(1).strip()
        # Remove a standalone leading artist token surrounded by spaces.
        pattern = rf"^{re.escape(artist)}\s+(.+)$"
        match = re.match(pattern, text, flags=re.I)
        if match and len(artist) >= 2:
            return match.group(1).strip()
    return text


def _usdb_clean_youtube_title(value: object, artists: list[str]) -> str:
    """Remove artist/video decorations from a YouTube title for search."""
    if value is None:
        return ""
    text = html.unescape(str(value)).replace("\u3000", " ")
    artist_keys = {artist.casefold() for artist in artists}

    def replace_bracket(match: re.Match) -> str:
        content = next(group for group in match.groups() if group is not None)
        if _usdb_is_generic_bracket_content(content):
            return " "
        for part in _split_artist_names(content):
            if part.casefold() in artist_keys:
                return " "
        return match.group(0)

    text = _USDB_BRACKET_RE.sub(replace_bracket, text)
    text = re.sub(
        r"\(([^)]{1,80})\)",
        lambda m: " "
        if _usdb_is_generic_bracket_content(m.group(1))
        or any(
            part.casefold() in artist_keys
            for part in _split_artist_names(m.group(1))
        )
        else m.group(0),
        text,
    )
    text = _clean_usdb_metadata_text(text)
    text = _usdb_strip_artist_prefix(text, artists)
    text = re.sub(r"^[\s\-–—|:：/]+|[\s\-–—|:：/]+$", "", text).strip()
    return text


def _usdb_select_romaji_tags(info: dict, artists: list[str]) -> list[str]:
    raw = info.get("tags")
    if raw is None:
        return []
    if isinstance(raw, str):
        tags: list[object] = re.split(r"[,;]", raw)
    elif isinstance(raw, (list, tuple)):
        tags = list(raw)
    else:
        return []
    artist_keys = {artist.casefold() for artist in artists}
    selected: list[str] = []
    seen: set[str] = set()
    for tag in tags:
        cleaned = _clean_usdb_metadata_text(tag)
        if not cleaned or len(cleaned) < 2 or len(cleaned) > 60:
            continue
        # English/Romaji tags contain Latin letters (ignore pure Japanese tags).
        if not re.search(r"[A-Za-z]", cleaned):
            continue
        low = cleaned.casefold()
        if low in artist_keys or low in _USDB_GENERIC_TAGS or low in seen:
            continue
        if re.fullmatch(r"[\d\s._-]+", cleaned):
            continue
        if re.search(r"https?://|www\.", low):
            continue
        seen.add(low)
        selected.append(cleaned)
        if len(selected) >= USDB_MAX_QUERY_TAGS:
            break
    return selected


def build_usdb_search_queries(
    info: Optional[dict], video_id: str = ""
) -> list[dict]:
    """Build ordered USDB search queries from yt-dlp ``info.json`` metadata.

    Priority:
      a) cleaned ``track`` + ``artist``
      b) cleaned ``alt_title`` or English/Romaji ``tags``
      c) artist-only search (``interpret`` only, title empty)
      d) cleaned YouTube ``title``
    """
    info = info if isinstance(info, dict) else {}
    queries: list[dict] = []
    seen: set[tuple[str, str]] = set()

    def add(interpret: str, title: str, label: str) -> None:
        interpret = re.sub(r"\s+", " ", str(interpret or "")).strip()
        title = re.sub(r"\s+", " ", str(title or "")).strip()
        if not interpret and not title:
            return
        key = (interpret.casefold(), title.casefold())
        if key in seen:
            return
        seen.add(key)
        queries.append(
            {"interpret": interpret, "title": title, "label": label}
        )

    artists = _usdb_collect_artists(info)
    primary_artist = artists[0] if artists else ""
    yt_title = _clean_usdb_metadata_text(info.get("title"))
    clean_title = _usdb_clean_youtube_title(info.get("title"), artists)
    alt_title = _usdb_clean_youtube_title(info.get("alt_title"), artists)
    track = _clean_usdb_metadata_text(info.get("track"))
    if track:
        track = _usdb_strip_artist_prefix(track, artists)
    else:
        track = clean_title

    # a) Cleaned track + artist.
    if primary_artist and track:
        add(primary_artist, track, "track+artist")
    elif track:
        add("", track, "track")

    # b) Cleaned alt_title or English/Romaji tags.
    if alt_title:
        add(primary_artist, alt_title, "alt_title")
    for tag in _usdb_select_romaji_tags(info, artists):
        add(primary_artist, tag, f"tag:{tag}")

    # c) Artist-only search returns all songs by the artist even when the
    # YouTube title is Japanese and USDB stores the Romaji title.
    for artist in artists[:3]:
        add(artist, "", "artist-only")

    # d) Cleaned YouTube title.
    if clean_title:
        add("", clean_title, "youtube-title")

    if not queries and video_id:
        add("", str(video_id), "video-id")
    return queries


def _detail_matches_video_id(page_text: str, video_id: str) -> bool:
    """Check whether a USDB detail page references the YouTube video ID."""
    if not page_text or not video_id:
        return False
    vid = str(video_id).strip()
    if not vid:
        return False
    escaped = re.escape(vid)
    boundary = r"(?![A-Za-z0-9_-])"
    text = html.unescape(str(page_text))
    patterns = (
        # UltraStar #VIDEO: / #YOUTUBE: tags.
        rf"#(?:VIDEO|YOUTUBE)\s*:\s*[^\r\n<]*?{escaped}{boundary}",
        # Embedded player URLs: youtube.com/embed/ID, youtube.com/v/ID,
        # youtu.be/ID, youtube.com/watch?v=ID.
        rf"youtube(?:-nocookie)?\.com/(?:embed/|v/|shorts/){escaped}{boundary}",
        rf"youtu\.be/{escaped}{boundary}",
        rf"youtube\.com/watch\?[^\"'\s<>]*\bv={escaped}{boundary}",
        # Raw mention anywhere in the page (e.g. textarea / escaped script).
        rf"(?<![A-Za-z0-9_-]){escaped}{boundary}",
    )
    for pattern in patterns:
        if re.search(pattern, text, re.I):
            return True
    return False


def _normalise_usdb_compare_text(value: object) -> str:
    text = html.unescape(str(value or "")).replace("\u3000", " ")
    text = re.sub(r"\s+", " ", text).strip().casefold()
    return text


def _extract_usdb_candidates(
    page_html: str, interpret: str = "", title: str = ""
) -> list[dict]:
    """Return search candidates ordered by likely relevance.

    USDB's list page embeds one ``<tr data-songid="...">`` row per result
    with artist/title columns.  The search is often fuzzy (e.g. searching
    ``interpret=Ado`` also returns Madonna/Amadou rows), so exact artist/title
    matches are prioritised before the detail-page budget is spent.  Pages
    that only contain detail anchors degrade to the old ID extraction.
    """
    candidates: list[dict] = []
    seen: set[str] = set()

    def add(song_id: str, artist: str = "", song_title: str = "") -> None:
        song_id = str(song_id or "").strip()
        if not song_id or song_id in seen:
            return
        seen.add(song_id)
        candidates.append(
            {
                "id": song_id,
                "artist": artist,
                "title": song_title,
                "index": len(candidates),
            }
        )

    row_pattern = re.compile(
        r"<tr\b[^>]*\bdata-songid\s*=\s*[\"']?(\d+)[\"']?[^>]*>(.*?)</tr>",
        re.I | re.S,
    )
    for match in row_pattern.finditer(page_html):
        song_id, row_html = match.group(1), match.group(2)
        cells = [
            re.sub(
                r"\s+",
                " ",
                html.unescape(re.sub(r"<[^>]+>", " ", cell)),
            ).strip()
            for cell in re.findall(
                r"<td\b[^>]*>(.*?)</td>", row_html, re.I | re.S
            )
        ]
        artist = cells[2] if len(cells) > 3 else ""
        song_title = cells[3] if len(cells) > 3 else ""
        add(song_id, artist, song_title)

    for song_id in _extract_usdb_detail_ids(page_html):
        add(song_id)

    q_artist = _normalise_usdb_compare_text(interpret)
    q_title = _normalise_usdb_compare_text(title)

    def relevance(candidate: dict) -> int:
        artist = _normalise_usdb_compare_text(candidate.get("artist"))
        cand_title = _normalise_usdb_compare_text(candidate.get("title"))
        artist_exact = bool(q_artist and artist and artist == q_artist)
        artist_partial = bool(q_artist and artist and q_artist in artist)
        title_exact = bool(q_title and cand_title and cand_title == q_title)
        title_partial = bool(
            q_title
            and cand_title
            and (q_title in cand_title or cand_title in q_title)
        )
        if q_artist and q_title:
            if artist_exact and title_exact:
                return 0
            if title_exact:
                return 1
            if title_partial and artist_exact:
                return 2
            if artist_exact:
                return 3
            if title_partial:
                return 4
            if artist_partial:
                return 5
            return 6
        if q_artist:
            if artist_exact:
                return 0
            if artist_partial:
                return 1
            return 2
        if q_title:
            if title_exact:
                return 0
            if title_partial:
                return 1
            return 2
        return 0

    indexed = list(enumerate(candidates))
    indexed.sort(key=lambda pair: (relevance(pair[1]), pair[0]))
    for new_index, (_, candidate) in enumerate(indexed):
        candidate["index"] = new_index
    return [candidate for _, candidate in indexed]


def _extract_usdb_detail_ids(page_html: str) -> list[str]:
    """Return song IDs referenced by a USDB list/search page, in order."""
    ids: list[str] = []
    seen: set[str] = set()

    def add(value: str) -> None:
        value = str(value)
        if value and value not in seen:
            seen.add(value)
            ids.append(value)

    patterns = (
        r"(?:[?&](?:amp;)?id=|[?&]id=)(\d+)[^\"'\s<>]*link=detail",
        r"link=detail(?:&amp;|&|%26|%3F)id=(\d+)",
        r"link=detail&id=(\d+)",
        r"data-songid=[\"']?(\d+)",
        r"show_detail\(\s*[\"']?(\d+)",
        r"addToList\(\s*[\"'](\d+)",
    )
    for pattern in patterns:
        for match in re.finditer(pattern, page_html, re.I):
            add(match.group(1))
    return ids


def _save_chart_text(
    video_id: str,
    chart_text: str,
    cache_dir: Optional[Path] = None,
    source: Optional[str] = None,
) -> Path:
    """Atomically write validated chart text to ``cache/<id>/chart.txt``."""
    vdir = video_cache_dir(video_id, cache_dir)
    vdir.mkdir(parents=True, exist_ok=True)
    chart_path = vdir / "chart.txt"
    tmp_path = chart_path.with_suffix(".txt.tmp")
    cleaned = _normalise_chart_text(chart_text).strip() + "\n"
    tmp_path.write_text(cleaned, encoding="utf-8")
    tmp_path.replace(chart_path)
    if source:
        try:
            _write_json_atomic(vdir / "chart_source.json", {"source": source})
        except OSError:
            pass
    return chart_path


def _make_usdb_opener() -> urllib.request.OpenerDirector:
    jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
    opener.addheaders = [  # type: ignore[attr-defined]
        ("User-Agent", HTTP_USER_AGENT),
        ("Accept-Language", "en-US,en;q=0.8,de;q=0.6"),
    ]
    return opener


def _http_read(
    opener: object,
    url: str,
    timeout: float,
    data: Optional[dict] = None,
) -> str:
    body = None
    headers = {"User-Agent": HTTP_USER_AGENT}
    if data is not None:
        body = urllib.parse.urlencode(data).encode("utf-8")
        headers["Content-Type"] = "application/x-www-form-urlencoded"
    request = urllib.request.Request(url, data=body, headers=headers)
    response = opener.open(request, timeout=timeout)  # type: ignore[attr-defined]
    try:
        raw = response.read()
    finally:
        close = getattr(response, "close", None)
        if callable(close):
            close()
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    return str(raw)


def _usdb_requires_login(page_text: str) -> bool:
    lowered = str(page_text or "").lower()
    markers = (
        "you are not logged in",
        "not logged in",
        "login failed",
        "login fehlgeschlagen",
        "falsches passwort",
        "passwort falsch",
        "benutzername oder passwort",
        "ungueltiger benutzername",
        "ungültiger benutzername",
    )
    return any(marker in lowered for marker in markers)


def _usdb_chart_via_gettxt(
    opener: object, detail_html: str, song_id: str, timeout: float
) -> Optional[str]:
    """Fallback: download the chart from USDB's gettxt endpoint."""
    match = re.search(
        r"""(?:href|action)=["']([^"']*link=gettxt[^"']*)["']""",
        detail_html,
        re.I,
    )
    if match:
        link = urllib.parse.urljoin(USDB_BASE_URL, html.unescape(match.group(1)))
    else:
        link = f"{USDB_BASE_URL}?link=gettxt&id={song_id}"
    link = html.unescape(link)
    try:
        page = _http_read(opener, link, timeout, data={"wd": "1"})
    except Exception:
        return None
    candidate = _extract_chart_from_html_document(page)
    if candidate and _looks_like_ultrastar_chart(candidate):
        return candidate
    plain = _unescape_chart_text(page)
    if _looks_like_ultrastar_chart(plain):
        return plain
    return None


def fetch_usdb_chart(
    video_id: str,
    username: str,
    password: str,
    timeout: float = 8,
    cache_dir: Optional[Path] = None,
    info: Optional[dict] = None,
) -> Optional[Path]:
    """Look up a synced UltraStar chart on USDB for a YouTube video ID.

    Uses multi-query search candidates built from yt-dlp ``info.json``
    (track+artist, alt_title/Romaji tags, artist-only, cleaned title),
    checks candidate detail pages for the video ID (``#VIDEO:``/``#YOUTUBE:``
    tag or YouTube embed URL), extracts the chart and saves it to
    ``cache/<video_id>/chart.txt``. Returns the cache path on success or
    ``None`` on any failure without raising.
    """
    if not video_id:
        _usdb_log("Skipped: missing video ID")
        return None
    if not username or not password:
        _usdb_log("Skipped: missing USDB username/password")
        return None

    try:
        timeout = float(timeout)
        if info is None:
            info_path = video_cache_dir(video_id, cache_dir) / "info.json"
            loaded = _read_json(info_path)
            info = loaded if isinstance(loaded, dict) else {}
        elif not isinstance(info, dict):
            info = {}

        queries = build_usdb_search_queries(info, video_id)
        _usdb_log(
            f"Starting lookup for video {video_id} with {len(queries)} "
            f"search quer{'y' if len(queries) == 1 else 'ies'}"
        )
        _usdb_log(f"Login attempt as '{username}'...")
        opener = _make_usdb_opener()
        try:
            login_page = _http_read(
                opener,
                USDB_LOGIN_URL,
                timeout,
                data={"user": username, "pass": password, "login": "Login"},
            )
        except Exception as exc:
            _usdb_log(f"Login failed: {exc}")
            return None
        if _usdb_requires_login(login_page):
            _usdb_log("Login failed (check username/password)")
            return None
        _usdb_log("Login successful")

        checked_ids: set[str] = set()
        total_candidates = 0
        queries_tried = 0

        for query_index, query in enumerate(queries, 1):
            interpret = query.get("interpret", "")
            title = query.get("title", "")
            label = query.get("label", "query")
            queries_tried += 1
            payload = {
                "interpret": interpret,
                "title": title,
                "edition": "",
                "language": "",
                "genre": "",
                "details": "1",
                "order": "rating",
                "ud": "desc",
                "limit": str(USDB_SEARCH_LIMIT),
                "start": "0",
            }
            try:
                page = _http_read(opener, USDB_LIST_URL, timeout, data=payload)
            except Exception as exc:
                _usdb_log(
                    f"Query {query_index}/{len(queries)} [{label}] "
                    f"interpret={interpret!r} title={title!r} failed: {exc}"
                )
                continue
            if _usdb_requires_login(page):
                _usdb_log("Login session rejected during search")
                return None

            candidates = _extract_usdb_candidates(page, interpret, title)
            total_candidates += len(candidates)
            new_ids = [
                candidate["id"]
                for candidate in candidates
                if candidate["id"] not in checked_ids
            ]
            _usdb_log(
                f"Query {query_index}/{len(queries)} [{label}] "
                f"interpret={interpret!r} title={title!r} -> "
                f"{len(candidates)} candidate(s), {len(new_ids)} new"
            )

            # A search result page normally only lists IDs, but tolerate a
            # page that already embeds the raw chart for the requested video.
            direct = _extract_chart_from_html_document(page)
            if direct and _detail_matches_video_id(page, video_id):
                if _looks_like_ultrastar_chart(direct):
                    saved = _save_chart_text(
                        video_id, direct, cache_dir, "usdb_chart"
                    )
                    _usdb_log(
                        f"Matched video {video_id} on search page -> saved {saved}"
                    )
                    return saved

            detail_limit = (
                USDB_ARTIST_DETAIL_LIMIT
                if label == "artist-only"
                else USDB_MAX_DETAIL_CHECKS
            )
            if len(new_ids) > detail_limit:
                _usdb_log(
                    f"  Limiting detail checks to {detail_limit} of "
                    f"{len(new_ids)} new candidate(s)"
                )
            for song_id in new_ids[:detail_limit]:
                checked_ids.add(song_id)
                detail_url = f"{USDB_BASE_URL}?link=detail&id={song_id}"
                try:
                    detail_html = _http_read(opener, detail_url, timeout)
                except Exception as exc:
                    _usdb_log(f"  Detail song ID {song_id} failed: {exc}")
                    continue
                if _usdb_requires_login(detail_html):
                    _usdb_log("Login session rejected on detail page")
                    return None
                if not _detail_matches_video_id(detail_html, video_id):
                    continue
                _usdb_log(
                    f"  Matched video ID {video_id} on song ID {song_id}"
                )
                chart_text = _extract_chart_from_html_document(detail_html)
                if chart_text is None:
                    chart_text = _usdb_chart_via_gettxt(
                        opener, detail_html, song_id, timeout
                    )
                if not chart_text or not _looks_like_ultrastar_chart(chart_text):
                    _usdb_log(
                        f"  Detail song ID {song_id} matched but no valid "
                        "UltraStar chart text was found"
                    )
                    continue
                saved = _save_chart_text(
                    video_id, chart_text, cache_dir, "usdb_chart"
                )
                _usdb_log(
                    f"Matched song ID {song_id} for video {video_id}; "
                    f"saved chart to {saved}"
                )
                _usdb_log(
                    f"Done: queries tried={queries_tried}, "
                    f"candidates checked={len(checked_ids)}, "
                    f"total results={total_candidates}, matched song ID={song_id}"
                )
                return saved

        _usdb_log(
            f"No match for video {video_id}: queries tried={queries_tried}, "
            f"candidates checked={len(checked_ids)}, "
            f"total results={total_candidates}"
        )
        return None
    except Exception as exc:
        _usdb_log(f"Lookup error: {exc}")
        return None


def _github_html_to_raw_url(html_url: str) -> str:
    """Convert a github.com blob URL into a raw.githubusercontent.com URL."""
    html_url = str(html_url or "").strip()
    if not html_url:
        return ""
    parsed = urlparse(html_url)
    host = (parsed.hostname or "").lower()
    parts = [part for part in parsed.path.split("/") if part]
    if host in ("github.com", "www.github.com"):
        if len(parts) >= 5 and parts[2] in ("blob", "raw"):
            owner, repo, _, ref = parts[0], parts[1], parts[2], parts[3]
            remainder = "/".join(parts[4:])
            return f"https://raw.githubusercontent.com/{owner}/{repo}/{ref}/{remainder}"
        if len(parts) >= 4 and parts[2] == "refs":
            pass
    if host == "raw.githubusercontent.com":
        return html_url
    # Generic fallback for the common GitHub blob URL shape.
    converted = html_url.replace("github.com", "raw.githubusercontent.com")
    converted = converted.replace("/blob/", "/")
    return converted


def _urlopen_read(url: str, timeout: float, headers: Optional[dict] = None) -> str:
    request = urllib.request.Request(
        url,
        headers=headers or {"User-Agent": HTTP_USER_AGENT},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read()
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    return str(raw)


def fetch_github_chart(
    video_id: str,
    timeout: float = 5,
    cache_dir: Optional[Path] = None,
) -> Optional[Path]:
    """Search GitHub for a committed UltraStar ``.txt`` chart with *video_id*.

    Saves the first verified result to ``cache/<video_id>/chart.txt``. Returns
    ``None`` gracefully on HTTP 401/403 rate limits or any network/parse error.
    """
    try:
        if not video_id:
            return None
        timeout = float(timeout)
        query = f'"{video_id}" "#BPM:" extension:txt'
        search_url = (
            f"{GITHUB_CODE_SEARCH_URL}?q={urllib.parse.quote(query)}"
        )
        headers = {
            "User-Agent": HTTP_USER_AGENT,
            "Accept": "application/vnd.github+json",
        }
        try:
            payload_text = _urlopen_read(search_url, timeout, headers=headers)
        except Exception as exc:
            # HTTP 401/403 (authentication required / rate limited) and any
            # network failure simply disable the GitHub fallback.
            status = getattr(exc, "code", None)
            if status in (401, 403):
                return None
            return None
        try:
            payload = json.loads(payload_text)
        except ValueError:
            return None
        items = payload.get("items") if isinstance(payload, dict) else None
        if not isinstance(items, list):
            return None
        for item in items[:10]:
            if not isinstance(item, dict):
                continue
            html_url = item.get("html_url") or item.get("url") or ""
            raw_url = _github_html_to_raw_url(str(html_url))
            if not raw_url:
                continue
            try:
                chart_text = _urlopen_read(
                    raw_url,
                    timeout,
                    headers={"User-Agent": HTTP_USER_AGENT},
                )
            except Exception:
                continue
            if _looks_like_ultrastar_chart(chart_text):
                return _save_chart_text(video_id, chart_text, cache_dir, "github_chart")
        return None
    except Exception:
        return None


def parse_ultrastar_txt(path: Path) -> list[dict]:
    """Parse an UltraStar ``.txt`` chart into pitch-target note blocks.

    Supports ``#BPM``, ``#GAP`` and ``#RELATIVE`` headers, decimal commas,
    normal/golden/freestyle notes (``:``, ``*``, ``F``), duet voice markers and
    ``-`` line breaks. Returns note dicts with ``start_time``, ``end_time``,
    ``midi_note``, ``lyric`` and ``is_golden``.
    """
    notes = _parse_ultrastar_txt_impl(path, include_lines=False)
    return [
        {
            "start_time": note["start_time"],
            "end_time": note["end_time"],
            "midi_note": note["midi_note"],
            "lyric": note["lyric"],
            "is_golden": note["is_golden"],
        }
        for note in notes
    ]


def _parse_ultrastar_txt_impl(path: Path, include_lines: bool = False) -> list[dict]:
    chart_path = Path(path)
    try:
        text = chart_path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        text = chart_path.read_text(encoding="cp1252", errors="replace")
    except OSError:
        return []
    text = _normalise_chart_text(text)

    bpm = 0.0
    gap_ms = 0.0
    relative = False
    rel_offsets = {0: 0.0, 1: 0.0}
    line_indices = {0: 0, 1: 0}
    current_track = 0
    notes: list[dict] = []

    note_re = re.compile(
        r"^[ \t]*(-?\d+(?:[.,]\d+)?)[ \t]+"
        r"(\d+(?:[.,]\d+)?)[ \t]+"
        r"(-?\d+(?:[.,]\d+)?)"
        r"(?:[ \t](.*))?$"
    )

    for raw_line in text.split("\n"):
        line = raw_line.rstrip()
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            if ":" not in stripped:
                continue
            key, value = stripped[1:].split(":", 1)
            key = key.strip().upper()
            value = value.strip()
            if key == "BPM":
                try:
                    bpm = float(value.replace(",", "."))
                except ValueError:
                    bpm = 0.0
            elif key == "GAP":
                try:
                    gap_ms = float(value.replace(",", "."))
                except ValueError:
                    gap_ms = 0.0
            elif key == "RELATIVE":
                relative = value.strip().lower() in ("yes", "true", "1")
            continue
        if bpm <= 0:
            # Notes before a valid BPM header cannot be timed; keep scanning.
            if stripped.startswith("E"):
                break
            continue
        first = stripped[0]
        if first == "E":
            break
        if first == "P" and len(stripped) >= 2 and stripped[1] in "12":
            current_track = 0 if stripped[1] == "1" else 1
            continue
        if first == "-":
            # In relative mode, "- <lineEndBeat> <nextLineOffset>" adds the
            # second value to the running beat offset (UltraStar USDX).
            if relative:
                tokens = stripped[1:].split()
                if tokens:
                    offset_token = tokens[1] if len(tokens) >= 2 else tokens[0]
                    try:
                        rel_offsets[current_track] += float(
                            offset_token.replace(",", ".")
                        )
                    except ValueError:
                        pass
            line_indices[current_track] += 1
            continue
        if first not in (":", "*", "F", "R", "G"):
            continue
        match = note_re.match(line[1:])
        if not match:
            continue
        try:
            start_beat = float(match.group(1).replace(",", "."))
            duration_beats = float(match.group(2).replace(",", "."))
            pitch = float(match.group(3).replace(",", "."))
        except ValueError:
            continue
        if duration_beats <= 0:
            continue
        lyric = match.group(4) if match.group(4) is not None else ""
        lyric = lyric.rstrip("\r\n")
        seconds_per_beat = 60.0 / (bpm * 4.0)
        absolute_beat = start_beat + (
            rel_offsets[current_track] if relative else 0.0
        )
        start_time = gap_ms / 1000.0 + absolute_beat * seconds_per_beat
        end_time = start_time + duration_beats * seconds_per_beat
        if end_time <= start_time:
            continue
        note = {
            "start_time": round(start_time, 3),
            "end_time": round(end_time, 3),
            "midi_note": round(60.0 + pitch, 3),
            "lyric": lyric,
            "is_golden": first in ("*", "G"),
        }
        if include_lines:
            note["line_index"] = line_indices[current_track]
        notes.append(note)

    notes.sort(key=lambda note: (note["start_time"], note["end_time"]))
    return notes


# ---------------------------------------------------------------------------
# Manual MIDI / local UltraStar chart import
# ---------------------------------------------------------------------------

MIDI_VOCAL_TRACK_HINTS = ("vocal", "melody", "lead", "voice", "sing")
MIDI_VOCAL_MIN_NOTE = 48  # C3
MIDI_VOCAL_MAX_NOTE = 84  # C6
MIDI_GAP_BRIDGE_SECONDS = 0.050

_MIDI_NOTE_NAMES = [
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"
]


def _midi_note_name(midi: float) -> str:
    note = int(round(float(midi)))
    return f"{_MIDI_NOTE_NAMES[note % 12]}{note // 12 - 1}"


def _read_midi_track_data(  # noqa: C901 - MIDI event parsing + tempo map
    midi_path: Path,
) -> tuple[list[dict], list[list[tuple[int, int, int]]], Callable[[int], float]]:
    """Parse MIDI tracks, note spans and a tick -> seconds tempo map.

    Returns ``(track_metadata, raw_notes_per_track, tick_to_seconds)`` where
    raw notes are ``(start_tick, end_tick, midi_note)`` tuples.
    """
    try:
        import mido
    except Exception as exc:  # pragma: no cover - dependency errors
        raise PipelineError(f"mido is not available: {exc}") from exc

    path = Path(midi_path)
    if not path.is_file():
        raise PipelineError(f"MIDI file not found: {path}")
    try:
        midi = mido.MidiFile(str(path))
    except Exception as exc:
        raise PipelineError(f"Could not read MIDI file: {exc}") from exc

    ticks_per_beat = int(midi.ticks_per_beat or 480)
    tempo_events: list[tuple[int, int]] = []
    raw_notes_per_track: list[list[tuple[int, int, int]]] = []
    track_names: list[str] = []

    for track in midi.tracks:
        abs_tick = 0
        active: dict[tuple[int, int], list[int]] = {}
        notes: list[tuple[int, int, int]] = []
        name = str(getattr(track, "name", "") or "").strip()
        for msg in track:
            abs_tick += int(getattr(msg, "time", 0) or 0)
            msg_type = getattr(msg, "type", "")
            if msg_type == "set_tempo":
                try:
                    tempo_events.append((abs_tick, int(msg.tempo)))
                except (TypeError, ValueError):
                    pass
            elif msg_type == "note_on" and int(getattr(msg, "velocity", 0) or 0) > 0:
                key = (int(getattr(msg, "channel", 0) or 0), int(msg.note))
                active.setdefault(key, []).append(abs_tick)
            elif msg_type == "note_off" or (
                msg_type == "note_on"
                and int(getattr(msg, "velocity", 0) or 0) == 0
            ):
                key = (int(getattr(msg, "channel", 0) or 0), int(msg.note))
                stack = active.get(key)
                if stack:
                    start_tick = stack.pop(0)
                    if abs_tick > start_tick:
                        notes.append((start_tick, abs_tick, int(msg.note)))
        # Close any still-sounding notes at the end of the track.
        for (_channel, note_number), stack in active.items():
            for start_tick in stack:
                if abs_tick > start_tick:
                    notes.append((start_tick, abs_tick, int(note_number)))
        notes.sort(key=lambda item: (item[0], item[1], item[2]))
        raw_notes_per_track.append(notes)
        track_names.append(name)

    tempo_events.sort(key=lambda item: item[0])

    def tick_to_seconds(tick: int) -> float:
        seconds = 0.0
        last_tick = 0
        tempo = 500000  # mido's default tempo (120 BPM)
        for change_tick, change_tempo in tempo_events:
            if change_tick > tick:
                break
            seconds += mido.tick2second(
                change_tick - last_tick, ticks_per_beat, tempo
            )
            last_tick = change_tick
            tempo = change_tempo
        seconds += mido.tick2second(tick - last_tick, ticks_per_beat, tempo)
        return float(seconds)

    metadata: list[dict] = []
    for track_index, notes in enumerate(raw_notes_per_track):
        if not notes:
            continue
        pitches = [int(note[2]) for note in notes]
        in_range = sum(
            1 for pitch in pitches
            if MIDI_VOCAL_MIN_NOTE <= pitch <= MIDI_VOCAL_MAX_NOTE
        )
        monophonic = True
        last_end = -1
        for start_tick, end_tick, _note in notes:
            if start_tick < last_end:
                monophonic = False
                break
            if end_tick > last_end:
                last_end = end_tick
        low = min(pitches)
        high = max(pitches)
        metadata.append(
            {
                "track_index": track_index,
                "track_name": track_names[track_index] or f"Track {track_index + 1}",
                "note_count": len(notes),
                "pitch_range": f"{_midi_note_name(low)}-{_midi_note_name(high)}",
                "_in_range_count": in_range,
                "_monophonic": monophonic,
            }
        )
    return metadata, raw_notes_per_track, tick_to_seconds


def list_midi_tracks(midi_path: str | Path) -> list[dict]:
    """List non-empty note tracks in a MIDI file for the track picker."""
    metadata, _raw, _tick_to_seconds = _read_midi_track_data(Path(midi_path))
    return [
        {
            "track_index": int(meta["track_index"]),
            "track_name": str(meta["track_name"]),
            "note_count": int(meta["note_count"]),
            "pitch_range": str(meta["pitch_range"]),
        }
        for meta in metadata
    ]


def _choose_vocal_track_index(metadata: list[dict]) -> Optional[int]:
    if not metadata:
        return None
    hinted = [
        meta
        for meta in metadata
        if any(
            hint in str(meta.get("track_name", "")).lower()
            for hint in MIDI_VOCAL_TRACK_HINTS
        )
    ]
    if hinted:
        chosen = max(
            hinted,
            key=lambda meta: (
                int(meta.get("_in_range_count", 0)),
                int(meta.get("note_count", 0)),
                1 if meta.get("_monophonic") else 0,
            ),
        )
        return int(chosen["track_index"])
    monophonic = [meta for meta in metadata if meta.get("_monophonic")]
    pool = monophonic or metadata
    chosen = max(
        pool,
        key=lambda meta: (
            int(meta.get("_in_range_count", 0)),
            int(meta.get("note_count", 0)),
        ),
    )
    return int(chosen["track_index"])


def detect_vocal_track_index(midi_path: str | Path) -> Optional[int]:
    """Return the auto-detected lead-vocal track index for a MIDI file."""
    metadata, _raw, _tick_to_seconds = _read_midi_track_data(Path(midi_path))
    return _choose_vocal_track_index(metadata)


def load_midi_chart(
    midi_path: str | Path,
    track_index: Optional[int] = None,
    video_id: Optional[str] = None,
    cache_dir: Optional[Path] = None,
) -> dict:
    """Import a MIDI vocal melody track as a pitch-target note chart.

    When ``track_index`` is ``None`` the track most likely to be lead vocals
    is selected automatically. If ``video_id`` is supplied the chart is saved
    to ``cache/<video_id>/pitch_target.json`` with source ``manual_midi``.
    """
    midi_path_obj = Path(midi_path)
    metadata, raw_notes_per_track, tick_to_seconds = _read_midi_track_data(
        midi_path_obj
    )
    if not metadata:
        raise PipelineError("MIDI file contains no note tracks.")

    if video_id is None:
        resolved = midi_path_obj.resolve()
        cache_parent = resolved.parent.parent
        if cache_parent.name.lower() == "cache" and VIDEO_ID_RE.fullmatch(
            resolved.parent.name
        ):
            video_id = resolved.parent.name
            if cache_dir is None:
                cache_dir = cache_parent

    metadata_by_index = {int(meta["track_index"]): meta for meta in metadata}
    if track_index is None:
        selected_index = _choose_vocal_track_index(metadata)
    else:
        try:
            selected_index = int(track_index)
        except (TypeError, ValueError) as exc:
            raise PipelineError(f"Invalid MIDI track index: {track_index!r}") from exc
        if selected_index not in metadata_by_index:
            raise PipelineError(
                f"MIDI track {selected_index} does not contain any notes."
            )
    if selected_index is None:
        raise PipelineError("Could not select a MIDI vocal track.")
    selected_meta = metadata_by_index[selected_index]

    raw_notes = raw_notes_per_track[selected_index]
    converted: list[dict] = []
    for start_tick, end_tick, note_number in raw_notes:
        start_time = tick_to_seconds(start_tick)
        end_time = tick_to_seconds(end_tick)
        if end_time <= start_time:
            continue
        converted.append(
            {
                "start_time": start_time,
                "end_time": end_time,
                "midi_note": float(note_number),
            }
        )
    converted.sort(key=lambda note: (note["start_time"], note["midi_note"]))

    # Bridge tiny gaps (< 50 ms) between consecutive retriggers of the same
    # pitch so the note chart doesn't show spurious micro-breaks.
    bridged: list[dict] = []
    for note in converted:
        if bridged:
            previous = bridged[-1]
            gap = note["start_time"] - previous["end_time"]
            same_pitch = abs(note["midi_note"] - previous["midi_note"]) < 1e-6
            if same_pitch and gap < MIDI_GAP_BRIDGE_SECONDS:
                if note["end_time"] > previous["end_time"]:
                    previous["end_time"] = note["end_time"]
                continue
        bridged.append(dict(note))

    notes = [
        {
            "start_time": round(float(note["start_time"]), 3),
            "end_time": round(float(note["end_time"]), 3),
            "midi_note": round(float(note["midi_note"]), 3),
            "confidence": 1.0,
            "source": "manual_midi",
        }
        for note in bridged
        if note["end_time"] > note["start_time"]
    ]
    notes.sort(key=lambda note: (note["start_time"], note["end_time"]))

    payload = {
        "version": PITCH_VERSION,
        "sample_rate": PITCH_SAMPLE_RATE,
        "hop_length": PITCH_HOP_LENGTH,
        "tuning": 0.0,
        "source": "manual_midi",
        "track_index": selected_index,
        "track_name": selected_meta["track_name"],
        "points": [],
        "notes": notes,
    }

    pitch_path: Optional[Path] = None
    if video_id:
        vdir = video_cache_dir(str(video_id), cache_dir)
        vdir.mkdir(parents=True, exist_ok=True)
        pitch_path = vdir / "pitch_target.json"
        _write_json_atomic(pitch_path, payload)
        # A manual MIDI chart supersedes any older cached UltraStar chart.
        for stale_name in ("chart.txt", "chart.txt.tmp", "chart_source.json"):
            try:
                (vdir / stale_name).unlink(missing_ok=True)
            except OSError:
                pass

    return {
        "video_id": str(video_id) if video_id else None,
        "tracks": [
            {
                "track_index": int(meta["track_index"]),
                "track_name": str(meta["track_name"]),
                "note_count": int(meta["note_count"]),
                "pitch_range": str(meta["pitch_range"]),
            }
            for meta in metadata
        ],
        "track_index": selected_index,
        "track_name": selected_meta["track_name"],
        "notes": notes,
        "points": [],
        "source": "manual_midi",
        "pitch_path": str(pitch_path) if pitch_path is not None else "",
    }


def load_local_ultrastar_txt(
    txt_path: str | Path,
    video_id: str,
    cache_dir: Optional[Path] = None,
) -> dict:
    """Import a local UltraStar ``.txt`` chart for *video_id*.

    Copies the chart to ``cache/<video_id>/chart.txt``, parses it, and writes
    the versioned pitch target JSON with source ``manual_chart``.
    """
    path = Path(txt_path)
    if not path.is_file():
        raise PipelineError(f"Chart file not found: {path}")
    if not video_id:
        raise PipelineError("A video ID is required to import a local chart.")
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = path.read_text(encoding="cp1252", errors="replace")
        except OSError as exc:
            raise PipelineError(f"Could not read chart file: {exc}") from exc
    except OSError as exc:
        raise PipelineError(f"Could not read chart file: {exc}") from exc
    if not _looks_like_ultrastar_chart(text):
        raise PipelineError("Selected file is not a valid UltraStar .txt chart.")

    chart_path = _save_chart_text(str(video_id), text, cache_dir, "manual_chart")
    parsed = _parse_ultrastar_txt_impl(chart_path, include_lines=True)
    if not parsed:
        raise PipelineError("UltraStar chart does not contain any notes.")

    notes = [
        {
            "start_time": note["start_time"],
            "end_time": note["end_time"],
            "midi_note": note["midi_note"],
            "confidence": 1.0,
            "lyric": note.get("lyric", ""),
            "is_golden": bool(note.get("is_golden", False)),
            "line_index": int(note.get("line_index", 0)),
            "source": "manual_chart",
        }
        for note in parsed
    ]
    payload = {
        "version": PITCH_VERSION,
        "sample_rate": PITCH_SAMPLE_RATE,
        "hop_length": PITCH_HOP_LENGTH,
        "tuning": 0.0,
        "source": "manual_chart",
        "points": [],
        "notes": notes,
    }
    vdir = video_cache_dir(str(video_id), cache_dir)
    vdir.mkdir(parents=True, exist_ok=True)
    pitch_path = vdir / "pitch_target.json"
    _write_json_atomic(pitch_path, payload)
    return {
        "video_id": str(video_id),
        "notes": notes,
        "points": [],
        "source": "manual_chart",
        "chart_path": str(chart_path),
        "pitch_path": str(pitch_path),
    }


# ---------------------------------------------------------------------------
# Stage 1: download
# ---------------------------------------------------------------------------


def download_audio(
    url: str,
    video_id: Optional[str] = None,
    cache_dir: Optional[Path] = None,
    progress_cb: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
) -> dict:
    """Download audio for *url* to ``cache/<video_id>/source.wav``.

    Returns a dict with ``video_id``, ``audio_path``, ``cache_dir`` and
    ``info`` (title, duration, webpage_url).
    """
    vid = video_id or extract_video_id(url)
    vdir = video_cache_dir(vid, cache_dir)
    vdir.mkdir(parents=True, exist_ok=True)

    audio_path = vdir / "source.wav"
    info_path = vdir / "info.json"
    cached_info = _read_json(info_path)
    info = cached_info if isinstance(cached_info, dict) else {}

    if _is_valid_wav(audio_path):
        if not info:
            info = {"video_id": vid, "title": vid, "duration": None, "webpage_url": url}
            _write_json_atomic(info_path, info)
        _emit(progress_cb, "Using cached audio", cancel_event)
        return {"video_id": vid, "audio_path": audio_path, "cache_dir": vdir, "info": info}

    _check_cancel(cancel_event)
    ffmpeg = find_ffmpeg()

    try:
        import yt_dlp
    except Exception as exc:  # pragma: no cover - dependency errors
        raise PipelineError(f"yt-dlp is not available: {exc}") from exc

    _emit(progress_cb, "Downloading audio...", cancel_event)
    last_percent = {"value": -1}

    def progress_hook(status: dict) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise CancelledError()
        if status.get("status") == "downloading":
            total = status.get("total_bytes") or status.get("total_bytes_estimate")
            if total:
                percent = max(0, min(100, int(status.get("downloaded_bytes", 0) * 100 / total)))
                if percent != last_percent["value"]:
                    last_percent["value"] = percent
                    _emit(progress_cb, f"Downloading audio... {percent}%", cancel_event)
        elif status.get("status") == "finished":
            _emit(progress_cb, "Converting audio to WAV...", cancel_event)

    options = {
        "format": "bestaudio/best",
        "outtmpl": str(vdir / "source.%(ext)s"),
        "ffmpeg_location": ffmpeg,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "progress_hooks": [progress_hook],
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "0",
            }
        ],
    }

    try:
        with yt_dlp.YoutubeDL(options) as ydl:
            raw_info = ydl.extract_info(url, download=True)
    except CancelledError:
        raise
    except Exception as exc:
        raise PipelineError(f"Download failed: {exc}") from exc

    _check_cancel(cancel_event)

    if not audio_path.is_file():
        # The post-processor should always produce source.wav; as a fallback
        # look for any downloaded source.* file and transcode it ourselves.
        candidates = sorted(
            (p for p in vdir.glob("source.*") if p.is_file() and p.suffix.lower() != ".json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not candidates:
            raise PipelineError("Download finished but no audio file was produced.")
        _convert_to_wav(candidates[0], audio_path, ffmpeg)

    if not _is_valid_wav(audio_path):
        raise PipelineError("Downloaded audio file is empty or invalid.")

    if isinstance(raw_info, dict):
        info = {
            "video_id": vid,
            "title": raw_info.get("title") or vid,
            "duration": raw_info.get("duration"),
            "uploader": raw_info.get("uploader"),
            "webpage_url": raw_info.get("webpage_url") or url,
        }
        # Keep the music metadata yt-dlp provides so chart searches can use
        # artist / track / alt_title / Romaji tags even for non-English songs.
        for key in (
            "track",
            "artist",
            "creator",
            "album_artist",
            "artists",
            "alt_title",
            "tags",
            "channel",
        ):
            value = raw_info.get(key)
            if value:
                info[key] = value
    else:
        info = {"video_id": vid, "title": vid, "duration": None, "webpage_url": url}
    _write_json_atomic(info_path, info)

    return {"video_id": vid, "audio_path": audio_path, "cache_dir": vdir, "info": info}


def _convert_to_wav(source_path: Path, destination: Path, ffmpeg: str) -> None:
    import subprocess

    tmp_destination = destination.with_name(destination.stem + ".tmp.wav")
    command = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "44100",
        "-ac",
        "2",
        str(tmp_destination),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0 or not tmp_destination.is_file():
        tmp_destination.unlink(missing_ok=True)
        detail = (result.stderr or "").strip().splitlines()
        raise PipelineError(
            "ffmpeg could not convert downloaded audio"
            + (f": {detail[-1]}" if detail else ".")
        )
    tmp_destination.replace(destination)


# ---------------------------------------------------------------------------
# Stage 2: vocal / instrumental separation
# ---------------------------------------------------------------------------


def _instantiate_separator(
    separator_cls: object,
    base_kwargs: dict,
    providers: list[str],
) -> object:
    """Create an ``audio-separator`` Separator forcing *providers*.

    Recent audio-separator builds accept a ``providers`` keyword; older builds
    (including 0.49.x) only expose ``onnx_execution_provider`` as an attribute
    that is read by ``load_model()``.  Support both without breaking either.
    """
    kwargs = dict(base_kwargs)
    accepts_providers = False
    try:
        signature = inspect.signature(separator_cls)
        parameters = signature.parameters
        accepts_providers = "providers" in parameters or any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )
    except (TypeError, ValueError):
        accepts_providers = False

    if accepts_providers:
        kwargs["providers"] = list(providers)

    separator = separator_cls(**kwargs)  # type: ignore[operator]
    try:
        separator.onnx_execution_provider = list(providers)  # type: ignore[attr-defined]
    except Exception:
        pass
    return separator


def separate_vocals(
    video_id: str,
    audio_path: Path,
    cache_dir: Optional[Path] = None,
    progress_cb: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
    model_filename: str = SEPARATION_MODEL,
) -> tuple[Path, Path]:
    """Separate *audio_path* into cached ``vocals.wav`` + ``instrumental.wav``."""
    vdir = video_cache_dir(video_id, cache_dir)
    vocals_path = vdir / "vocals.wav"
    instrumental_path = vdir / "instrumental.wav"

    if _is_valid_wav(vocals_path) and _is_valid_wav(instrumental_path):
        _emit(progress_cb, "Using cached separation", cancel_event)
        return vocals_path, instrumental_path

    _check_cancel(cancel_event)
    audio_path = Path(audio_path)
    if not _is_valid_wav(audio_path):
        raise PipelineError(f"Source audio is missing: {audio_path}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    _emit(
        progress_cb,
        "Separating vocals / instrumental (first run downloads the ONNX model)...",
        cancel_event,
    )

    try:
        from audio_separator.separator import Separator
    except Exception as exc:  # pragma: no cover - dependency errors
        raise PipelineError(f"audio-separator is not available: {exc}") from exc

    # Never let a half-written output be mistaken for a cached stem.
    for stale in (vocals_path, instrumental_path):
        stale.unlink(missing_ok=True)

    selected_providers = select_onnx_providers()
    attempts = [selected_providers]
    if selected_providers != ["CPUExecutionProvider"]:
        # If a GPU provider was advertised but fails to initialise (missing
        # CUDA/cuDNN DLLs, DirectML driver issues, VRAM errors), retry on CPU.
        attempts.append(["CPUExecutionProvider"])

    base_kwargs = {
        "output_dir": str(vdir),
        "output_format": "WAV",
        "model_file_dir": str(MODELS_DIR),
        "log_level": logging.ERROR,
    }

    outputs = None
    last_error: Optional[Exception] = None
    for attempt_index, providers in enumerate(attempts):
        attempt_kwargs = dict(base_kwargs)
        if providers[0] == "DmlExecutionProvider":
            # Conservative DirectML settings: small segment and batch size so
            # DirectML avoids VRAM allocation failures on RDNA / RX 9070 XT.
            attempt_kwargs["mdx_params"] = dict(MDX_CONSERVATIVE_PARAMS)
        try:
            if attempt_index > 0:
                for stale in (vocals_path, instrumental_path):
                    stale.unlink(missing_ok=True)
                _emit(
                    progress_cb,
                    f"GPU separation unavailable ({last_error}); retrying on CPU...",
                    cancel_event,
                )
            separator = _instantiate_separator(Separator, attempt_kwargs, providers)
            separator.load_model(model_filename=model_filename)
            _check_cancel(cancel_event)
            _emit(progress_cb, "Separating vocals / instrumental...", cancel_event)
            outputs = separator.separate(
                str(audio_path),
                custom_output_names={"vocals": "vocals", "instrumental": "instrumental"},
            )
            break
        except CancelledError:
            raise
        except Exception as exc:
            last_error = exc
            if attempt_index + 1 >= len(attempts):
                raise PipelineError(f"Vocal separation failed: {exc}") from exc

    if outputs is None:
        raise PipelineError(f"Vocal separation failed: {last_error}")

    # Map the returned stems to our canonical filenames regardless of the
    # exact names the model/config used.
    for output in outputs or []:
        output_path = Path(output)
        if not output_path.is_absolute():
            output_path = vdir / output_path
        if not output_path.is_file():
            continue
        name = output_path.name.lower()
        if "vocal" in name and output_path != vocals_path:
            output_path.replace(vocals_path)
        elif ("inst" in name or "accompan" in name or "other" in name) and output_path != instrumental_path:
            output_path.replace(instrumental_path)

    if not (_is_valid_wav(vocals_path) and _is_valid_wav(instrumental_path)):
        raise PipelineError(
            "Vocal separation completed but did not produce both stems "
            "(vocals.wav and instrumental.wav)."
        )

    return vocals_path, instrumental_path


# ---------------------------------------------------------------------------
# Stage 3: target pitch extraction (pYIN)
# ---------------------------------------------------------------------------


def _median_filter_values(values: list[float], window: int = PITCH_MEDIAN_FRAMES) -> list[float]:
    """Median-filter a 1-D sequence with edge padding.

    Used on voiced pitch candidates to remove single-frame octave jumps while
    leaving sustained pitch changes intact.
    """
    import numpy as np

    count = len(values)
    if count == 0:
        return []
    if window < 3:
        return [float(v) for v in values]
    if count < window:
        half = min(window // 2, (count - 1) // 2)
        if half < 1:
            return [float(values[0])]
        width = 2 * half + 1
    else:
        half = window // 2
        width = window
    array = np.asarray(values, dtype=np.float64)
    padded = np.pad(array, (half, half), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, width)
    medians = np.median(windows, axis=1)
    return [float(v) for v in medians]


def _adaptive_rms_threshold(frame_rms) -> float:
    """Adaptive RMS noise floor used to trim reverb tails / bleed."""
    import numpy as np

    if frame_rms.size == 0:
        return float(PITCH_RMS_GATE)
    peak = float(np.max(frame_rms))
    if not np.isfinite(peak) or peak <= 0.0:
        return float(PITCH_RMS_GATE)
    noise_floor = float(
        np.percentile(frame_rms, PITCH_NOISE_FLOOR_PERCENTILE)
    )
    adaptive = noise_floor * PITCH_NOISE_FLOOR_FACTOR
    # Never let the adaptive gate rise so high that quiet sung notes vanish.
    adaptive = min(adaptive, peak * PITCH_NOISE_FLOOR_MAX_PEAK_RATIO)
    return float(max(PITCH_RMS_GATE, adaptive))


def frames_to_note_blocks(
    frames,
    hop_seconds: Optional[float] = None,
    duration: Optional[float] = None,
    midi_tolerance: float = PITCH_NOTE_TOLERANCE,
    gap_bridge_seconds: float = PITCH_GAP_BRIDGE_SECONDS,
    min_note_seconds: float = PITCH_MIN_NOTE_SECONDS,
) -> list[dict]:
    """Merge pitch frames into discrete SingStar-style note blocks.

    *frames* is an iterable of ``(time_s, midi, confidence)`` items. Frames
    whose MIDI values stay within ±*midi_tolerance* of the running block mean
    are merged, tiny gaps shorter than *gap_bridge_seconds* are bridged, and
    blocks shorter than *min_note_seconds* are dropped.

    Returns a list of dicts with ``start_time``, ``end_time``, ``midi_note``
    and ``confidence`` sorted by start time.
    """
    import numpy as np

    if hop_seconds is None:
        hop_seconds = PITCH_HOP_LENGTH / float(PITCH_SAMPLE_RATE)
    hop_seconds = float(hop_seconds)
    if hop_seconds <= 0:
        return []

    cleaned: list[tuple[float, float, float]] = []
    for item in frames or []:
        try:
            if isinstance(item, dict):
                t = float(item.get("time", item.get("start_time")))
                midi = float(item.get("midi", item.get("midi_note")))
                conf = float(item.get("confidence", 1.0))
            else:
                t = float(item[0])
                midi = float(item[1])
                conf = float(item[2]) if len(item) > 2 else 1.0
        except (TypeError, ValueError, IndexError, KeyError):
            continue
        if not (np.isfinite(t) and np.isfinite(midi) and np.isfinite(conf)):
            continue
        cleaned.append((t, midi, max(0.0, min(1.0, conf))))
    if not cleaned:
        return []
    cleaned.sort(key=lambda item: item[0])

    def finalize(block: list[tuple[float, float, float]]) -> Optional[dict]:
        if not block:
            return None
        start = float(block[0][0])
        end = float(block[-1][0]) + hop_seconds
        if duration is not None:
            end = min(end, float(duration))
        if end - start < min_note_seconds:
            return None
        midi_note = float(np.mean([frame[1] for frame in block]))
        confidence = float(np.mean([frame[2] for frame in block]))
        return {
            "start_time": round(start, 3),
            "end_time": round(max(start, end), 3),
            "midi_note": round(midi_note, 3),
            "confidence": round(confidence, 3),
        }

    notes: list[dict] = []
    current: list[tuple[float, float, float]] = []
    for t, midi, conf in cleaned:
        if not current:
            current = [(t, midi, conf)]
            continue
        last_t = current[-1][0]
        gap = t - (last_t + hop_seconds)
        block_midi = float(np.mean([frame[1] for frame in current]))
        if abs(midi - block_midi) <= midi_tolerance and gap < gap_bridge_seconds:
            current.append((t, midi, conf))
        else:
            note = finalize(current)
            if note is not None:
                notes.append(note)
            current = [(t, midi, conf)]
    note = finalize(current)
    if note is not None:
        notes.append(note)
    notes.sort(key=lambda note: note["start_time"])
    return notes


def _load_cached_pitch_data(path: Path) -> Optional[dict]:
    """Return cached payload only when it is at the current pitch version."""
    data = _read_json(path)
    if not isinstance(data, dict):
        return None
    if data.get("version") != PITCH_VERSION:
        return None
    if not isinstance(data.get("points"), list):
        return None
    if not isinstance(data.get("notes"), list):
        data["notes"] = []
    return data


def _frame_rms_values(y, sr: int, frame_seconds: float = SOME_RMS_FRAME_SECONDS):
    """Return non-overlapping frame RMS values for a mono waveform."""
    import numpy as np

    signal = np.asarray(y, dtype=np.float64).ravel()
    if signal.size == 0 or sr <= 0:
        return np.zeros(0, dtype=np.float64)
    frame_length = max(1, int(round(float(sr) * float(frame_seconds))))
    frame_count = signal.size // frame_length
    if frame_count <= 0:
        return np.array(
            [float(np.sqrt(np.mean(signal * signal)))], dtype=np.float64
        )
    frames = signal[: frame_count * frame_length].reshape(
        frame_count, frame_length
    )
    return np.sqrt(np.mean(frames * frames, axis=1))


def _peak_vocal_rms(y, sr: int) -> float:
    """Reference peak vocal RMS: 95th percentile of 50 ms frame RMS values."""
    import numpy as np

    rms_values = _frame_rms_values(y, sr)
    if rms_values.size == 0:
        return 0.0
    peak = float(np.percentile(rms_values, SOME_PEAK_RMS_PERCENTILE))
    return peak if np.isfinite(peak) else 0.0


def _window_rms(y, sr: int, start_time: float, end_time: float) -> float:
    """Mean RMS of *y* between *start_time* and *end_time* seconds."""
    import numpy as np

    signal = np.asarray(y, dtype=np.float64).ravel()
    if signal.size == 0 or sr <= 0:
        return 0.0
    start = max(0, int(round(float(start_time) * float(sr))))
    end = min(signal.size, int(round(float(end_time) * float(sr))))
    if end <= start:
        return 0.0
    segment = signal[start:end]
    return float(np.sqrt(np.mean(segment * segment)))


def _some_onnx_providers() -> list[str]:
    """Available ONNX Runtime providers in SOME's preferred GPU order."""
    try:
        import onnxruntime as ort

        available = {str(p) for p in ort.get_available_providers()}
    except Exception:
        return ["CPUExecutionProvider"]
    providers = [p for p in SOME_PROVIDER_PRIORITY if p in available]
    if "CPUExecutionProvider" not in providers:
        providers.append("CPUExecutionProvider")
    return providers


def _ensure_some_model(
    progress_cb: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Path:
    """Return the local SOME ONNX model path, downloading it if missing."""
    models_dir = MODELS_DIR
    model_path = models_dir / SOME_MODEL_FILENAME
    if model_path.is_file() and model_path.stat().st_size > 0:
        return model_path

    _check_cancel(cancel_event)
    models_dir.mkdir(parents=True, exist_ok=True)
    _emit(
        progress_cb,
        f"Downloading SOME ONNX model ({SOME_MODEL_FILENAME})...",
        cancel_event,
    )
    try:
        from huggingface_hub import hf_hub_download
    except Exception as exc:
        raise PipelineError(f"huggingface_hub is not available: {exc}") from exc

    try:
        downloaded = hf_hub_download(
            repo_id=SOME_MODEL_REPO,
            filename=SOME_MODEL_FILENAME,
            local_dir=str(models_dir),
        )
    except Exception as exc:
        raise PipelineError(f"Could not download SOME ONNX model: {exc}") from exc

    downloaded_path = Path(downloaded)
    if downloaded_path.resolve() != model_path.resolve():
        if not downloaded_path.is_file():
            raise PipelineError("SOME ONNX download did not produce a model file.")
        shutil.copy2(downloaded_path, model_path)
    if not model_path.is_file() or model_path.stat().st_size <= 0:
        raise PipelineError("SOME ONNX model file is missing after download.")
    return model_path


def _create_some_session(model_path: Path):
    """Create an ONNX Runtime session, retrying on CPU if a GPU fails."""
    import onnxruntime as ort

    providers = _some_onnx_providers()
    attempts = [providers]
    if providers != ["CPUExecutionProvider"]:
        attempts.append(["CPUExecutionProvider"])
    last_error: Optional[Exception] = None
    for attempt in attempts:
        try:
            return ort.InferenceSession(str(model_path), providers=attempt)
        except Exception as exc:
            last_error = exc
    if last_error is not None:
        raise last_error
    raise RuntimeError("Could not create SOME ONNX Runtime session.")


def _some_subchunk_segment(segment, sr: int, max_seconds: float) -> list:
    """Split an active segment longer than *max_seconds* at local RMS minima."""
    import numpy as np

    max_len = max(1, int(max_seconds * sr))
    if segment.size <= max_len:
        return [segment]
    chunks = []
    pos = 0
    total = int(segment.size)
    frame = max(1, int(sr * 0.05))
    while total - pos > max_len:
        search_start = pos + max_len // 2
        search_end = pos + max_len
        count = (search_end - search_start) // frame
        if count > 0:
            block = segment[search_start : search_start + count * frame]
            samples = np.asarray(block, dtype=np.float64).reshape(count, frame)
            rms = np.sqrt(np.mean(samples * samples, axis=1))
            best_index = int(np.argmin(rms))
            split = search_start + best_index * frame + frame // 2
        else:
            split = search_end
        split = min(search_end, max(search_start, split))
        split = max(pos + frame, min(split, pos + max_len))
        if split <= pos:
            split = min(total, pos + max_len)
        chunks.append(segment[pos:split])
        pos = split
    if pos < total:
        chunks.append(segment[pos:])
    return chunks


def _some_slice_chunks(y, sr: int) -> list[tuple]:
    """Split a vocal waveform at silences and cap active chunks at ~15 s."""
    import librosa
    import numpy as np

    intervals = librosa.effects.split(y, top_db=SOME_SILENCE_TOP_DB)
    chunks = []
    for interval in intervals:
        try:
            start_sample = max(0, int(interval[0]))
            end_sample = min(int(y.shape[0]), int(interval[1]))
        except (TypeError, ValueError, IndexError):
            continue
        if end_sample <= start_sample:
            continue
        segment = np.ascontiguousarray(y[start_sample:end_sample], dtype=np.float32)
        offset = start_sample
        for piece in _some_subchunk_segment(
            segment, sr, SOME_CHUNK_MAX_SECONDS
        ):
            if piece.size <= 0:
                continue
            chunks.append((piece, offset / float(sr)))
            offset += int(piece.size)
    return chunks


def _extract_some_pitch(
    y,
    sr: int,
    progress_cb: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[list[list[float]], list[dict], float]:
    """Run SOME ONNX note transcription on a mono 44.1 kHz waveform."""
    import numpy as np

    peak_vocal_rms = _peak_vocal_rms(y, sr)
    chunk_rms_threshold = max(
        SOME_CHUNK_RMS_FLOOR, SOME_CHUNK_RMS_RATIO * peak_vocal_rms
    )
    chunks = []
    for chunk, offset_seconds in _some_slice_chunks(y, sr):
        chunk_rms = _window_rms(chunk, sr, 0.0, chunk.size / float(sr))
        if chunk_rms < chunk_rms_threshold:
            continue
        chunks.append((chunk, offset_seconds))
    if not chunks:
        return [], [], 0.0

    model_path = _ensure_some_model(progress_cb, cancel_event)
    _check_cancel(cancel_event)
    _emit(progress_cb, "Extracting target pitch (SOME ONNX)...", cancel_event)
    session = _create_some_session(model_path)
    input_name = session.get_inputs()[0].name
    output_names = [output.name for output in session.get_outputs()]

    merged: list[dict] = []
    for chunk, offset_seconds in chunks:
        _check_cancel(cancel_event)
        waveform = np.ascontiguousarray(chunk, dtype=np.float32).reshape(1, -1)
        raw_outputs = session.run(output_names, {input_name: waveform})
        output_map = dict(zip(output_names, raw_outputs))
        midi_values = np.asarray(output_map.get("note_midi", [])).ravel()
        rest_values = np.asarray(output_map.get("note_rest", [])).ravel()
        dur_values = np.asarray(output_map.get("note_dur", [])).ravel()
        count = min(midi_values.size, rest_values.size, dur_values.size)
        cursor = float(offset_seconds)
        for index in range(count):
            duration = float(dur_values[index])
            if not np.isfinite(duration) or duration < 0.0:
                duration = 0.0
            start_time = cursor
            end_time = cursor + duration
            cursor = end_time
            if bool(rest_values[index]):
                continue
            midi = float(midi_values[index])
            if not np.isfinite(midi) or midi <= 0.0 or duration <= 0.0:
                continue
            if merged:
                previous = merged[-1]
                gap = start_time - previous["end_time"]
                if (
                    abs(midi - previous["midi_note"]) <= SOME_NOTE_TOLERANCE
                    and -0.001 <= gap <= PITCH_GAP_BRIDGE_SECONDS
                ):
                    previous_duration = max(
                        1e-6, previous["end_time"] - previous["start_time"]
                    )
                    total_duration = previous_duration + duration
                    previous["midi_note"] = round(
                        (
                            previous["midi_note"] * previous_duration
                            + midi * duration
                        )
                        / total_duration,
                        3,
                    )
                    previous["end_time"] = round(end_time, 3)
                    continue
            merged.append(
                {
                    "start_time": round(start_time, 3),
                    "end_time": round(end_time, 3),
                    "midi_note": round(midi, 3),
                    "confidence": 1.0,
                }
            )

    note_rms_threshold = SOME_NOTE_RMS_RATIO * peak_vocal_rms
    notes = [
        note
        for note in merged
        if note["end_time"] > note["start_time"]
        and (note["end_time"] - note["start_time"]) >= SOME_MIN_NOTE_SECONDS
        and _window_rms(
            y, sr, note["start_time"], note["end_time"]
        )
        >= note_rms_threshold
    ]
    notes.sort(key=lambda note: (note["start_time"], note["end_time"]))

    points: list[list[float]] = []
    for note in notes:
        t = float(note["start_time"])
        end = float(note["end_time"])
        while t < end - 1e-6:
            points.append(
                [round(t, 3), note["midi_note"], note["confidence"]]
            )
            t += SOME_POINT_STEP_SECONDS
        points.append([round(end, 3), note["midi_note"], note["confidence"]])
    points.sort(key=lambda point: point[0])
    return points, notes, 0.0


def _extract_pyin_pitch(
    vocals_path: Path,
    librosa,
    np,
    progress_cb: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[list[list[float]], list[dict], float]:
    """Existing librosa.pyin fallback vocal pitch extractor."""
    _emit(progress_cb, "Extracting target pitch (pYIN)...", cancel_event)
    y, sr = librosa.load(str(vocals_path), sr=PITCH_SAMPLE_RATE, mono=True)
    duration_seconds = float(len(y)) / float(sr) if sr else 0.0
    points: list[list[float]] = []
    notes: list[dict] = []
    tuning = 0.0
    if y.size >= PITCH_FRAME_LENGTH:
        frame_rms = librosa.feature.rms(
            y=y,
            frame_length=PITCH_FRAME_LENGTH,
            hop_length=PITCH_HOP_LENGTH,
            center=True,
        )[0]
        threshold = _adaptive_rms_threshold(frame_rms)

        # Trim low-energy reverb tails / bleed before pitch tracking so
        # decaying echoes don't create phantom notes.
        frame_gate = frame_rms >= threshold
        if frame_rms.size and not bool(np.all(frame_gate)):
            sample_frame = np.minimum(
                np.arange(y.size, dtype=np.int64) // PITCH_HOP_LENGTH,
                frame_rms.size - 1,
            )
            sample_mask = frame_gate[sample_frame]
            if not bool(np.all(sample_mask)):
                y = np.ascontiguousarray(y * sample_mask)

        # Estimate global tuning offset (in semitones) and snap pitches to
        # 12-TET by subtracting it.
        try:
            estimated = float(
                librosa.estimate_tuning(y=y, sr=sr, bins_per_octave=12)
            )
        except Exception:
            estimated = 0.0
        if np.isfinite(estimated):
            tuning = float(np.clip(estimated, -0.5, 0.5))

        f0, voiced_flag, voiced_prob = librosa.pyin(
            y,
            fmin=float(librosa.note_to_hz(PITCH_FMIN_NOTE)),
            fmax=float(librosa.note_to_hz(PITCH_FMAX_NOTE)),
            sr=sr,
            frame_length=PITCH_FRAME_LENGTH,
            hop_length=PITCH_HOP_LENGTH,
            center=True,
        )
        times = librosa.times_like(f0, sr=sr, hop_length=PITCH_HOP_LENGTH)
        if frame_rms.size < times.size:
            frame_rms = np.pad(frame_rms, (0, times.size - frame_rms.size))

        # (frame_index, time, midi, confidence) candidates.
        raw_frames: list[tuple[int, float, float, float]] = []
        for frame_index, (t, freq, voiced, prob) in enumerate(
            zip(times, f0, voiced_flag, voiced_prob)
        ):
            confidence = float(prob) if np.isfinite(prob) else 0.0
            if not (bool(voiced) or confidence >= PITCH_VOICED_PROB):
                continue
            if not np.isfinite(freq) or freq <= 0:
                continue
            if float(frame_rms[frame_index]) < threshold:
                continue
            midi = 69.0 + 12.0 * float(np.log2(float(freq) / 440.0)) - tuning
            if not np.isfinite(midi):
                continue
            raw_frames.append((int(frame_index), float(t), midi, confidence))

        # Remove single-frame octave jumps with a 5-frame median filter.
        filtered_midi = _median_filter_values(
            [frame[2] for frame in raw_frames], PITCH_MEDIAN_FRAMES
        )
        filtered_frames = [
            (frame[0], frame[1], midi, frame[3])
            for frame, midi in zip(raw_frames, filtered_midi)
        ]
        points = [
            [round(t, 3), round(midi, 3), round(confidence, 3)]
            for _, t, midi, confidence in filtered_frames
        ]
        hop_seconds = PITCH_HOP_LENGTH / float(sr)
        notes = frames_to_note_blocks(
            [(t, midi, confidence) for _, t, midi, confidence in filtered_frames],
            hop_seconds=hop_seconds,
            duration=duration_seconds,
        )
    return points, notes, tuning


def extract_pitch_analysis(
    video_id: str,
    vocals_path: Path,
    cache_dir: Optional[Path] = None,
    progress_cb: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[list[list[float]], list[dict], float]:
    """Extract target pitch points and note blocks from ``vocals.wav``.

    Prefers SOME (Singing-Oriented MIDI Extractor) ONNX note transcription at
    44.1 kHz with silence/phrase slicing. If the model cannot be downloaded or
    ONNX inference fails, falls back seamlessly to the existing librosa.pyin
    pipeline:

      1. Adaptive RMS noise-floor gating trims reverb tails / bleed.
      2. ``librosa.estimate_tuning`` estimates global detuning; pitches are
         corrected to 12-TET before conversion to MIDI.
      3. pYIN frames are kept when voiced (or voiced_prob >= 0.25).
      4. A 5-frame median filter removes single-frame octave jumps.
      5. Consecutive frames within ±0.45 semitones are merged into note blocks
         (bridging gaps < 60 ms and dropping blips < 70 ms).

    Returns ``(points, notes, tuning)``. Cached payloads are versioned with
    ``PITCH_VERSION`` so older caches are regenerated from ``vocals.wav``
    without re-downloading or re-separating.
    """
    vdir = video_cache_dir(video_id, cache_dir)
    pitch_path = vdir / "pitch_target.json"

    cached = _load_cached_pitch_data(pitch_path)
    if cached is not None:
        _emit(progress_cb, "Using cached pitch target", cancel_event)
        try:
            tuning = float(cached.get("tuning", 0.0) or 0.0)
        except (TypeError, ValueError):
            tuning = 0.0
        return cached["points"], cached["notes"], tuning

    _check_cancel(cancel_event)
    vocals_path = Path(vocals_path)
    if not _is_valid_wav(vocals_path):
        raise PipelineError(f"Vocals stem is missing: {vocals_path}")

    try:
        import librosa
        import numpy as np
    except Exception as exc:  # pragma: no cover - dependency errors
        raise PipelineError(f"librosa is not available: {exc}") from exc

    source = "ai_detected"
    try:
        some_y, some_sr = librosa.load(
            str(vocals_path), sr=SOME_SAMPLE_RATE, mono=True
        )
        points, notes, tuning = _extract_some_pitch(
            some_y,
            int(some_sr) if some_sr else SOME_SAMPLE_RATE,
            progress_cb,
            cancel_event,
        )
        source = "ai_some"
    except CancelledError:
        raise
    except Exception as some_error:
        _emit(
            progress_cb,
            f"SOME unavailable ({some_error}); falling back to pYIN...",
            cancel_event,
        )
        try:
            points, notes, tuning = _extract_pyin_pitch(
                vocals_path, librosa, np, progress_cb, cancel_event
            )
        except CancelledError:
            raise
        except Exception as exc:
            raise PipelineError(f"Pitch extraction failed: {exc}") from exc
        source = "ai_detected"

    payload = {
        "version": PITCH_VERSION,
        "sample_rate": SOME_SAMPLE_RATE if source == "ai_some" else PITCH_SAMPLE_RATE,
        "hop_length": PITCH_HOP_LENGTH,
        "tuning": round(float(tuning), 4),
        "source": source,
        "points": points,
        "notes": notes,
    }
    _write_json_atomic(pitch_path, payload)
    _emit(progress_cb, "Pitch target ready", cancel_event)
    return points, notes, tuning


def extract_pitch(
    video_id: str,
    vocals_path: Path,
    cache_dir: Optional[Path] = None,
    progress_cb: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
) -> list[list[float]]:
    """Backward-compatible helper returning refined pitch points."""
    points, _, _ = extract_pitch_analysis(
        video_id, vocals_path, cache_dir, progress_cb, cancel_event
    )
    return points


def extract_notes(
    video_id: str,
    vocals_path: Path,
    cache_dir: Optional[Path] = None,
    progress_cb: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
) -> list[dict]:
    """Return the SingStar-style note blocks for ``vocals.wav``."""
    _, notes, _ = extract_pitch_analysis(
        video_id, vocals_path, cache_dir, progress_cb, cancel_event
    )
    return notes


def load_pitch_points(
    video_id: str, cache_dir: Optional[Path] = None
) -> list[list[float]]:
    """Return cached pitch points at the current version, or ``[]``."""
    path = video_cache_dir(video_id, cache_dir) / "pitch_target.json"
    data = _load_cached_pitch_data(path)
    if data is None:
        return []
    return list(data.get("points") or [])


def load_note_blocks(
    video_id: str, cache_dir: Optional[Path] = None
) -> list[dict]:
    """Return cached SingStar-style note blocks at the current version."""
    path = video_cache_dir(video_id, cache_dir) / "pitch_target.json"
    data = _load_cached_pitch_data(path)
    if data is None:
        return []
    return list(data.get("notes") or [])


def load_pitch_target(
    video_id: str, cache_dir: Optional[Path] = None
) -> Optional[dict]:
    """Return the full cached pitch-target payload at the current version."""
    path = video_cache_dir(video_id, cache_dir) / "pitch_target.json"
    return _load_cached_pitch_data(path)


def _loaded_pitch_source(
    video_id: str, cache_dir: Optional[Path] = None
) -> str:
    """Return the AI pitch source recorded in the cached pitch target."""
    payload = load_pitch_target(video_id, cache_dir)
    if isinstance(payload, dict):
        source = str(payload.get("source") or "")
        if source in ("ai_some", "ai_detected"):
            return source
    return "ai_detected"


def _audio_duration(path: Path) -> float:
    try:
        import soundfile

        info = soundfile.info(str(path))
        if info.samplerate:
            return float(info.frames) / float(info.samplerate)
    except Exception:
        pass
    return 0.0


def _read_chart_source(vdir: Path) -> str:
    data = _read_json(vdir / "chart_source.json")
    if isinstance(data, dict):
        source = str(data.get("source") or "")
        if source in ("usdb_chart", "github_chart", "manual_chart"):
            return source
    # Charts cached before source tracking existed most commonly came from
    # USDB; treat unknown cached charts as USDB charts for the status badge.
    return "usdb_chart"


def _load_cached_chart(
    video_id: str, cache_dir: Optional[Path] = None
) -> Optional[tuple[list[dict], str]]:
    """Return ``(notes, source)`` for a cached ``chart.txt``, if valid."""
    vdir = video_cache_dir(video_id, cache_dir)
    chart_path = vdir / "chart.txt"
    if not chart_path.is_file():
        return None
    try:
        text = chart_path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError):
        return None
    if not _looks_like_ultrastar_chart(text):
        return None
    notes = _parse_ultrastar_txt_impl(chart_path, include_lines=True)
    if not notes:
        return None
    source = _read_chart_source(vdir)
    decorated = [
        {
            "start_time": note["start_time"],
            "end_time": note["end_time"],
            "midi_note": note["midi_note"],
            "confidence": 1.0,
            "lyric": note.get("lyric", ""),
            "is_golden": bool(note.get("is_golden", False)),
            "line_index": int(note.get("line_index", 0)),
            "source": source,
        }
        for note in notes
    ]
    return decorated, source


def _chart_notes_from_path(
    chart_path: Optional[Path], source: str
) -> Optional[list[dict]]:
    if chart_path is None:
        return None
    try:
        path = Path(chart_path)
        if not path.is_file():
            return None
        text = path.read_text(encoding="utf-8-sig")
        if not _looks_like_ultrastar_chart(text):
            return None
        parsed = _parse_ultrastar_txt_impl(path, include_lines=True)
    except Exception:
        return None
    if not parsed:
        return None
    return [
        {
            "start_time": note["start_time"],
            "end_time": note["end_time"],
            "midi_note": note["midi_note"],
            "confidence": 1.0,
            "lyric": note.get("lyric", ""),
            "is_golden": bool(note.get("is_golden", False)),
            "line_index": int(note.get("line_index", 0)),
            "source": source,
        }
        for note in parsed
    ]


def _lookup_online_chart(
    video_id: str,
    cache_dir: Optional[Path],
    progress_cb: Optional[ProgressCallback],
    cancel_event: Optional[threading.Event],
    info: Optional[dict] = None,
) -> Optional[tuple[list[dict], str]]:
    """Try USDB (with saved credentials) and then GitHub for a chart."""
    config = load_config()
    username = str(config.get("usdb_username") or "").strip()
    password = str(config.get("usdb_password") or "")
    if username and password:
        _check_cancel(cancel_event)
        _emit(progress_cb, "Checking USDB chart lookup...", cancel_event)
        try:
            chart_path = fetch_usdb_chart(
                video_id,
                username,
                password,
                cache_dir=cache_dir,
                info=info,
            )
        except TypeError:
            # Backward compatibility with overridden two-arg mocks.
            chart_path = fetch_usdb_chart(
                video_id, username, password, cache_dir=cache_dir
            )
        notes = _chart_notes_from_path(chart_path, "usdb_chart")
        if notes:
            return notes, "usdb_chart"

    _check_cancel(cancel_event)
    _emit(progress_cb, "Checking GitHub chart fallback...", cancel_event)
    chart_path = fetch_github_chart(video_id, cache_dir=cache_dir)
    notes = _chart_notes_from_path(chart_path, "github_chart")
    if notes:
        return notes, "github_chart"
    return None


def clear_chart_cache(
    video_id: str, cache_dir: Optional[Path] = None
) -> None:
    """Remove cached chart and pitch artifacts for a video (keep stems)."""
    vdir = video_cache_dir(video_id, cache_dir)
    for name in (
        "chart.txt",
        "chart.txt.tmp",
        "chart_source.json",
        "pitch_target.json",
        "pitch_target.json.tmp",
    ):
        try:
            (vdir / name).unlink(missing_ok=True)
        except OSError:
            pass


def refetch_chart(
    url_or_video_id: str,
    cache_dir: Optional[Path] = None,
    progress_cb: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
    info: Optional[dict] = None,
) -> dict:
    """Re-run chart lookup for a cached song without re-downloading stems.

    Clears ``chart.txt`` and ``pitch_target.json`` first, then runs online
    chart lookup (USDB -> GitHub) using metadata from ``info.json``. If no
    chart is found it re-extracts AI pitch from the cached ``vocals.wav``.
    """
    vid = extract_video_id(url_or_video_id)
    vdir = video_cache_dir(vid, cache_dir)
    _emit(progress_cb, "Re-fetching chart...", cancel_event)
    clear_chart_cache(vid, cache_dir)

    if info is None:
        loaded = _read_json(vdir / "info.json")
        info = loaded if isinstance(loaded, dict) else {}
    else:
        info = dict(info)

    vocals_path = vdir / "vocals.wav"
    instrumental_path = vdir / "instrumental.wav"
    chart = _lookup_online_chart(
        vid, cache_dir, progress_cb, cancel_event, info=info
    )
    if chart is not None:
        notes, source = chart
        _emit(progress_cb, f"Loaded synced chart notes ({source})", cancel_event)
        points: list = []
        tuning = 0.0
    else:
        points, ai_notes, tuning = extract_pitch_analysis(
            vid, vocals_path, cache_dir, progress_cb, cancel_event
        )
        source = _loaded_pitch_source(vid, cache_dir)
        notes = [
            {
                "start_time": note["start_time"],
                "end_time": note["end_time"],
                "midi_note": note["midi_note"],
                "confidence": float(note.get("confidence", 1.0)),
                "source": source,
            }
            for note in ai_notes
        ]

    duration = info.get("duration")
    try:
        duration = float(duration) if duration else _audio_duration(instrumental_path)
    except (TypeError, ValueError):
        duration = _audio_duration(instrumental_path)

    return {
        "video_id": vid,
        "title": info.get("title") or vid,
        "duration": duration,
        "vocals_path": str(vocals_path),
        "instrumental_path": str(instrumental_path),
        "pitch_path": str(vdir / "pitch_target.json"),
        "pitch_points": points,
        "notes": notes,
        "note_blocks": notes,
        "source": source,
        "note_source": source,
        "tuning": tuning,
    }


def process_song(
    url: str,
    progress_cb: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
    cache_dir: Optional[Path] = None,
) -> dict:
    """Run download -> separation -> chart lookup -> pitch target for one URL.

    Each stage is cached under ``cache/<video_id>/``. Chart priority is:
    cached ``chart.txt`` -> USDB (when credentials are configured) -> GitHub
    -> AI pitch segmentation of the isolated ``vocals.wav``. Audio is always
    downloaded and separated so the guide-vocal toggle works with any source.
    """
    vid = extract_video_id(url)
    _emit(progress_cb, "Starting...", cancel_event)

    download = download_audio(url, vid, cache_dir, progress_cb, cancel_event)
    info = download["info"]

    vocals_path, instrumental_path = separate_vocals(
        vid, download["audio_path"], cache_dir, progress_cb, cancel_event
    )

    chart = _load_cached_chart(vid, cache_dir)
    if chart is None:
        chart = _lookup_online_chart(
            vid, cache_dir, progress_cb, cancel_event, info=info
        )

    if chart is not None:
        notes, source = chart
        _emit(progress_cb, f"Loaded synced chart notes ({source})", cancel_event)
        points = []
        tuning = 0.0
    else:
        points, ai_notes, tuning = extract_pitch_analysis(
            vid, vocals_path, cache_dir, progress_cb, cancel_event
        )
        source = _loaded_pitch_source(vid, cache_dir)
        notes = [
            {
                "start_time": note["start_time"],
                "end_time": note["end_time"],
                "midi_note": note["midi_note"],
                "confidence": float(note.get("confidence", 1.0)),
                "source": source,
            }
            for note in ai_notes
        ]

    duration = info.get("duration")
    try:
        duration = float(duration) if duration else _audio_duration(instrumental_path)
    except (TypeError, ValueError):
        duration = _audio_duration(instrumental_path)

    return {
        "video_id": vid,
        "title": info.get("title") or vid,
        "duration": duration,
        "vocals_path": str(vocals_path),
        "instrumental_path": str(instrumental_path),
        "pitch_path": str(video_cache_dir(vid, cache_dir) / "pitch_target.json"),
        "pitch_points": points,
        "notes": notes,
        "note_blocks": notes,
        "source": source,
        "note_source": source,
        "tuning": tuning,
    }


if __name__ == "__main__":  # Manual smoke test: python pipeline.py <url>
    import sys

    if len(sys.argv) < 2:
        print("Usage: python pipeline.py <youtube_url> [more urls...]")
        raise SystemExit(2)
    for argument in sys.argv[1:]:
        try:
            result = process_song(argument, progress_cb=lambda msg: print(f"  {msg}"))
            print(
                f"{result['video_id']}: {result['title']} | "
                f"{len(result['pitch_points'])} pitch points | {result['duration']:.1f}s"
            )
        except Exception as error:
            print(f"ERROR for {argument}: {error}", file=sys.stderr)
            raise SystemExit(1) from error
