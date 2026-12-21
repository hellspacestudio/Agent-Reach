# -*- coding: utf-8 -*-
"""Video — watch any public video: download it, pull frames and a transcript.

`agent-reach video watch <url>` works for every site yt-dlp supports (YouTube,
Instagram reels, TikTok, X, Facebook, Vimeo, Bilibili, ...). It saves the video
locally, extracts evenly spaced still frames plus one contact sheet image, and
returns a transcript: the video's own captions when it has them, otherwise
speech-to-text with local Whisper (faster-whisper, no key) or a configured
Groq/OpenAI key. An agent "watches" the video by viewing the frames and reading
the transcript.

Platform checks (bot challenges, login walls, rate limits) are reported, never
worked around: the caller should run the same command from a normal home
connection (e.g. the user's own computer) instead.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import List, Optional

from agent_reach.runtime.result import (
    BAD_INPUT,
    NEED_LOGIN,
    NEED_SETUP,
    NOT_FOUND,
    PLATFORM_BLOCKED,
    UPSTREAM_BROKEN,
    ReachError,
    make_item,
)
from agent_reach.runtime.run import CommandFailed, run_cmd

from .base import Action, Channel, Param

#: Largest video we download (bytes) and longest we process (seconds).
MAX_VIDEO_BYTES = 1024 * 1024 * 1024
MAX_FRAMES = 60
SUB_LANGS = "en.*,en,zh-Hans,zh"
DOWNLOAD_FAILED = "DOWNLOAD_FAILED"
_SAFE_ID = re.compile(r"[^A-Za-z0-9_-]+")


def watch_root() -> Path:
    from agent_reach.runtime import state

    return state.root() / "watch"


def _ffmpeg() -> str:
    from agent_reach.runtime.tools import resolve

    path = resolve("ffmpeg") or shutil.which("ffmpeg")
    if not path:
        raise ReachError(NEED_SETUP, "ffmpeg is not installed",
                         hint="Run `agent-reach add video` to install ffmpeg.")
    return path


def _ffprobe() -> Optional[str]:
    ff = Path(_ffmpeg())
    sibling = ff.with_name(ff.name.replace("ffmpeg", "ffprobe"))
    return str(sibling) if sibling.exists() else shutil.which("ffprobe")


def _ytdlp_argv(*args: str) -> List[str]:
    from .youtube import _ytdlp_argv as yt_argv

    return yt_argv(*args)


def _classify_ytdlp(exc: CommandFailed) -> ReachError:
    err = (exc.stderr or exc.message or "").lower()
    if any(s in err for s in ("video unavailable", "private video", "has been removed",
                              "does not exist", "http error 404")):
        return ReachError(NOT_FOUND, exc.message)
    if "sign in to confirm" in err or "not a bot" in err:
        return ReachError(
            PLATFORM_BLOCKED, exc.message,
            hint="The site asked for a bot check. Do not retry or switch clients here; "
                 "run the same command on the user's own computer instead.",
        )
    if "429" in err or "too many requests" in err or "rate-limit" in err:
        # Reported as a block, not RATE_LIMITED: one site's limit must not put the
        # whole multi-site video channel into Reach's hour-long channel cooldown.
        return ReachError(
            PLATFORM_BLOCKED, "site rate limit: " + exc.message,
            hint="The site rate-limited this connection. Wait, or run the same command "
                 "on the user's own computer instead.",
        )
    if "login required" in err or "log in" in err or "cookies" in err:
        return ReachError(NEED_LOGIN, exc.message)
    if "unsupported url" in err:
        return ReachError(BAD_INPUT, exc.message)
    # Its own code, so one site's failure does not pause the channel for every site.
    return ReachError(DOWNLOAD_FAILED, exc.message,
                      hint="This site's download failed. Try the same command on the user's own "
                           "computer, or fall back to the site channel's read/subtitle actions.")


def _target_url(target: str) -> str:
    from agent_reach.transcribe import TranscribeError, _assert_safe_public_url

    t = str(target).strip()
    if not t:
        raise ReachError(BAD_INPUT, "target must be a video link")
    url = t if "://" in t else f"https://{t}"
    try:
        _assert_safe_public_url(url)
    except TranscribeError as exc:
        raise ReachError(BAD_INPUT, str(exc)) from None
    return url


def _probe(path: Path) -> dict:
    probe = _ffprobe()
    if not probe:
        return {}
    out = subprocess.run(
        [probe, "-v", "error", "-show_entries", "format=duration:stream=codec_type,width,height",
         "-of", "json", str(path)],
        capture_output=True, text=True, timeout=60,
    )
    try:
        data = json.loads(out.stdout or "{}")
    except ValueError:
        return {}
    info: dict = {"duration": float(data.get("format", {}).get("duration") or 0)}
    for s in data.get("streams", []):
        if s.get("codec_type") == "video" and "width" not in info:
            info["width"], info["height"] = s.get("width"), s.get("height")
        if s.get("codec_type") == "audio":
            info["has_audio"] = True
    return info


def extract_frames(video: Path, out_dir: Path, count: int, duration: float) -> List[dict]:
    """Evenly spaced stills (512 px wide). Returns [{t, path}]."""
    ff = _ffmpeg()
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    count = max(1, min(count, MAX_FRAMES))
    if duration <= 0:
        duration = 1.0
    step = duration / count
    frames = []
    for i in range(count):
        t = round(step * i + step / 2, 2)
        dst = frames_dir / f"frame_{i + 1:02d}_{t:07.2f}s.jpg"
        subprocess.run(
            [ff, "-loglevel", "error", "-y", "-ss", f"{t}", "-i", str(video),
             "-frames:v", "1", "-vf", "scale=512:-2", "-q:v", "4", str(dst)],
            capture_output=True, timeout=120,
        )
        if dst.exists():
            frames.append({"t": t, "path": str(dst)})
    return frames


def contact_sheet(frames: List[dict], out_dir: Path) -> Optional[str]:
    """One grid image of all frames, in order (left to right, top to bottom)."""
    if not frames:
        return None
    ff = _ffmpeg()
    cols = 4 if len(frames) > 4 else len(frames)
    rows = (len(frames) + cols - 1) // cols
    dst = out_dir / "contact_sheet.jpg"
    # Feed the frames in order through the concat demuxer, then tile them.
    listing = out_dir / "frames.txt"
    listing.write_text(
        "".join("file '{}'\n".format(Path(f["path"]).resolve().as_posix().replace("'", "'\\''"))
                for f in frames),
        encoding="utf-8",
    )
    subprocess.run(
        [ff, "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing),
         "-vf", f"scale=320:-2,tile={cols}x{rows}:padding=4:color=black",
         "-frames:v", "1", "-q:v", "4", str(dst)],
        capture_output=True, timeout=120,
    )
    listing.unlink(missing_ok=True)
    return str(dst) if dst.exists() else None


def _subtitle_text(out_dir: Path) -> Optional[str]:
    from .youtube import vtt_to_text

    for vtt in sorted(out_dir.glob("*.vtt")):
        text = vtt_to_text(vtt.read_text(encoding="utf-8", errors="replace")).strip()
        if text:
            return text
    return None


def _pcm16k(video: Path):
    """Mono 16 kHz float audio decoded by ffmpeg (avoids PyAV version drift)."""
    import numpy as np  # installed with faster-whisper

    out = subprocess.run(
        [_ffmpeg(), "-loglevel", "error", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000",
         "-f", "f32le", "-"],
        capture_output=True, timeout=1200, check=True,
    )
    return np.frombuffer(out.stdout, dtype=np.float32)


def _local_whisper(video: Path, model_name: str) -> Optional[str]:
    try:
        from faster_whisper import WhisperModel  # type: ignore
    except ImportError:
        return None
    try:
        audio = _pcm16k(video)
        model = WhisperModel(model_name, device="cpu", compute_type="int8")
        segments, _info = model.transcribe(audio, vad_filter=True)
        lines = [f"[{seg.start:6.1f}s] {seg.text.strip()}" for seg in segments]
    except Exception as exc:  # noqa: BLE001 - model download or decode failed
        # Frames are still useful without speech; report why there is no transcript.
        raise _WhisperFailed(f"{type(exc).__name__}: {exc}"[:300]) from None
    return "\n".join(lines).strip()


class _WhisperFailed(RuntimeError):
    """Local speech-to-text could not run (e.g. the model could not be fetched)."""


def _api_whisper(video: Path) -> Optional[str]:
    from agent_reach.transcribe import NoProviderConfigured, TranscribeError, transcribe

    try:
        return transcribe(str(video), out_dir=video.parent / "audio").strip()
    except NoProviderConfigured:
        return None
    except TranscribeError as exc:
        raise ReachError(UPSTREAM_BROKEN, f"transcription failed: {exc}"[:300]) from None


class VideoChannel(Channel):
    name = "video"
    description = "看视频：任意网站视频下载、截帧、字幕/转录 (watch any video)"

    level = "default"
    prereqs = ("ffmpeg",)
    actions = (
        Action(
            "watch",
            "Watch a video from any site: save it, extract frames + a contact sheet, "
            "and get a transcript (captions, local Whisper, or Groq/OpenAI)",
            (
                Param("target", "video link (YouTube, Instagram, TikTok, X, Facebook, ...)"),
                Param("frames", "how many evenly spaced frames", required=False, type=int, default=12),
                Param("whisper_model", "local Whisper model (tiny, base, small, ...)",
                      required=False, default="base"),
                Param("transcript", "auto | captions | none", required=False, default="auto"),
            ),
            (("yt-dlp", "_watch"),),
            timeout=1800,
        ),
    )

    def can_handle(self, url: str) -> bool:
        # Never picked by `agent-reach read`; site channels keep their links.
        return False

    def validate_params(self, action: str, params: dict) -> None:
        if action == "watch":
            if params.get("transcript", "auto") not in {"auto", "captions", "none"}:
                raise ReachError(BAD_INPUT, "transcript must be auto, captions or none")
            if int(params.get("frames", 12)) < 1:
                raise ReachError(BAD_INPUT, "frames must be at least 1")

    def _download(self, url: str, out_dir: Path, timeout: float) -> dict:
        ff = _ffmpeg()
        args = [
            "--no-playlist", "--no-progress",
            "-f", "bv*[height<=720]+ba/b[height<=720]/bv*+ba/b",
            "--merge-output-format", "mp4",
            "--ffmpeg-location", ff,
            "--max-filesize", str(MAX_VIDEO_BYTES),
            "--write-info-json",
            "--write-subs", "--write-auto-subs", "--sub-langs", SUB_LANGS,
            "--sub-format", "vtt", "--ignore-errors",
            "-o", "video.%(ext)s",
            "--", url,
        ]
        try:
            run_cmd(_ytdlp_argv(*args), timeout=timeout, cwd=str(out_dir), label="yt-dlp")
        except CommandFailed as exc:
            # --ignore-errors lets a missing subtitle pass; a missing video does not.
            if not any(out_dir.glob("video.mp4")) and not any(
                    p for p in out_dir.glob("video.*") if p.suffix in {".mp4", ".webm", ".mkv", ".mov"}):
                raise _classify_ytdlp(exc) from None
        infos = list(out_dir.glob("*.info.json"))
        return json.loads(infos[0].read_text(encoding="utf-8")) if infos else {}

    def _watch(self, *, target: str, frames: int, whisper_model: str, transcript: str,
               timeout: float) -> list:
        url = _target_url(target)
        root = watch_root()
        root.mkdir(parents=True, exist_ok=True)
        import hashlib

        slug = _SAFE_ID.sub("-", url.split("://", 1)[1])[:60].strip("-")
        out_dir = root / f"{slug}-{hashlib.sha1(url.encode()).hexdigest()[:8]}"
        out_dir.mkdir(parents=True, exist_ok=True)

        video = next((p for p in out_dir.glob("video.*")
                      if p.suffix in {".mp4", ".webm", ".mkv", ".mov"}), None)
        info: dict = {}
        if video is None:
            info = self._download(url, out_dir, timeout)
            video = next((p for p in out_dir.glob("video.*")
                          if p.suffix in {".mp4", ".webm", ".mkv", ".mov"}), None)
        else:
            infos = list(out_dir.glob("*.info.json"))
            info = json.loads(infos[0].read_text(encoding="utf-8")) if infos else {}
        if video is None:
            raise ReachError(DOWNLOAD_FAILED, "the site returned no video file")

        meta = _probe(video)
        duration = meta.get("duration") or float(info.get("duration") or 0)
        shots = extract_frames(video, out_dir, frames, duration)
        sheet = contact_sheet(shots, out_dir)

        text, source, whisper_error = None, None, None
        if transcript != "none":
            text = _subtitle_text(out_dir)
            source = "captions" if text else None
            if not text and transcript == "auto" and meta.get("has_audio", True):
                try:
                    text = _local_whisper(video, whisper_model)
                    source = f"local-whisper:{whisper_model}" if text is not None else None
                except _WhisperFailed as exc:
                    whisper_error = str(exc)
                if text is None:
                    text = _api_whisper(video)
                    source = "whisper-api" if text else None
        if source and not text:
            raw_note = "no speech detected"
            text = f"({raw_note})"
        if text:
            (out_dir / "transcript.txt").write_text(text, encoding="utf-8")

        description = info.get("description") or ""
        raw = {
            "dir": str(out_dir),
            "video_path": str(video),
            "contact_sheet": sheet,
            "frames": shots,
            "duration": duration,
            "width": meta.get("width"),
            "height": meta.get("height"),
            "has_audio": meta.get("has_audio", False),
            "transcript_source": source,
            "transcript_path": str(out_dir / "transcript.txt") if text else None,
            "description": description[:4000] or None,
            "view_count": info.get("view_count"),
            "like_count": info.get("like_count"),
            "how_to_watch": "View contact_sheet (or each frame) as images and read `text` "
                            "(the transcript, timestamped when made by Whisper).",
        }
        if whisper_error:
            raw["whisper_error"] = whisper_error
        if transcript == "auto" and source is None and meta.get("has_audio"):
            raw["transcript_note"] = ("No captions and no speech-to-text available: install "
                                      "Agent Reach with the `watch` extra (faster-whisper) or "
                                      "configure a Groq key.")
        uploaded = str(info.get("upload_date") or "")
        return [
            make_item(
                title=info.get("title") or info.get("fulltitle"),
                url=info.get("webpage_url") or url,
                author=info.get("uploader") or info.get("channel"),
                published_at=f"{uploaded[:4]}-{uploaded[4:6]}-{uploaded[6:8]}" if len(uploaded) == 8 else None,
                text=text,
                raw=raw,
            )
        ]

