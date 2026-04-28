import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai


VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
ALLOWED_SENTIMENTS = [
    "happy",
    "sad",
    "angry",
    "fear",
    "surprise",
    "disgust",
    "neutral",
]

CHUNK_MAX_S_DEFAULT = 7 * 60
CHUNK_MIN_S = 30.0
SILENCE_NOISE_DB = -30
SILENCE_MIN_DUR_S = 0.5
SILENCE_SNAP_BACK_S = 25.0
SILENCE_SNAP_FWD_S = 8.0


@dataclass(frozen=True)
class Segment:
    start_s: float
    end_s: float
    speaker: str
    text: str
    sentiment: str


def _workspace_root() -> Path:
    return Path(__file__).resolve().parent

# input folder
def _data_dir() -> Path:
    return _workspace_root() / "data"

# output folder
def _output_dir() -> Path:
    return _workspace_root() / "output"


def _video_files() -> list[Path]:
    data = _data_dir()
    if not data.exists():
        raise FileNotFoundError(f"Missing input folder: {data}")
    return sorted([p for p in data.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS])


def _strip_code_fences(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


def _parse_segments(payload: dict[str, Any]) -> list[Segment]:
    segments_raw = payload.get("segments", [])
    out: list[Segment] = []
    for i, seg in enumerate(segments_raw):
        try:
            start_s = float(seg["start_s"])
            end_s = float(seg["end_s"])
            speaker = str(seg.get("speaker", "")).strip() or "Speaker"
            text = str(seg.get("text", "")).strip()
            sentiment = str(seg.get("sentiment", "")).strip().lower()
            if sentiment not in ALLOWED_SENTIMENTS:
                sentiment = "neutral"
            if not text:
                continue
            out.append(Segment(start_s=start_s, end_s=end_s, speaker=speaker, text=text, sentiment=sentiment))
        except Exception as e:
            raise ValueError(f"Bad segment at index {i}: {seg}") from e
    return out


def _fmt_ts(seconds: float) -> str:
    if seconds < 0:
        seconds = 0.0
    ms_total = int(round(seconds * 1000))
    s_total, ms = divmod(ms_total, 1000)
    m_total, s = divmod(s_total, 60)
    h, m = divmod(m_total, 60)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, check=True, capture_output=True, text=True)


def _ffprobe_duration_s(path: Path) -> float:
    # ffprobe output is a single float seconds line.
    proc = _run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=nk=1:nw=1",
            str(path),
        ]
    )
    s = (proc.stdout or "").strip()
    return float(s)


def _ffmpeg_silence_end_times_s(path: Path) -> list[float]:
    # Parse stderr from ffmpeg silencedetect.
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        "-i",
        str(path),
        "-af",
        f"silencedetect=noise={SILENCE_NOISE_DB}dB:d={SILENCE_MIN_DUR_S}",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    text = (proc.stderr or "") + "\n" + (proc.stdout or "")
    ends: list[float] = []
    # Example: silence_end: 12.345 | silence_duration: 1.234
    for m in re.finditer(r"silence_end:\s*([0-9]*\.?[0-9]+)", text):
        try:
            ends.append(float(m.group(1)))
        except ValueError:
            continue
    ends.sort()
    return ends


def _choose_boundary(
    *,
    start_s: float,
    target_end_s: float,
    duration_s: float,
    silence_ends_s: list[float],
    max_s: float,
) -> float:
    desired = min(target_end_s, duration_s)
    window_lo = max(start_s + CHUNK_MIN_S, desired - SILENCE_SNAP_BACK_S)
    window_hi = min(duration_s, desired + SILENCE_SNAP_FWD_S)
    candidates = [t for t in silence_ends_s if window_lo <= t <= window_hi]
    if not candidates:
        return desired

    # Prefer a boundary that does not exceed max_s, otherwise closest to desired.
    non_exceed = [t for t in candidates if t <= start_s + max_s]
    pool = non_exceed or candidates
    return min(pool, key=lambda t: abs(t - desired))


def _compute_chunks(*, duration_s: float, silence_ends_s: list[float], max_s: float) -> list[tuple[float, float]]:
    chunks: list[tuple[float, float]] = []
    start = 0.0
    while start < duration_s - 0.001:
        remaining = duration_s - start
        if remaining <= max_s:
            end = duration_s
        else:
            end = _choose_boundary(
                start_s=start,
                target_end_s=start + max_s,
                duration_s=duration_s,
                silence_ends_s=silence_ends_s,
                max_s=max_s,
            )
        if end - start < CHUNK_MIN_S and remaining > CHUNK_MIN_S:
            end = min(duration_s, start + max_s)
        chunks.append((start, end))
        start = end
    return chunks


def _extract_audio_wav(*, video_path: Path, start_s: float, end_s: float, out_path: Path) -> None:
    # Mono 16k WAV is small and speech-friendly.
    _run(
        [
            "ffmpeg",
            "-hide_banner",
            "-y",
            "-ss",
            f"{start_s:.3f}",
            "-to",
            f"{end_s:.3f}",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(out_path),
        ]
    )


def transcribe_and_classify(
    *,
    client: genai.Client,
    model: str,
    video_path: Path,
    known_speakers: list[str] | None = None,
    chunk_start_s: float = 0.0,
    chunk_end_s: float | None = None,
) -> tuple[list[Segment], str]:
    known_speakers = known_speakers or []
    clip_label = video_path.name
    if chunk_end_s is not None:
        clip_label = f"{video_path.name} [{chunk_start_s:.1f}s-{chunk_end_s:.1f}s]"

    print(f"Uploading {clip_label}...", flush=True)
    uploaded = client.files.upload(file=str(video_path))
    # Files may be PROCESSING; wait until ACTIVE.
    for _ in range(120):
        f = client.files.get(name=uploaded.name)
        state = getattr(f, "state", None)
        if str(state).endswith("ACTIVE") or str(state) == "ACTIVE":
            uploaded = f
            break
        if str(state).endswith("FAILED") or str(state) == "FAILED":
            raise RuntimeError(f"Upload failed for {video_path.name}: state={state}")
        time.sleep(1)
    else:
        raise TimeoutError(f"Timed out waiting for upload to become ACTIVE for {video_path.name}")
    print(f"Uploaded {clip_label} is ACTIVE. Transcribing...", flush=True)

    prompt = f"""
You are a speech-to-text + sentiment annotator.

Task: From the provided media, produce a diarized transcript with speaker labels and
per-utterance sentiment.

Return STRICT JSON ONLY (no markdown), matching this schema:
{{
  "language": "en",
  "segments": [
    {{
      "start_s": 0.00,
      "end_s": 1.23,
      "speaker": "SPEAKER_1",
      "text": "utterance text",
      "sentiment": "{'|'.join(ALLOWED_SENTIMENTS)}"
    }}
  ]
}}

Rules:
- This clip corresponds to a larger source timeline that starts at {chunk_start_s:.3f} seconds.
- IMPORTANT: Return start_s/end_s relative to THIS CLIP (clip time), not the full video.
- Use speaker labels like SPEAKER_1, SPEAKER_2, ... and keep them consistent across the whole source.
- Known speaker labels already used earlier: {known_speakers if known_speakers else "[]"} (do not renumber/reset).
- Each segment should be one continuous speaker turn (split long turns if needed).
- Sentiment is the emotion expressed in the utterance: one of {ALLOWED_SENTIMENTS}.
- If unsure, use "neutral".
- Keep timestamps monotonic and within the clip.
""".strip()

    resp = client.models.generate_content(model=model, contents=[uploaded, prompt])
    text = resp.text or ""
    text = _strip_code_fences(text)

    try:
        payload = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"Model did not return valid JSON for {video_path.name}. Raw output:\n{text}") from e

    segments = _parse_segments(payload)
    # Offset clip-relative times back to full-video timeline.
    segments = [
        Segment(
            start_s=seg.start_s + chunk_start_s,
            end_s=seg.end_s + chunk_start_s,
            speaker=seg.speaker,
            text=seg.text,
            sentiment=seg.sentiment,
        )
        for seg in segments
    ]
    language = str(payload.get("language", "")).strip() or "unknown"
    return segments, language


def _write_output(*, out_path: Path, video_name: str, model: str, language: str, segments: list[Segment]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    lines.append(f"Video: {video_name}")
    lines.append(f"Model: {model}")
    lines.append(f"Language: {language}")
    lines.append(f"Generated: {datetime.now().isoformat(timespec='seconds')}")
    lines.append("")
    for seg in segments:
        lines.append(
            f"[{_fmt_ts(seg.start_s)} - {_fmt_ts(seg.end_s)}] {seg.speaker} ({seg.sentiment}): {seg.text}"
        )
    out_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def main(argv: list[str]) -> int:
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("Missing API key. Set GEMINI_API_KEY (or GOOGLE_API_KEY) in your environment or .env.", file=sys.stderr)
        return 2

    requested_model = os.getenv("GEMINI_MODEL", "gemini-3.1-pro-preview")
    chunk_max_s = float(os.getenv("CHUNK_MAX_S", str(CHUNK_MAX_S_DEFAULT)))

    data_files = _video_files()
    if not data_files:
        print(f"No videos found in {_data_dir()}. Supported: {sorted(VIDEO_EXTS)}", file=sys.stderr)
        return 1

    # gemini api 
    client = genai.Client(api_key=api_key)

    # Normalize and fall back to an available model.
    available = {getattr(m, "name", "") for m in client.models.list()}
    if requested_model.startswith("models/"):
        model = requested_model
    else:
        model = f"models/{requested_model}"

    if model not in available:
        preferred = [
            "models/gemini-3.1-pro-preview",
            "models/gemini-3-pro-preview",
            "models/gemini-2.5-pro",
            "models/gemini-pro-latest",
        ]
        model = next((m for m in preferred if m in available), "")
        if not model:
            model = sorted([m for m in available if m.startswith("models/gemini")])[0]
        print(f'Note: requested "{requested_model}" not available; using "{model}".')
    out_dir = _output_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    failures: list[tuple[str, str]] = []
    for p in data_files:
        out_path = out_dir / f"{p.stem}.txt"
        try:
            duration_s = _ffprobe_duration_s(p)
            silence_ends_s = _ffmpeg_silence_end_times_s(p)
            chunks = _compute_chunks(duration_s=duration_s, silence_ends_s=silence_ends_s, max_s=chunk_max_s)

            all_segments: list[Segment] = []
            language = "unknown"
            known_speakers: list[str] = []

            with tempfile.TemporaryDirectory(prefix=f"{p.stem}_chunks_") as td:
                tmpdir = Path(td)
                for idx, (cs, ce) in enumerate(chunks, start=1):
                    wav_path = tmpdir / f"chunk_{idx:03d}_{int(cs)}_{int(ce)}.wav"
                    print(f"Chunk {idx}/{len(chunks)}: {cs:.1f}s-{ce:.1f}s (snap-to-silence)", flush=True)
                    _extract_audio_wav(video_path=p, start_s=cs, end_s=ce, out_path=wav_path)
                    segs, lang = transcribe_and_classify(
                        client=client,
                        model=model,
                        video_path=wav_path,
                        known_speakers=known_speakers,
                        chunk_start_s=cs,
                        chunk_end_s=ce,
                    )
                    language = language if language != "unknown" else lang
                    all_segments.extend(segs)

                    # Track known speaker labels for the next chunk.
                    for s in sorted({seg.speaker for seg in segs}):
                        if s not in known_speakers:
                            known_speakers.append(s)

            # Ensure merged segments are time-ordered.
            all_segments.sort(key=lambda s: (s.start_s, s.end_s))
            segments = all_segments
            _write_output(out_path=out_path, video_name=p.name, model=model, language=language, segments=segments)
            print(f"Wrote {out_path}")
        except Exception as e:
            failures.append((p.name, str(e)))
            print(f"FAILED {p.name}: {e}", file=sys.stderr)

    if failures:
        print("\nFailures:", file=sys.stderr)
        for name, err in failures:
            print(f"- {name}: {err}", file=sys.stderr)
        return 3

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
