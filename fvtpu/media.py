"""Job media in and out.

In: `<media>` objects from the job schema: `{"url": …}`, `{"b64": …, "mime": …}`
(≤ 6 MiB inline) or `{"path": …}` (a file on the TPU VM, for the CLI).
Out: frames (uint8 `[T, H, W, 3]`) and an optional waveform muxed with
ffmpeg into H.264 (+ AAC) MP4, a WAV and a JPEG thumbnail.
"""

from __future__ import annotations

import base64
import io
import os
import shutil
import subprocess
import tempfile
import urllib.request
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .catalog import JobError

INLINE_MAX = 6 * 1024 * 1024
FETCH_MAX = 512 * 1024 * 1024


def read_media(media) -> bytes:
    if isinstance(media, (bytes, bytearray)):
        return bytes(media)
    if not isinstance(media, dict):
        raise JobError("media must be an object with url, b64 or path")
    if "b64" in media:
        data = base64.b64decode(media["b64"], validate=False)
        if len(data) > INLINE_MAX:
            raise JobError("inline media larger than 6 MiB")
        return data
    if "url" in media:
        url = str(media["url"])
        if not url.startswith(("https://", "http://127.0.0.1", "http://localhost")):
            raise JobError("media url must be https")
        with urllib.request.urlopen(url, timeout=120) as r:  # noqa: S310 - scheme checked above
            data = r.read(FETCH_MAX + 1)
        if len(data) > FETCH_MAX:
            raise JobError("media larger than 512 MiB")
        return data
    if "path" in media:
        return Path(media["path"]).read_bytes()
    raise JobError("media must carry url, b64 or path (r2 keys are resolved by the Studio Worker)")


def load_image(media) -> Image.Image:
    try:
        return Image.open(io.BytesIO(read_media(media))).convert("RGB")
    except JobError:
        raise
    except Exception as e:  # noqa: BLE001
        raise JobError(f"cannot decode image: {e}") from None


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise JobError("ffmpeg is not installed", where="mux")
    return exe


def load_video(media, fps: int | None = None, size: tuple[int, int] | None = None) -> tuple[np.ndarray, float]:
    """Frames `[T, H, W, 3]` uint8 and the frame rate."""
    data = read_media(media)
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "in"
        src.write_bytes(data)
        probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,r_frame_rate", "-of", "csv=p=0", str(src)], capture_output=True, text=True)
        if probe.returncode != 0 or not probe.stdout.strip():
            raise JobError("cannot read the video input")
        w, h, rate = probe.stdout.strip().split("\n")[0].split(",")[:3]
        num, _, den = rate.partition("/")
        src_fps = float(num) / float(den or 1)
        vf = []
        if fps:
            vf.append(f"fps={fps}")
        if size:
            vf.append(f"scale={size[0]}:{size[1]}:flags=lanczos")
            w, h = str(size[0]), str(size[1])
        cmd = [_ffmpeg(), "-v", "error", "-i", str(src)] + (["-vf", ",".join(vf)] if vf else []) + ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        out = subprocess.run(cmd, capture_output=True, check=True).stdout
    frames = np.frombuffer(out, np.uint8).reshape(-1, int(h), int(w), 3)
    return frames, float(fps or src_fps)


def load_audio(media, sample_rate: int, channels: int = 1) -> np.ndarray:
    """Float32 `[channels, samples]` at `sample_rate`."""
    data = read_media(media)
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "in"
        src.write_bytes(data)
        out = subprocess.run([_ffmpeg(), "-v", "error", "-i", str(src), "-f", "f32le", "-ac", str(channels), "-ar", str(sample_rate), "-"], capture_output=True)
    if out.returncode != 0:
        raise JobError("cannot decode the audio input")
    return np.frombuffer(out.stdout, np.float32).reshape(-1, channels).T.copy()


def to_uint8_frames(video) -> np.ndarray:
    """Accept what the pipelines return: a list of PIL images, `[T, H, W, 3]`
    floats in [0, 1] or uint8, or a torch tensor `[T, C, H, W]` / `[C, T, H, W]` in [0, 1]."""
    if isinstance(video, list) and video and isinstance(video[0], Image.Image):
        return np.stack([np.asarray(im.convert("RGB")) for im in video])
    try:
        import torch

        if isinstance(video, torch.Tensor):
            v = video.detach().float()
            if v.device.type == "tpu":
                v = (v.clamp(0, 1) * 255.0 + 0.5).to(torch.uint8)
            v = v.cpu()
            if v.ndim == 5:
                v = v[0]
            if v.shape[0] == 3 and v.shape[1] != 3:  # [C, T, H, W]
                v = v.permute(1, 0, 2, 3)
            video = v.permute(0, 2, 3, 1).numpy()  # [T, H, W, C]
    except ImportError:
        pass
    arr = np.asarray(video)
    if arr.ndim == 5:
        arr = arr[0]
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    if arr.ndim != 4 or arr.shape[-1] != 3:
        raise ValueError(f"frames of shape {arr.shape}, expected [T, H, W, 3]")
    return arr


def write_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    """`audio` float `[channels, samples]` or `[samples]` in [-1, 1] → 16-bit PCM."""
    a = np.asarray(audio, dtype=np.float32)
    if a.ndim == 1:
        a = a[None]
    pcm = (np.clip(a, -1.0, 1.0) * 32767.0).round().astype("<i2").T.copy()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(a.shape[0])
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(pcm.tobytes())


@dataclass
class Clip:
    frames: np.ndarray  # [T, H, W, 3] uint8
    fps: int
    audio: np.ndarray | None = None  # [channels, samples] float32
    sample_rate: int | None = None

    @property
    def width(self) -> int:
        return int(self.frames.shape[2])

    @property
    def height(self) -> int:
        return int(self.frames.shape[1])


def write_outputs(clip: Clip, out_dir: Path) -> dict[str, Path]:
    """`video.mp4` (H.264 crf 18 + AAC when there is audio), `audio.wav`, `thumb.jpg`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, Path] = {}
    t, h, w, _ = clip.frames.shape
    cmd = [_ffmpeg(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(clip.fps), "-i", "-"]
    if clip.audio is not None and clip.sample_rate:
        wav = out_dir / "audio.wav"
        write_wav(wav, clip.audio, clip.sample_rate)
        files["audio"] = wav
        cmd += ["-i", str(wav), "-c:a", "aac", "-b:a", "192k", "-shortest"]
    mp4 = out_dir / "video.mp4"
    # yuv420p needs even dimensions; every catalog size is a multiple of 16.
    cmd += ["-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4)]
    proc = subprocess.run(cmd, input=np.ascontiguousarray(clip.frames).tobytes(), capture_output=True)
    if proc.returncode != 0:
        raise JobError(f"ffmpeg: {proc.stderr.decode(errors='replace')[-400:]}", where="mux")
    files["video"] = mp4
    thumb = out_dir / "thumb.jpg"
    Image.fromarray(clip.frames[min(t - 1, t // 3)]).save(thumb, quality=88)
    files["thumbnail"] = thumb
    return files


def scratch_dir() -> Path:
    root = Path(os.environ.get("FVTPU_OUT", "out"))
    root.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="job-", dir=root))
